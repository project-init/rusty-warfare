//! In-game Rusty Warfare PC RTS HUD with sleek cyberpunk dystopia accents.
//!
//! Features a clean, readable, wide-open desktop RTS interface
//! (~90% unobstructed viewport with nothing selected; >=75% with selection & sidebar open):
//! - **Top-Left:** Classic true-aspect interactive minimap + compact `Ping` / `+` / `-` buttons
//! - **Top-Right:** Crisp Credits & Income (`$4,000 +$18/s`), `||` / `1x` / `Menu`, match timer,
//!   unit count, and subtle plain-English `Auto-Micro` toggle (opt-in defensive retreat assist)
//! - **Right-Hand Sidebar (context-sensitive, docked directly beneath Credits — classic RW PC!):**
//!   Selected unit icon, plain-English name, HP/Shield/Energy/Queue bars, classic 3-column RW
//!   Build / Units / Abilities icon grid with `$cost`, `×N`, and progress bars, plus plain-English
//!   unit order buttons (`Attack Move`, `Patrol`, `Guard`, `Stop`, `Repair`, `Reclaim`, `Set Rally`,
//!   `Upgrade`, `Sell`, `Cancel`) — hidden when nothing is selected
//! - **Bottom-Left (context-sensitive):** Compact multi-unit subgroup sprite strip & `Groups 1..0`
//!   bar — hidden when nothing is selected

use std::collections::BTreeMap;
use std::fmt::Write as _;

use egui::{
    Align2, Color32, ColorImage, Context, CornerRadius, FontId, Frame, Key, Margin, Order, Pos2,
    Rect, Response, RichText, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, Ui, Vec2,
};
use rw_render::{active_unit_atlas, active_unit_atlas_generation};
use rw_sim::{
    FogOfWar, FogState, MODULAR_SPIDER_ANTI_NUKE_SPEC, MODULAR_SPIDER_LASER_SPEC, MapData,
    ModularSlotAction, ModularSlotKind, SimCommand, SimWorld, UnitOrder, UnitRole, UnitState,
    UnitVisibility,
};
use rw_types::{
    AbilityId, BakedRegistry, CYBERPUNK_HUD, CancelWorkTarget, Fixed, Formation, MoveDomain,
    PERF_BUDGETS, PlayerCommand, PlayerControl, ProjectileKind, RallyMode, SIM_TICK_HZ, Stance,
    TeamId, TerrainKind, TilePos, UnitId, UnitTypeId,
};

use crate::adapters::{ModBridge, SmartPathBridge, terrain_visual_preview_rgba};
use crate::app::{
    battlefield_logical_to_egui, egui_point_to_battlefield_logical,
    egui_viewport_to_battlefield_logical, read_ui_scale_from_egui_ctx,
};
use crate::audio::{SfxCue, SynthAudioEngine};
use crate::input::{
    AREA_ORDER_RADIUS_TILES, BOX_DRAG_MIN_SCREEN_PX, BuildCellState, BuildGridTab, CommandMode,
    ControlsPreset, KeyAction, KeyCode, KeyModifiers, KeybindCategory, KeybindConfig,
    OutcomeViewTab, SandboxCategoryTab, SandboxCursorTool, TacticalToast, UnitEncyclopediaCategory,
    ability_effect, collect_friendly_queued_blueprints, effective_submerge_intent,
    formation_display_label, stance_display_label, vec2_from_f32,
};
use crate::match_runner::{
    CastTimes, LeaderboardMetric, MatchOutcome, MatchRunner, MinimapAlertStyle, TacticalPingKind,
};

use crate::state::{GameModeKind, MouseOrdersMode, MousePlacementMode};
use crate::theme::{
    RW_ACCENT_AMBER, RW_ACCENT_CYAN, RW_ACCENT_EMERALD, RW_ACCENT_RED, RW_BORDER_SLATE,
    draw_corner_brackets, draw_outlined_text, elevated_card_frame, health_bar_color, neon_badge,
    rgba8_to_color32, rw_menu_button, rw_menu_panel_frame, rw_tab_button, section_header,
    team_color_index_in_config, team_color32, team_color32_for_config, team_rgb,
};

/// Edge margin for corner-anchored in-game HUD clusters.
const HUD_MARGIN: f32 = 8.0;
/// Compact square minimap side length in logical pixels.
const MINIMAP_SIZE: f32 = 152.0;
/// Right-hand dock width (shared by top-right Credits bar & Unit/Build sidebar).
const RW_SIDEBAR_WIDTH: f32 = 264.0;
/// Sandbox right-hand dock width in logical pixels.
const SANDBOX_PANEL_WIDTH: f32 = 256.0;
/// Page size shown at once in the right-sidebar build/production grid
/// (10 command-card slot hotkeys `Z, X, C, V, B, N, M, J, K, L`).
pub const GRID_PAGE_SIZE: usize = 10;
/// Outer thermonuclear blast radius in world tiles (matches `NukeSiloSpec::blast_radius = 12.5t`).
pub const NUKE_RETICLE_OUTER_RADIUS_TILES: f32 = 12.5;
/// Inner thermonuclear core devastation radius in world tiles (`6.0t`).
pub const NUKE_RETICLE_INNER_RADIUS_TILES: f32 = 6.0;

/// Computes the camera-zoom-scaled `(outer_px, inner_px)` pixel radii for both
/// `CommandMode::NukeTarget` and `SandboxCursorTool::DropNuke` targeting reticles.
#[must_use]
pub fn nuke_reticle_radii_px(blast_radius_tiles: f32, zoom_egui: f32) -> (f32, f32) {
    let outer_tiles = blast_radius_tiles.max(1.0);
    let safe_zoom = zoom_egui.max(0.01);
    let outer_px = (outer_tiles * safe_zoom).clamp(24.0, 480.0);
    let inner_ratio =
        (NUKE_RETICLE_INNER_RADIUS_TILES / NUKE_RETICLE_OUTER_RADIUS_TILES).clamp(0.1, 0.9);
    let inner_px = (outer_px * inner_ratio).clamp(10.0, (outer_px - 4.0).max(10.0));
    (outer_px, inner_px)
}

/// Action returned from [`draw_in_game_hud`] to the parent app state.
#[expect(
    clippy::struct_excessive_bools,
    reason = "single-frame HUD event flags returned to parent screen router"
)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct HudFrameAction {
    /// User clicked "LEAVE TO MAIN MENU" / exited the active match.
    pub return_to_menu: bool,
    /// User clicked "HOT-RELOAD MODS" inside the Sandbox Panel.
    pub trigger_hot_reload: bool,
    /// User clicked "SAVE .RWR" to export the live recorded match replay.
    pub save_replay: bool,
    /// User clicked "SAVE MATCH" inside the `Esc` Pause Menu.
    pub save_match: bool,
    /// User clicked "Save Game..." inside the `Esc` Pause Menu to open the Named Save dialog (`UI-015`).
    pub open_named_save: bool,
    /// User clicked "Load Game..." inside the `Esc` Pause Menu to open the In-Match Load browser (`UI-015`).
    pub open_in_match_load: bool,
    /// User pressed `Ctrl+S` Quick Save (`saves/quicksave.rws` + War Log toast).
    pub quick_save: bool,
    /// User clicked "REMATCH" on the Post-Match Victory / Defeat Stats Screen.
    pub rematch: bool,
    /// User clicked "Return to Battleroom" on the Post-Match Multiplayer outcome overlay.
    pub return_to_battleroom: bool,
    /// Guest clicked "Request Rematch" on the Post-Match Multiplayer outcome overlay (`UI-004`).
    pub request_guest_rematch: bool,
    /// Player clicked explicit "Leave Room" on the Post-Match Multiplayer outcome overlay (`UI-004`).
    pub leave_mp_room: bool,
    /// User clicked "RECONNECT" on the mid-match P2P disconnect banner.
    pub reconnect_mp: bool,
    /// Host clicked "DROP OFFLINE PEER & RESUME" on the mid-match P2P disconnect banner.
    pub drop_offline_mp: bool,
    /// Host clicked "AI TAKEOVER & RESUME" on the mid-match P2P disconnect banner.
    pub ai_takeover_offline_mp: bool,
    /// User changed a persisted setting inside the HUD (`MICRO` toggle, Quick Settings, or `F1` rebind).
    pub settings_dirty: bool,
}

/// Per-`egui::Context` cache of `48x48` supersampled unit sprite thumbnails keyed by `(code_name, color_index)`,
/// automatically invalidated whenever `rw_render::active_unit_atlas_generation()` increments (e.g. mod reload).
#[derive(Clone, Default)]
struct UnitThumbnailCache {
    generation: u64,
    textures: BTreeMap<(String, u8), TextureHandle>,
}

/// Fetches or composes a cached `48x48` unit sprite [`TextureHandle`] tinted with `color_index`.
fn unit_thumbnail_texture(ctx: &Context, code_name: &str, color_index: u8) -> TextureHandle {
    let atlas_gen = active_unit_atlas_generation();
    let cache_id = egui::Id::unique("rw_unit_thumbnail_cache");
    let existing = ctx.data_mut(|data| {
        let cache = data.get_temp_mut_or_default::<UnitThumbnailCache>(cache_id);
        if cache.generation != atlas_gen {
            cache.textures.clear();
            cache.generation = atlas_gen;
        }
        cache
            .textures
            .get(&(code_name.to_owned(), color_index))
            .cloned()
    });
    if let Some(handle) = existing {
        return handle;
    }

    let atlas = active_unit_atlas();
    let rgba = atlas.compose_unit_thumbnail_rgba(code_name, team_rgb(color_index), 48);
    let image = ColorImage::from_rgba_unmultiplied([48, 48], &rgba);
    let handle = ctx.load_texture(
        format!("rw_thumb_{code_name}_{color_index}_{atlas_gen}"),
        image,
        TextureOptions::LINEAR,
    );
    ctx.data_mut(|data| {
        let cache = data.get_temp_mut_or_default::<UnitThumbnailCache>(cache_id);
        if cache.generation != atlas_gen {
            cache.textures.clear();
            cache.generation = atlas_gen;
        }
        cache
            .textures
            .insert((code_name.to_owned(), color_index), handle.clone());
    });
    handle
}

/// Paints a cached unit sprite thumbnail inside `rect` with crisp aspect-preserving UVs.
/// When `code_name` has no registered atlas entry (`UI-042`), draws a short code badge over
/// the neutral missing-art silhouette and records a one-time diagnostic.
fn paint_unit_thumbnail(
    ctx: &Context,
    painter: &egui::Painter,
    rect: Rect,
    code_name: &str,
    color_index: u8,
    tint: Color32,
) {
    let handle = unit_thumbnail_texture(ctx, code_name, color_index);
    painter.image(
        handle.id(),
        rect,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        tint,
    );
    if !active_unit_atlas().has_unit_slug(code_name) {
        let short_tag: String = code_name
            .rsplit(':')
            .next()
            .unwrap_or(code_name)
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .take(4)
            .collect::<String>()
            .to_ascii_uppercase();
        if !short_tag.is_empty() && rect.width() >= 18.0 {
            draw_outlined_text(
                painter,
                Pos2::new(rect.center().x, rect.max.y - 2.0),
                Align2::CENTER_BOTTOM,
                &short_tag,
                FontId::monospace((rect.width() * 0.22).clamp(7.5, 10.0)),
                RW_ACCENT_AMBER,
            );
        }
    }
}

/// Single weapon channel entry in a mode/target/cooldown-aware unit weapon readout (`UI-018`).
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug)]
pub struct WeaponChannelDescription {
    /// Human-readable weapon name.
    pub name: String,
    /// Optional mode tag (`None` = default/always, `Some("Surfaced")`, `Some("Submerged")`).
    pub mode_tag: Option<&'static str>,
    /// Optional linked-cooldown group index (`Some(g)` when mutually exclusive with another channel).
    pub linked_group: Option<usize>,
    /// Per-shot direct damage.
    pub damage: i32,
    /// Optional splash damage.
    pub splash_damage: Option<i32>,
    /// Salvo count (including simultaneous independent mounts of this identical weapon).
    pub salvo: u32,
    /// Reload duration in seconds.
    pub reload_secs: f32,
    /// Theoretical sustained DPS for this channel alone (zero armor mitigation).
    pub dps: f32,
    /// Effective firing range in tiles (`0.0` for global nukes).
    pub range_tiles: f32,
    /// True if strategic global nuke/anti-nuke.
    pub is_global: bool,
    /// Targetable movement domains (e.g. `["Land", "Naval"]`).
    pub domains: Vec<String>,
    /// True if this channel can strike ground/naval targets.
    pub hits_ground: bool,
    /// True if this channel can strike air targets.
    pub hits_air: bool,
    /// True if this channel can strike submerged targets.
    pub hits_submerged: bool,
}

/// Mode/target/cooldown-aware unit weapon readout shared across Encyclopedia, tooltips, and HUD (`UI-018`).
#[derive(Clone, Debug, Default)]
pub struct UnitWeaponReadout {
    /// Detailed weapon channels (including mode-specific submerged weapons like Nautilus torpedoes).
    pub channels: Vec<WeaponChannelDescription>,
    /// Peak theoretical sustained DPS against ground/surface targets (never summing mutually exclusive linked mounts!).
    pub peak_ground_dps: f32,
    /// Peak theoretical sustained DPS against air targets.
    pub peak_air_dps: f32,
    /// Peak theoretical sustained DPS against submerged targets.
    pub peak_sub_dps: f32,
    /// Maximum firing range in tiles across active channels.
    pub max_range_tiles: f32,
    /// True when at least two channels share a linked reload cooldown (mutually exclusive).
    pub has_linked_channels: bool,
    /// True when this unit has a mode-specific submerged weapon swap.
    pub has_submerged_weapons: bool,
}

/// Builds the canonical mode/target/cooldown-aware weapon readout for `proto` (`UI-018`).
///
/// Respects linked turret cooldowns (e.g. Heavy Tank ground vs air turrets share one reload clock
/// and NEVER sum into a fake combined single-target DPS) and enumerates submerged-mode weapons
/// (e.g. Nautilus submerged torpedo mount).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn describe_unit_weapons(
    world: Option<&rw_sim::SimWorld>,
    registry: &BakedRegistry,
    proto: &rw_types::UnitProto,
    submerged_filter: Option<bool>,
) -> UnitWeaponReadout {
    // Collect (mount_index, weapon_id, mode_tag, linked_group_root, can_shoot_now)
    struct RawMount {
        weapon_id: rw_types::WeaponId,
        mode_tag: Option<&'static str>,
        linked_root: Option<usize>,
        dps_group: Option<usize>,
        active_for_dps: bool,
        delay_ticks_f32: Option<f32>,
        limiting_range_px_bits: Option<u32>,
    }
    type DisplayKey = (rw_types::WeaponId, Option<&'static str>, Option<usize>);
    let mut readout = UnitWeaponReadout::default();
    let derived_profile;
    let profile = if let Some(w) = world {
        w.unit_profile(proto.id)
    } else {
        derived_profile = rw_sim::UnitSimProfile::derive_from_proto_in_registry(proto, registry);
        &derived_profile
    };

    let mut mounts: Vec<RawMount> = Vec::new();
    let turrets = &profile.turrets;

    if turrets.is_empty() {
        for &wid in &proto.weapons {
            mounts.push(RawMount {
                weapon_id: wid,
                mode_tag: None,
                linked_root: None,
                dps_group: None,
                active_for_dps: true,
                delay_ticks_f32: None,
                limiting_range_px_bits: None,
            });
        }
    } else {
        // Compute connected components for `linked_reload_turret` (`link_reload_with` — mutually
        // exclusive shared reload clock, e.g. Heavy Tank ground vs air turrets). Do NOT merge
        // `link_delay_master` (staggered multi-barrel salvos like Heavy Missile Ship, where every
        // turret still fires on its own cycle and sums into sustained DPS).
        let n = turrets.len();
        let mut parent: Vec<usize> = (0..n).collect();
        let find_root = |parent: &mut [usize], mut x: usize| -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        };
        for (i, ts) in turrets.iter().enumerate() {
            if !ts.can_shoot {
                continue;
            }
            if let Some(partner) = ts.linked_reload_turret.filter(|&p| p < n) {
                let ra = find_root(&mut parent, i);
                let rb = find_root(&mut parent, partner);
                let lo = ra.min(rb);
                let hi = ra.max(rb);
                parent[hi] = lo;
            }
        }
        let mut root_counts: BTreeMap<usize, usize> = BTreeMap::new();
        for (i, ts) in turrets.iter().enumerate() {
            if !ts.can_shoot {
                continue;
            }
            let r = find_root(&mut parent, i);
            *root_counts.entry(r).or_insert(0) += 1;
        }

        for (i, ts) in turrets.iter().enumerate() {
            if !ts.can_shoot {
                continue;
            }
            let root = find_root(&mut parent, i);
            let linked_root = (root_counts.get(&root).copied().unwrap_or(0) > 1).then_some(root);
            if linked_root.is_some() {
                readout.has_linked_channels = true;
            }
            let has_sub_swap = ts.submerged_weapon_id.is_some();
            if has_sub_swap {
                readout.has_submerged_weapons = true;
            }
            // P2CU-031: Share ONE linked group across Surfaced/Submerged swap pairs so dual-mode
            // units like Nautilus take max across mutually exclusive forms instead of summing them!
            let swap_group = if has_sub_swap {
                linked_root.or(Some(n + i))
            } else {
                linked_root
            };
            let primary_mode_tag = if has_sub_swap { Some("Surfaced") } else { None };
            let primary_active = match submerged_filter {
                Some(true) => !has_sub_swap,
                Some(false) | None => true,
            };
            let resolve_delay = |wid: rw_types::WeaponId| -> Option<f32> {
                let w = registry.weapon(wid)?;
                let w_prof = rw_sim::WeaponSimProfile::derive_from_proto(w);
                Some(rw_sim::combat::resolve_mount_base_delay_f32(
                    ts,
                    w_prof,
                    w.reload_ticks,
                    false,
                    100,
                ))
            };
            mounts.push(RawMount {
                weapon_id: ts.weapon_id,
                mode_tag: primary_mode_tag,
                linked_root,
                dps_group: swap_group,
                active_for_dps: primary_active,
                delay_ticks_f32: resolve_delay(ts.weapon_id),
                limiting_range_px_bits: ts.limiting_range_px_bits,
            });
            if let Some(sub_wid) = ts.submerged_weapon_id {
                let sub_active = submerged_filter.unwrap_or(true);
                mounts.push(RawMount {
                    weapon_id: sub_wid,
                    mode_tag: Some("Submerged"),
                    linked_root,
                    dps_group: swap_group,
                    active_for_dps: sub_active,
                    delay_ticks_f32: resolve_delay(sub_wid),
                    limiting_range_px_bits: ts.limiting_range_px_bits,
                });
            }
        }
    }

    // Group identical independent mounts while keeping linked or mode-specific channels distinct!
    // Per linked group (or independent mount), track max DPS per target domain so mutually
    // exclusive ground/air channels NEVER sum into a single target DPS.
    let mut group_ground_dps: BTreeMap<usize, f32> = BTreeMap::new();
    let mut group_air_dps: BTreeMap<usize, f32> = BTreeMap::new();
    let mut group_sub_dps: BTreeMap<usize, f32> = BTreeMap::new();
    let mut next_indep_group = 10_000_usize;

    // Aggregate display rows by `(weapon_id, mode_tag, linked_root)`
    let mut display_order: Vec<DisplayKey> = Vec::new();
    let mut display_counts: BTreeMap<DisplayKey, (u32, f32, f32)> = BTreeMap::new();

    for m in &mounts {
        let Some(w) = registry.weapon(m.weapon_id) else {
            continue;
        };
        let w_prof = rw_sim::WeaponSimProfile::derive_from_proto(w);
        let form_ok = match submerged_filter {
            Some(true) => !w_prof.requires_shooter_surfaced,
            Some(false) => !w_prof.requires_shooter_submerged,
            None => true,
        };
        let is_global = matches!(
            w.kind,
            rw_types::ProjectileKind::Nuke | rw_types::ProjectileKind::AntiNuke
        );
        let mut eff_range = w_prof.effective_range.to_f32();
        if let Some(max_bits) = profile.max_attack_range_px_bits {
            eff_range = eff_range.min((f32::from_bits(max_bits) / 20.0_f32).max(0.0));
        }
        if let Some(lim_bits) = m.limiting_range_px_bits {
            eff_range = eff_range.min((f32::from_bits(lim_bits) / 20.0_f32).max(0.0));
        }
        #[allow(clippy::cast_precision_loss)]
        let delay_ticks = m.delay_ticks_f32.unwrap_or_else(|| {
            w_prof
                .reload_delay_ticks_f32_bits
                .map(f32::from_bits)
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(w.reload_ticks.max(1) as f32)
        });
        #[allow(clippy::cast_precision_loss)]
        let reload_secs = delay_ticks.max(1.0) / SIM_TICK_HZ as f32;

        let key = (m.weapon_id, m.mode_tag, m.linked_root);
        let entry = display_counts.entry(key).or_insert_with(|| {
            display_order.push(key);
            (0, reload_secs, eff_range)
        });
        entry.0 = entry.0.saturating_add(1);
        entry.2 = entry.2.max(eff_range);

        if !m.active_for_dps || !form_ok {
            continue;
        }
        if !is_global {
            readout.max_range_tiles = readout.max_range_tiles.max(eff_range);
        }
        let shots = u32::from(w_prof.salvo_count.max(1));
        #[allow(clippy::cast_precision_loss)]
        let mount_dps = if reload_secs > 0.0 && !is_global {
            (w.damage.max(0) as f32 * shots as f32) / reload_secs
        } else {
            0.0
        };
        // P2CU-031: `submerged_target_only` weapons (e.g. `carrier_torpedo`) NEVER hit ground/surface!
        let hits_ground = !w_prof.submerged_target_only
            && w.can_target_domains.iter().any(|d| {
                matches!(
                    d,
                    MoveDomain::Land
                        | MoveDomain::Hover
                        | MoveDomain::Naval
                        | MoveDomain::Amphibious
                )
            });
        let hits_air =
            !w_prof.submerged_target_only && w.can_target_domains.contains(&MoveDomain::Air);
        let hits_sub = w_prof.hits_submerged || w_prof.submerged_target_only;

        if let Some(g) = m.dps_group {
            if hits_ground {
                group_ground_dps
                    .entry(g)
                    .and_modify(|v| *v = v.max(mount_dps))
                    .or_insert(mount_dps);
            }
            if hits_air {
                group_air_dps
                    .entry(g)
                    .and_modify(|v| *v = v.max(mount_dps))
                    .or_insert(mount_dps);
            }
            if hits_sub {
                group_sub_dps
                    .entry(g)
                    .and_modify(|v| *v = v.max(mount_dps))
                    .or_insert(mount_dps);
            }
        } else {
            let g = next_indep_group;
            next_indep_group += 1;
            if hits_ground {
                group_ground_dps.insert(g, mount_dps);
            }
            if hits_air {
                group_air_dps.insert(g, mount_dps);
            }
            if hits_sub {
                group_sub_dps.insert(g, mount_dps);
            }
        }
    }

    readout.peak_ground_dps = group_ground_dps.values().copied().sum();
    readout.peak_air_dps = group_air_dps.values().copied().sum();
    readout.peak_sub_dps = group_sub_dps.values().copied().sum();

    for key in display_order {
        let (wid, mode_tag, linked_group) = key;
        let Some(w) = registry.weapon(wid) else {
            continue;
        };
        let w_prof = rw_sim::WeaponSimProfile::derive_from_proto(w);
        let (mount_mult, reload_secs, eff_range) =
            display_counts.get(&key).copied().unwrap_or((1, 1.0, 0.0));
        let salvo = u32::from(w_prof.salvo_count.max(1)).saturating_mul(mount_mult);
        let is_global = matches!(
            w.kind,
            rw_types::ProjectileKind::Nuke | rw_types::ProjectileKind::AntiNuke
        );
        #[allow(clippy::cast_precision_loss)]
        let dps = if reload_secs > 0.0 && !is_global {
            (w.damage.max(0) as f32 * salvo as f32) / reload_secs
        } else {
            0.0
        };
        let hits_ground = !w_prof.submerged_target_only
            && w.can_target_domains.iter().any(|d| {
                matches!(
                    d,
                    MoveDomain::Land
                        | MoveDomain::Hover
                        | MoveDomain::Naval
                        | MoveDomain::Amphibious
                )
            });
        let hits_air =
            !w_prof.submerged_target_only && w.can_target_domains.contains(&MoveDomain::Air);
        let hits_submerged = w_prof.hits_submerged || w_prof.submerged_target_only;
        let mut domains: Vec<String> = if w_prof.submerged_target_only {
            vec![String::from("Sub")]
        } else {
            w.can_target_domains
                .iter()
                .map(|d| format!("{d:?}"))
                .collect()
        };
        if hits_submerged && !domains.iter().any(|d| d == "Sub") {
            domains.push(String::from("Sub"));
        }
        readout.channels.push(WeaponChannelDescription {
            name: format_code_name_pretty(&w.code_name),
            mode_tag,
            linked_group,
            damage: w.damage,
            splash_damage: w_prof.splash_damage,
            salvo,
            reload_secs,
            dps,
            range_tiles: if is_global { 0.0 } else { eff_range },
            is_global,
            domains,
            hits_ground,
            hits_air,
            hits_submerged,
        });
    }

    readout
}

/// Resolves active shooting turret weapon mounts for prototype `proto`, matching `rw-sim`
/// (`can_shoot != false` turret mounts, falling back to `proto.weapons` when `turrets` is empty).
fn proto_shooting_weapon_ids(proto: &rw_types::UnitProto) -> Vec<rw_types::WeaponId> {
    let turret_wids: Vec<rw_types::WeaponId> = proto
        .traits
        .turrets
        .iter()
        .filter(|t| t.can_shoot.unwrap_or(true))
        .filter_map(|t| proto.weapons.get(t.weapon_index).copied())
        .collect();
    if proto.traits.turrets.is_empty() {
        proto.weapons.clone()
    } else {
        turret_wids
    }
}

/// Returns the authoritative display credit cost for `proto`: cumulative build cost for
/// structures (matching `rw-sim` direct construction charges) and `proto.cost_credits` for
/// mobile units.
#[must_use]
pub fn effective_unit_display_cost(
    proto: &rw_types::UnitProto,
    profile: &rw_sim::UnitSimProfile,
) -> i32 {
    if profile.is_structure {
        profile.cumulative_cost
    } else {
        proto.cost_credits
    }
}

/// Returns the authoritative build or production time in seconds for `proto`, honoring
/// `work.toml` `build_rate`, `production_time_ticks_override`, and `direct_build_time_ticks`
/// before falling back to `proto.build_time_ticks`.
#[must_use]
pub fn effective_unit_build_time_secs(
    world: Option<&rw_sim::SimWorld>,
    proto: &rw_types::UnitProto,
    profile: &rw_sim::UnitSimProfile,
) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    let hz = SIM_TICK_HZ as f32;
    // P2CU-030: Mirror `SimWorld::construction_rate` (`world.rs:8080-8105`) which divides structure
    // build rate by `1 << (construction_level.unwrap_or(tech_level) - 1).min(2)`.
    let structure_divisor = |construction_level: Option<u8>| -> f32 {
        if profile.is_structure {
            let lvl = construction_level.unwrap_or(profile.tech_level);
            let div = 1_u32 << lvl.saturating_sub(1).min(2);
            #[allow(clippy::cast_precision_loss)]
            {
                div as f32
            }
        } else {
            1.0
        }
    };
    if let Some(rules) = world.map(|w| w.work_rules(proto.id))
        && let Some(rate) = rules.build_rate.filter(|&r| r.is_finite() && r > 0.0)
    {
        return structure_divisor(rules.construction_level) / (rate * hz);
    }
    if !profile.is_structure
        && let Some(ticks) = profile.production_time_ticks_override
    {
        #[allow(clippy::cast_precision_loss)]
        return ticks as f32 / hz;
    }
    if profile.is_structure
        && let Some(ticks) = profile.direct_build_time_ticks
    {
        #[allow(clippy::cast_precision_loss)]
        return ticks as f32 / hz;
    }
    #[allow(clippy::cast_precision_loss)]
    {
        (proto.build_time_ticks as f32 / hz) * structure_divisor(None)
    }
}

/// Formats the live attack cadence (`dmg × N / Ts`), total DPS, weapon mount count, and effective
/// max range for an active [`UnitState`], counting active shooting turrets (`can_shoot`),
/// honoring `unit.turrets` on Modular Spiders (`max_module_slots > 0`), respecting
/// `requires_shooter_surfaced`/`submerged`, grouping `linked_reload_turret` mounts via `max`,
/// excluding global Nuke/Anti-Nuke ordnance, and applying live `is_deployed` / `is_submerged`
/// range adjustments matching `rw-sim` (`P2CU-032`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn format_live_unit_attack_info(
    registry: &BakedRegistry,
    unit: &UnitState,
    max_module_slots: u8,
) -> Option<(String, f32, f32, usize)> {
    struct LiveMount {
        weapon_id: rw_types::WeaponId,
        turret_spec: Option<rw_sim::TurretSpec>,
        is_modular: bool,
        linked_root: Option<usize>,
    }

    let proto = registry.unit(unit.unit_type)?;
    let profile = rw_sim::UnitSimProfile::derive_from_proto_in_registry(proto, registry);
    let deployed_bonus = if unit.is_deployed {
        profile.deployed_range_bonus.to_f32().max(0.0)
    } else {
        0.0
    };

    // Compute linked_reload_turret connected components so mutually exclusive ground/air mounts
    // (e.g. Heavy Tank) never double-count into combined live DPS!
    let n_turrets = profile.turrets.len();
    let mut parent: Vec<usize> = (0..n_turrets).collect();
    let find_root = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    for (i, ts) in profile.turrets.iter().enumerate() {
        if !ts.can_shoot {
            continue;
        }
        if let Some(partner) = ts.linked_reload_turret.filter(|&p| p < n_turrets) {
            let ra = find_root(&mut parent, i);
            let rb = find_root(&mut parent, partner);
            parent[ra.max(rb)] = ra.min(rb);
        }
    }
    let mut root_counts: BTreeMap<usize, usize> = BTreeMap::new();
    for (i, ts) in profile.turrets.iter().enumerate() {
        if ts.can_shoot {
            *root_counts.entry(find_root(&mut parent, i)).or_insert(0) += 1;
        }
    }

    let mut mounts: Vec<LiveMount> = Vec::new();
    if max_module_slots > 0 {
        for (idx, t) in unit.turrets.iter().enumerate() {
            if let Some(att_idx) = t.attachment {
                // P2CU-032: Resolve authoritative modular slot turret spec for reload delays!
                let slot_idx = usize::from(att_idx);
                let mod_spec = unit.modular_slots.get(slot_idx).map(|s| {
                    rw_sim::specs::modular_slot_turret_spec(slot_idx, s.kind, t.weapon_id)
                });
                mounts.push(LiveMount {
                    weapon_id: t.weapon_id,
                    turret_spec: mod_spec,
                    is_modular: true,
                    linked_root: None,
                });
            } else {
                let ts = profile.turrets.get(idx).copied();
                if ts.is_some_and(|spec| !spec.can_shoot) {
                    continue;
                }
                let lr = if idx < n_turrets {
                    let r = find_root(&mut parent, idx);
                    (root_counts.get(&r).copied().unwrap_or(0) > 1).then_some(r)
                } else {
                    None
                };
                mounts.push(LiveMount {
                    weapon_id: t.weapon_id,
                    turret_spec: ts,
                    is_modular: false,
                    linked_root: lr,
                });
            }
        }
    } else if !profile.turrets.is_empty() {
        for (idx, ts) in profile.turrets.iter().enumerate() {
            if !ts.can_shoot {
                continue;
            }
            let wid = if profile.submerged_form(unit) {
                ts.submerged_weapon_id.unwrap_or(ts.weapon_id)
            } else {
                ts.weapon_id
            };
            let r = find_root(&mut parent, idx);
            let lr = (root_counts.get(&r).copied().unwrap_or(0) > 1).then_some(r);
            mounts.push(LiveMount {
                weapon_id: wid,
                turret_spec: Some(*ts),
                is_modular: false,
                linked_root: lr,
            });
        }
    } else {
        for wid in proto_shooting_weapon_ids(proto) {
            mounts.push(LiveMount {
                weapon_id: wid,
                turret_spec: None,
                is_modular: false,
                linked_root: None,
            });
        }
    }
    if mounts.is_empty() {
        return None;
    }

    let mut max_range = 0.0_f32;
    let mut active_mounts = 0_usize;
    let mut grouped: BTreeMap<(i32, u32), u32> = BTreeMap::new();
    let mut group_ground_dps: BTreeMap<usize, f32> = BTreeMap::new();
    let mut group_air_dps: BTreeMap<usize, f32> = BTreeMap::new();
    let mut group_sub_dps: BTreeMap<usize, f32> = BTreeMap::new();
    let mut next_indep_group = 10_000_usize;

    for mount in mounts {
        let Some(w) = registry.weapon(mount.weapon_id) else {
            continue;
        };
        if matches!(
            w.kind,
            rw_types::ProjectileKind::Nuke | rw_types::ProjectileKind::AntiNuke
        ) {
            continue;
        }
        let w_prof = rw_sim::WeaponSimProfile::derive_from_proto(w);
        if (w_prof.requires_shooter_submerged && !profile.submerged_form(unit))
            || (w_prof.requires_shooter_surfaced && profile.submerged_form(unit))
        {
            continue;
        }
        let dep_bonus = if unit.is_deployed
            && mount
                .turret_spec
                .as_ref()
                .is_none_or(|ts| ts.applies_deployed_range_bonus)
        {
            deployed_bonus
        } else {
            0.0
        };
        let base_range = if !mount.is_modular
            && let Some(sub_ovr) = profile.live_range_override(unit)
        {
            sub_ovr.to_f32()
        } else {
            w_prof.effective_range.to_f32()
        };
        let mut eff_range = (base_range + dep_bonus).max(0.0);
        if !mount.is_modular
            && let Some(global_bits) = profile.max_attack_range_px_bits
        {
            let base_g = if let Some(sr) = profile.live_range_override(unit) {
                sr.to_f32()
            } else {
                f32::from_bits(global_bits) / 20.0_f32
            };
            eff_range = eff_range.min((base_g + dep_bonus).max(0.0));
        }
        if let Some(ts) = &mount.turret_spec
            && let Some(limit_bits) = ts.limiting_range_px_bits
        {
            let lim = (f32::from_bits(limit_bits) / 20.0_f32 + dep_bonus).max(0.0);
            eff_range = eff_range.min(lim);
        }
        max_range = max_range.max(eff_range);
        let shots = u32::from(w_prof.salvo_count.max(1));
        #[allow(clippy::cast_precision_loss)]
        let delay = mount
            .turret_spec
            .as_ref()
            .map_or(w.reload_ticks.max(1) as f32, |spec| {
                rw_sim::combat::resolve_mount_base_delay_f32(
                    spec,
                    w_prof,
                    w.reload_ticks,
                    unit.is_deployed,
                    if unit.is_deployed {
                        profile.deployed_reload_mult_pct
                    } else {
                        100
                    },
                )
            });
        #[allow(clippy::cast_precision_loss)]
        let mount_dps = if delay > 0.0 {
            ((w.damage.max(0) * i32::try_from(shots).unwrap_or(1)) as f32)
                * (SIM_TICK_HZ as f32 / delay)
        } else {
            0.0
        };
        let hits_ground = !w_prof.submerged_target_only
            && w.can_target_domains.iter().any(|d| {
                matches!(
                    d,
                    MoveDomain::Land
                        | MoveDomain::Hover
                        | MoveDomain::Naval
                        | MoveDomain::Amphibious
                )
            });
        let hits_air =
            !w_prof.submerged_target_only && w.can_target_domains.contains(&MoveDomain::Air);
        let hits_sub = w_prof.hits_submerged || w_prof.submerged_target_only;
        let g = mount.linked_root.unwrap_or_else(|| {
            let id = next_indep_group;
            next_indep_group += 1;
            id
        });
        if hits_ground {
            group_ground_dps
                .entry(g)
                .and_modify(|v| *v = v.max(mount_dps))
                .or_insert(mount_dps);
        }
        if hits_air {
            group_air_dps
                .entry(g)
                .and_modify(|v| *v = v.max(mount_dps))
                .or_insert(mount_dps);
        }
        if hits_sub {
            group_sub_dps
                .entry(g)
                .and_modify(|v| *v = v.max(mount_dps))
                .or_insert(mount_dps);
        }
        *grouped
            .entry((w.damage.max(0), delay.to_bits()))
            .or_insert(0) += shots;
        active_mounts += 1;
    }
    if grouped.is_empty() {
        return None;
    }
    let peak_ground: f32 = group_ground_dps.values().copied().sum();
    let peak_air: f32 = group_air_dps.values().copied().sum();
    let peak_sub: f32 = group_sub_dps.values().copied().sum();
    let total_dps = peak_ground.max(peak_air).max(peak_sub);
    let mut entries: Vec<((i32, u32), u32)> = grouped.into_iter().collect();
    entries.sort_by(|a, b| b.0.0.cmp(&a.0.0).then_with(|| a.0.1.cmp(&b.0.1)));
    let mut parts = Vec::with_capacity(entries.len().min(2));
    for ((dmg, reload_ticks), shots) in entries.into_iter().take(2) {
        #[allow(clippy::cast_precision_loss)]
        let reload_s = f32::from_bits(reload_ticks) / SIM_TICK_HZ as f32;
        if shots > 1 {
            parts.push(format!("{dmg}×{shots}/{reload_s:.1}s"));
        } else {
            parts.push(format!("{dmg}/{reload_s:.1}s"));
        }
    }
    Some((parts.join(" + "), max_range, total_dps, active_mounts))
}

/// Formats the weapon attack cadence string (`dmg × N / Ts`) and max firing range for `utype`
/// using the canonical mode/target/cooldown-aware [`describe_unit_weapons`] readout (`UI-018`).
#[must_use]
pub fn format_unit_attack_cadence(
    registry: &BakedRegistry,
    utype: UnitTypeId,
) -> Option<(String, f32)> {
    let proto = registry.unit(utype)?;
    let readout = describe_unit_weapons(None, registry, proto, None);
    if readout.channels.is_empty() {
        return None;
    }
    let mut parts = Vec::with_capacity(readout.channels.len().min(2));
    for ch in readout.channels.iter().take(2) {
        let mode_suffix = ch
            .mode_tag
            .map_or_else(String::new, |tag| format!(" [{tag}]"));
        let base = if ch.salvo > 1 {
            format!(
                "{}×{}/{:.1}s{mode_suffix}",
                ch.damage, ch.salvo, ch.reload_secs
            )
        } else {
            format!("{}/{:.1}s{mode_suffix}", ch.damage, ch.reload_secs)
        };
        parts.push(base);
    }
    Some((parts.join(" | "), readout.max_range_tiles))
}

/// Formats a rich unit stat tooltip for `utype` (Name, Tier, Cost, Build Time, HP,
/// Shield, Armour, Energy, Attack Cadence, Range, Speed, Income, and Special Traits).
#[must_use]
pub fn format_unit_stat_tooltip(
    runner: &MatchRunner,
    utype: UnitTypeId,
    header_override: Option<&str>,
    action_hint: Option<&str>,
) -> String {
    format_unit_stat_tooltip_with_cost(runner, utype, header_override, action_hint, None)
}

#[must_use]
#[allow(clippy::too_many_lines)]
fn format_unit_stat_tooltip_with_cost(
    runner: &MatchRunner,
    utype: UnitTypeId,
    header_override: Option<&str>,
    action_hint: Option<&str>,
    cost_override: Option<i32>,
) -> String {
    let reg = runner.world.registry();
    let Some(proto) = reg.unit(utype) else {
        return header_override.unwrap_or("Unit").to_owned();
    };
    let prof = runner.world.unit_profile(utype);
    let tier_label = match prof.tech_tier {
        4.. => "Experimental (T4)",
        3 => "Tier 3",
        2 => "Tier 2",
        _ => "Tier 1",
    };
    let title = header_override.unwrap_or(&proto.display_name);
    let mut lines = vec![format!("{title}  [{tier_label}]")];

    let display_cost = cost_override.unwrap_or_else(|| effective_unit_display_cost(proto, prof));
    let build_secs = effective_unit_build_time_secs(Some(&runner.world), proto, prof);
    lines.push(format!(
        "Cost: {}  |  Build: {:.1}s",
        format_credits(display_cost),
        build_secs
    ));

    let mut vitals = format!("HP: {}", proto.max_hp);
    if proto.max_shield > 0 {
        let _ = write!(vitals, "  |  Shield: {}", proto.max_shield);
    }
    let armour = prof.armour.max(proto.traits.armour);
    if armour > 0 {
        let _ = write!(vitals, "  |  Armour: {armour}");
    }
    if prof.max_energy > Fixed::ZERO {
        let _ = write!(vitals, "  |  Energy: {:.0}", prof.max_energy.to_f32());
    }
    lines.push(vitals);

    let weapon_readout = describe_unit_weapons(Some(&runner.world), reg, proto, None);
    let peak_dps = weapon_readout
        .peak_ground_dps
        .max(weapon_readout.peak_air_dps)
        .max(weapon_readout.peak_sub_dps);
    if !weapon_readout.channels.is_empty() {
        let hits_ground = weapon_readout.channels.iter().any(|c| c.hits_ground);
        let hits_air = weapon_readout.channels.iter().any(|c| c.hits_air);
        let hits_sub = weapon_readout.channels.iter().any(|c| c.hits_submerged);
        let target_tag = match (hits_ground, hits_air, hits_sub) {
            (true, true, true) => "Ground/Air/Sub",
            (true, true, false) => "Ground/Air",
            (true, false, true) => "Ground/Sea/Sub",
            (false, true, _) => "Anti-Air",
            (true, false, false) => "Ground/Sea",
            (false, false, true) => "Submerged",
            (false, false, false) => "Special",
        };
        let cadence_parts: Vec<String> = weapon_readout
            .channels
            .iter()
            .take(2)
            .map(|ch| {
                let mode_suffix = ch
                    .mode_tag
                    .map_or_else(String::new, |tag| format!(" [{tag}]"));
                if ch.salvo > 1 {
                    format!(
                        "{}×{}/{:.1}s{mode_suffix}",
                        ch.damage, ch.salvo, ch.reload_secs
                    )
                } else {
                    format!("{}/{:.1}s{mode_suffix}", ch.damage, ch.reload_secs)
                }
            })
            .collect();
        let cadence = if cadence_parts.is_empty() {
            String::from("Special")
        } else {
            cadence_parts.join(" | ")
        };
        lines.push(format!(
            "Attack: {cadence} (DPS: {peak_dps:.0})  |  Range: {:.1}t  [{target_tag}]",
            weapon_readout.max_range_tiles
        ));
    }

    let mut mob_econ = Vec::new();
    if !prof.is_structure && proto.move_speed > Fixed::ZERO {
        mob_econ.push(format!("Speed: {:.1}", proto.move_speed.to_f32()));
    }
    // P2CU-033 / P3CU-005: Scale per-40-tick-cycle `prof.income_per_sec` into real credits/second
    // matching `SimWorld::player_income_per_sec` (`effective_player_income_pct * 3 / 200`,
    // upkeep `* 3 / 2`, custom `generation_delay_ticks` normalized).
    let eff_income = effective_unit_income_per_sec(
        Some(&runner.world),
        runner.active_viewer_player(),
        runner.active_viewer_team(),
        prof.income_per_sec,
        prof.generation_delay_ticks,
    );
    if eff_income > 0 {
        mob_econ.push(format!("Income: +${eff_income}/s"));
    } else if eff_income < 0 {
        mob_econ.push(format!("Upkeep: -${}/s", eff_income.unsigned_abs()));
    }
    if !mob_econ.is_empty() {
        lines.push(mob_econ.join("  |  "));
    }

    let mut traits: Vec<String> = Vec::new();
    match proto.move_domain {
        MoveDomain::Air => traits.push(String::from("Air")),
        MoveDomain::Naval => traits.push(String::from("Naval")),
        MoveDomain::Hover => traits.push(String::from("Hover")),
        MoveDomain::Amphibious => traits.push(String::from("Amphibious")),
        MoveDomain::Land => {}
    }
    if prof.submerged_only {
        traits.push(String::from("Submerged-Only"));
    } else if prof.can_submerge {
        traits.push(String::from("Submersible"));
    }
    if prof.is_stealth {
        traits.push(String::from("Stealth"));
    }
    if prof.detects_stealth_range > Fixed::ZERO {
        traits.push(String::from("Detector"));
    }
    if prof.radar_range > Fixed::ZERO {
        traits.push(String::from("Radar"));
    }
    if prof.laser_defense.is_some() {
        traits.push(String::from("Laser Defense"));
    }
    if prof.nuke_spec.is_some() {
        traits.push(String::from("Nuclear Silo"));
    }
    if prof.anti_nuke_spec.is_some() {
        traits.push(String::from("Anti-Nuke Defense"));
    }
    if prof.transport_capacity > 0 {
        traits.push(format!("Transport ({} slots)", prof.transport_capacity));
    }
    if prof.max_module_slots > 0 {
        traits.push(format!("Modular ({} slots)", prof.max_module_slots));
    }
    if prof.build_power > 0 {
        traits.push(format!("Builder ({} BP)", prof.build_power));
    }
    if prof.can_reclaim {
        traits.push(String::from("Reclaim"));
    }
    if prof.revert_to.is_some() {
        traits.push(String::from("Revertible"));
    }
    if !traits.is_empty() {
        lines.push(format!("Traits: {}", traits.join(", ")));
    }
    if let Some(hint) = action_hint {
        lines.push(hint.to_owned());
    }
    lines.join("\n")
}

/// Measured screen-space bounds of the active in-game HUD clusters for layout verification.
#[derive(Clone, Debug)]
pub struct HudLayoutMetrics {
    /// Full viewport bounds in logical pixels.
    pub viewport_rect: Rect,
    /// Top-left compact square minimap bounds.
    pub minimap_rect: Option<Rect>,
    /// Top-left micro-control strip bounds (right alongside minimap).
    pub micro_controls_rect: Option<Rect>,
    /// Top-right credits, income, timer, and compact Auto-Micro pill bounds.
    pub resources_rect: Option<Rect>,
    /// Bottom-left context-sensitive selection / groups strip bounds (`None` when nothing selected).
    pub selection_rect: Option<Rect>,
    /// Right-hand unit info, build/production grid & plain-English orders sidebar
    /// (`None` when nothing selected).
    pub build_action_rect: Option<Rect>,
    /// Bounds of the first tile inside the build/production/ability grid (if any tiles are shown).
    pub first_grid_tile_rect: Option<Rect>,
    /// Optional top-center command/flank notification pill bounds.
    pub toast_rect: Option<Rect>,
    /// Optional persistent top-center `"Out of Production"` warning pill bounds.
    pub out_of_production_rect: Option<Rect>,
    /// Optional top-center Survival Wave countdown / wave banner bounds.
    pub survival_banner_rect: Option<Rect>,
    /// Optional Sandbox right-side panel bounds.
    pub sandbox_rect: Option<Rect>,
    /// Optional Replay top-center bar bounds.
    pub replay_rect: Option<Rect>,
    /// Optional live toggleable Leaderboard widget bounds (below minimap when enabled).
    pub leaderboard_rect: Option<Rect>,
    /// Optional clickable War Log ticker bounds (above bottom-left selection bar when populated).
    pub war_log_rect: Option<Rect>,
    /// Optional in-game tactical chat overlay bounds (above bottom-left selection strip).
    pub chat_rect: Option<Rect>,
    /// Optional live FPS readout pill bounds (when `show_fps == true`).
    pub fps_pill_rect: Option<Rect>,
    /// Optional F3 Mod & Perf Profiler overlay bounds (`UI-026`).
    pub profiler_rect: Option<Rect>,
    /// Optional tactical 11-kind Ping Palette bounds (`UI-026`).
    pub ping_palette_rect: Option<Rect>,
    /// Left/right widget bounding boxes per row inside `rw_hud_top_right_resources`
    /// for programmatic zero-overlap verification.
    pub resources_row_pairs: Vec<(Rect, Rect)>,
}

impl Default for HudLayoutMetrics {
    fn default() -> Self {
        Self {
            viewport_rect: Rect::NOTHING,
            minimap_rect: None,
            micro_controls_rect: None,
            resources_rect: None,
            selection_rect: None,
            build_action_rect: None,
            first_grid_tile_rect: None,
            toast_rect: None,
            out_of_production_rect: None,
            survival_banner_rect: None,
            sandbox_rect: None,
            replay_rect: None,
            leaderboard_rect: None,
            war_log_rect: None,
            chat_rect: None,
            fps_pill_rect: None,
            profiler_rect: None,
            ping_palette_rect: None,
            resources_row_pairs: Vec::new(),
        }
    }
}

impl HudLayoutMetrics {
    /// Returns all currently visible primary HUD panel rectangles (including profiler & ping palette, `UI-026`).
    #[must_use]
    pub fn active_rects(&self) -> Vec<Rect> {
        [
            self.minimap_rect,
            self.micro_controls_rect,
            self.resources_rect,
            self.selection_rect,
            self.build_action_rect,
            self.toast_rect,
            self.out_of_production_rect,
            self.survival_banner_rect,
            self.sandbox_rect,
            self.replay_rect,
            self.leaderboard_rect,
            self.war_log_rect,
            self.chat_rect,
            self.fps_pill_rect,
            self.profiler_rect,
            self.ping_palette_rect,
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// Computes total screen area covered by active HUD panels (accounting for clamped viewport bounds).
    #[must_use]
    pub fn covered_area_px(&self) -> f32 {
        let mut total = 0.0_f32;
        for r in self.active_rects() {
            let clipped = r.intersect(self.viewport_rect);
            if clipped.is_positive() {
                total += clipped.width() * clipped.height();
            }
        }
        total
    }

    /// Computes unobstructed battlefield fraction in `0.0..=1.0`.
    #[must_use]
    pub fn unobstructed_viewport_fraction(&self) -> f32 {
        let vp_area = (self.viewport_rect.width() * self.viewport_rect.height()).max(1.0);
        (1.0 - self.covered_area_px() / vp_area).clamp(0.0, 1.0)
    }

    /// Returns `true` when `pos` lies inside an interactive in-game HUD panel rectangle.
    #[must_use]
    pub fn contains_interactive_panel(&self, pos: Pos2, chat_open: bool) -> bool {
        [
            self.minimap_rect,
            self.micro_controls_rect,
            self.resources_rect,
            self.selection_rect,
            self.build_action_rect,
            self.sandbox_rect,
            self.replay_rect,
            self.leaderboard_rect,
            self.war_log_rect,
            self.profiler_rect,
            self.ping_palette_rect,
            chat_open.then_some(self.chat_rect).flatten(),
        ]
        .into_iter()
        .flatten()
        .any(|r| r.contains(pos))
    }
}

/// Renders the entire in-game desktop PC RTS HUD (with cyberpunk color accents)
/// and handles viewport & keyboard interactions.
#[allow(clippy::too_many_arguments)]
pub fn draw_in_game_hud(
    root_ui: &mut Ui,
    runner: &mut MatchRunner,
    path_bridge: &mut SmartPathBridge,
    mods: &ModBridge,
    audio: &mut SynthAudioEngine,
    edge_scroll_enabled: bool,
    quality: rw_render::RenderQuality,
) -> HudFrameAction {
    draw_in_game_hud_with_metrics(
        root_ui,
        runner,
        path_bridge,
        mods,
        audio,
        edge_scroll_enabled,
        quality,
    )
    .0
}

/// Same as [`draw_in_game_hud`], additionally returning exact measured [`HudLayoutMetrics`].
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn draw_in_game_hud_with_metrics(
    root_ui: &mut Ui,
    runner: &mut MatchRunner,
    path_bridge: &mut SmartPathBridge,
    mods: &ModBridge,
    audio: &mut SynthAudioEngine,
    edge_scroll_enabled: bool,
    quality: rw_render::RenderQuality,
) -> (HudFrameAction, HudLayoutMetrics) {
    let ctx = root_ui.ctx().clone();
    let mut action = HudFrameAction::default();
    let screen_rect = ctx.content_rect();
    let ui_scale = read_ui_scale_from_egui_ctx(&ctx);
    runner.set_ui_scale_factor(ui_scale);
    runner.input.ui_scale = ui_scale;
    let egui_viewport = [screen_rect.width().max(1.0), screen_rect.height().max(1.0)];
    let bf_viewport = egui_viewport_to_battlefield_logical(egui_viewport, ui_scale);
    runner.last_viewport = bf_viewport;

    let mut metrics = HudLayoutMetrics {
        viewport_rect: screen_rect,
        ..HudLayoutMetrics::default()
    };

    let accent_cyan = rgba8_to_color32(CYBERPUNK_HUD.accent_cyan);
    let accent_magenta = rgba8_to_color32(CYBERPUNK_HUD.accent_magenta);
    let accent_amber = rgba8_to_color32(CYBERPUNK_HUD.accent_amber);

    // Sync Replay observer perspective & 0-human AI-vs-AI observer override so selection,
    // pruning, and order gating stay strictly accurate on every frame.
    runner.input.replay_viewer = (runner.mode == GameModeKind::Replay)
        .then(|| (runner.active_viewer_team(), runner.is_observer_reveal_all()));
    runner
        .input
        .set_observer_override(runner.is_local_observer());

    // Flush any coalesced pending replay seek target cleanly (`UI-017`).
    if runner.mode == GameModeKind::Replay {
        runner.flush_pending_replay_seek(quality);
    }

    let modal_blocking = runner.input.show_pause_menu
        || runner.input.show_in_game_settings
        || runner.input.show_players_panel
        || runner.input.show_help_modal
        || runner.input.show_keybinds_overlay
        || runner.input.external_modal_blocking
        || (runner.match_outcome.is_some() && !runner.outcome_dismissed);

    // Clear non-text-edit egui focus ONLY during unobstructed InGame play (never while a modal is
    // open so Tab / Shift+Tab keyboard focus works cleanly inside Pause/Settings/Outcome modals, `UI-009`!).
    if !modal_blocking && !ctx.text_edit_focused() {
        ctx.memory_mut(|mem| {
            if let Some(focused_id) = mem.focused() {
                mem.surrender_focus(focused_id);
            }
        });
    }
    if modal_blocking {
        runner.input.box_drag_start_world = None;
        runner.input.box_drag_end_world = None;
        runner.input.box_drag_start_screen = None;
        runner.input.cancel_build_drag();
        runner.input.cancel_rmb_drag();
        runner.input.show_ping_palette = false;
        // Never allow in-game chat to stay open / steal focus over any active modal!
        if runner.input.chat_open {
            runner.input.chat_open = false;
        }
    }

    // 1. Handle RTS keyboard & viewport mouse controls (respecting modals, text-edit focus, & chat!)
    let was_chat_open = runner.input.chat_open;
    let rebind_captured_this_frame = handle_rts_keyboard_and_camera(
        &ctx,
        runner,
        audio,
        &mut action,
        edge_scroll_enabled,
        egui_viewport,
        bf_viewport,
        ui_scale,
        modal_blocking,
    );
    let modal_after_keys = runner.input.show_pause_menu
        || runner.input.show_in_game_settings
        || runner.input.show_players_panel
        || runner.input.show_help_modal
        || runner.input.show_keybinds_overlay
        || (runner.match_outcome.is_some() && !runner.outcome_dismissed);
    if modal_after_keys && runner.input.chat_open {
        runner.input.chat_open = false;
    }
    if runner.input.chat_open && runner.input.is_ui_hidden() {
        runner.input.hide_ui = false;
        runner.input.hide_ui_temp = false;
        runner.input.hide_ui_temp_remaining_secs = 0.0;
    }
    let chat_opened_this_frame = !was_chat_open && runner.input.chat_open && !modal_after_keys;
    let hud_disabled = modal_blocking || modal_after_keys;

    let ui_hidden = runner.input.is_ui_hidden() && !modal_after_keys;
    let mut chat_bottom_offset = -HUD_MARGIN;
    let mut chat_max_w = (screen_rect.width() - HUD_MARGIN * 2.0).clamp(160.0, 420.0);
    let mut left_top_occupied_bottom = HUD_MARGIN;
    let mut ping_palette_drawn_rect: Option<Rect> = None;

    if !ui_hidden {
        // 3. Top-Left: True-Aspect Minimap + Compact Ping / Zoom Strip (`Order::Middle`)
        let minimap_outer =
            draw_top_left_minimap(&ctx, runner, path_bridge, audio, bf_viewport, hud_disabled);
        metrics.minimap_rect = Some(minimap_outer);
        left_top_occupied_bottom = minimap_outer.max.y + 6.0;

        let micro_outer = draw_top_left_micro_controls(
            &ctx,
            runner,
            audio,
            Pos2::new(minimap_outer.max.x + 6.0, HUD_MARGIN),
            hud_disabled,
        );
        metrics.micro_controls_rect = Some(micro_outer);

        if runner.input.show_fps {
            metrics.fps_pill_rect = Some(draw_fps_pill(
                &ctx,
                runner.perf.fps,
                Pos2::new(micro_outer.max.x + 6.0, HUD_MARGIN),
            ));
        }

        if runner.input.show_ping_palette && !hud_disabled && !runner.is_local_observer() {
            let pp_rect = draw_tactical_ping_palette(
                &ctx,
                runner,
                audio,
                Pos2::new(micro_outer.min.x, micro_outer.max.y + 4.0),
            );
            ping_palette_drawn_rect = Some(pp_rect);
            metrics.ping_palette_rect = Some(pp_rect);
        }

        // 4. Top-Right: Crisp Minimal Credits, Income, Timer, Real Unit Cap, Adaptive Speed & Auto-Micro
        let (resources_outer, resources_row_pairs) =
            draw_top_right_resources(&ctx, runner, path_bridge, audio, &mut action, hud_disabled);
        metrics.resources_rect = Some(resources_outer);
        metrics.resources_row_pairs = resources_row_pairs;

        // 5. Replay Mode Floating Controls Bar (only in Replay mode; constrained cleanly between top
        //    corners on wide screens or docked cleanly below top bars on compact <850px widths!)
        let mut replay_below_top = false;
        if runner.mode == GameModeKind::Replay {
            let left_edge = metrics.fps_pill_rect.map_or(micro_outer.max.x, |r| r.max.x);
            let center_x = screen_rect.center().x;
            let left_room = center_x - left_edge - 8.0;
            let right_room = resources_outer.min.x - center_x - 8.0;
            let sym_room = 2.0 * left_room.min(right_room);
            if sym_room >= 248.0 {
                let center_max_w = sym_room.clamp(248.0, 440.0);
                metrics.replay_rect = Some(draw_replay_bar(
                    &ctx,
                    runner,
                    audio,
                    quality,
                    center_max_w,
                    None,
                    hud_disabled,
                ));
            } else {
                replay_below_top = true;
                let below_y = micro_outer.max.y.max(resources_outer.max.y) + 6.0;
                let below_left = minimap_outer.max.x + 6.0;
                let below_max_w = (screen_rect.max.x - HUD_MARGIN - below_left).clamp(220.0, 440.0);
                metrics.replay_rect = Some(draw_replay_bar(
                    &ctx,
                    runner,
                    audio,
                    quality,
                    below_max_w,
                    Some(Pos2::new(below_left, below_y)),
                    hud_disabled,
                ));
            }
        }

        // 6. Sandbox Mode Right-Side Panel (only in Sandbox mode; adapts width cleanly on compact screens)
        let has_selection = !runner.input.selected.is_empty();
        let compact_sandbox_w = if runner.mode == GameModeKind::Sandbox {
            if screen_rect.width() < 700.0 && has_selection {
                194.0
            } else if screen_rect.width() < 800.0 && has_selection {
                208.0
            } else if screen_rect.width() < 910.0 && has_selection {
                224.0
            } else {
                SANDBOX_PANEL_WIDTH
            }
        } else {
            SANDBOX_PANEL_WIDTH
        };
        let compact_sidebar_w = if runner.mode == GameModeKind::Sandbox && has_selection {
            if screen_rect.width() < 700.0 {
                214.0
            } else if screen_rect.width() < 800.0 {
                230.0
            } else if screen_rect.width() < 910.0 {
                244.0
            } else {
                RW_SIDEBAR_WIDTH
            }
        } else {
            RW_SIDEBAR_WIDTH.min((screen_rect.width() - HUD_MARGIN * 2.0).max(200.0))
        };
        let sandbox_gap = if screen_rect.width() < 700.0 {
            6.0
        } else {
            8.0
        };

        let sandbox_offset_x = if runner.mode == GameModeKind::Sandbox {
            let top_y = resources_outer.max.y + 6.0;
            let sb_rect = draw_sandbox_panel(
                &ctx,
                runner,
                mods,
                audio,
                quality,
                &mut action,
                top_y,
                compact_sandbox_w,
                hud_disabled,
            );
            metrics.sandbox_rect = Some(sb_rect);
            sb_rect.width().max(compact_sandbox_w) + sandbox_gap
        } else {
            0.0
        };

        // 7. Context-Sensitive Right Sidebar + Bottom-Left Selection/Groups Strip
        //    Selection/subgroups appear when units are selected; populated control groups remain
        //    independently recallable even when nothing is selected (`UI-025`)!
        let has_populated_groups = runner.input.control_groups.iter().any(|g| !g.is_empty());
        if has_selection {
            let mut sidebar_top_y = resources_outer.max.y + 6.0;
            if replay_below_top && let Some(rp_rect) = metrics.replay_rect {
                sidebar_top_y = sidebar_top_y.max(rp_rect.max.y + 6.0);
            }
            let (sidebar_rect, first_tile_rect) = draw_right_rw_sidebar(
                &ctx,
                runner,
                audio,
                sidebar_top_y,
                sandbox_offset_x,
                compact_sidebar_w,
                hud_disabled,
            );
            metrics.build_action_rect = sidebar_rect;
            metrics.first_grid_tile_rect = first_tile_rect;
        }
        if (has_selection && runner.input.show_selected_unit_list) || has_populated_groups {
            let right_cluster_min_x = [
                metrics.build_action_rect.map(|r| r.min.x),
                metrics.sandbox_rect.map(|r| r.min.x),
            ]
            .into_iter()
            .flatten()
            .fold(screen_rect.max.x - HUD_MARGIN, f32::min);
            let sel_max_w = (right_cluster_min_x - HUD_MARGIN - 8.0).clamp(150.0, 360.0);
            metrics.selection_rect =
                draw_bottom_left_selection(&ctx, runner, audio, sel_max_w, hud_disabled);
        }

        let right_cluster_min_x = [
            metrics.build_action_rect.map(|r| r.min.x),
            metrics.sandbox_rect.map(|r| r.min.x),
        ]
        .into_iter()
        .flatten()
        .fold(screen_rect.max.x - HUD_MARGIN, f32::min);
        chat_max_w = (right_cluster_min_x - HUD_MARGIN - 8.0).clamp(160.0, 420.0);

        // 8. Top-Center Status Banners, MP Disconnect / Stall Banner, Out-of-Production Pill & Toasts
        //    Computed strictly against exact top-left, top-right, replay, sandbox, and sidebar bounds!
        let top_left_edge = metrics.fps_pill_rect.map_or(micro_outer.max.x, |r| r.max.x);
        let top_right_edge = resources_outer.min.x;
        let below_top_y = micro_outer
            .max
            .y
            .max(resources_outer.max.y)
            .max(metrics.replay_rect.map_or(0.0, |r| r.max.y))
            + 6.0;
        let mut next_banner_min_y: Option<f32> = None;

        let is_read_only = runner.is_local_read_only();
        let viewer = runner.active_viewer_team();
        if let Some(surv) = runner.world.survival_state() {
            let slot = compute_top_center_banner_slot(
                screen_rect,
                top_left_edge,
                top_right_edge,
                minimap_outer,
                right_cluster_min_x,
                below_top_y,
                metrics.replay_rect.is_some(),
                false,
                next_banner_min_y,
            );
            let next_preview = runner.world.survival_next_wave_preview();
            let surv_rect = draw_survival_wave_banner(
                &ctx,
                surv,
                runner.world.sim_clock_ms(),
                next_preview.as_deref(),
                accent_cyan,
                accent_amber,
                slot.pos,
                slot.max_width,
            );
            metrics.survival_banner_rect = Some(surv_rect);
            next_banner_min_y = Some(surv_rect.max.y + 4.0);
        }
        if !is_read_only && runner.world.is_team_out_of_production(viewer) {
            let slot = compute_top_center_banner_slot(
                screen_rect,
                top_left_edge,
                top_right_edge,
                minimap_outer,
                right_cluster_min_x,
                below_top_y,
                metrics.replay_rect.is_some(),
                false,
                next_banner_min_y,
            );
            let oop_rect = draw_out_of_production_banner(&ctx, slot.pos, slot.max_width);
            metrics.out_of_production_rect = Some(oop_rect);
            next_banner_min_y = Some(oop_rect.max.y + 4.0);
        }

        if let Some(banner) = &runner.mp_disconnect_banner {
            let danger = rgba8_to_color32(CYBERPUNK_HUD.alert_danger);
            let slot = compute_top_center_banner_slot(
                screen_rect,
                top_left_edge,
                top_right_edge,
                minimap_outer,
                right_cluster_min_x,
                below_top_y,
                metrics.replay_rect.is_some(),
                true,
                next_banner_min_y,
            );
            metrics.toast_rect = Some(draw_mp_disconnect_banner(
                &ctx,
                banner,
                danger,
                accent_cyan,
                accent_amber,
                slot.pos,
                slot.max_width,
                runner.can_reconnect_mp,
                runner.reconnecting_mp,
                runner.can_drop_offline_mp,
                &mut action,
                audio,
                hud_disabled,
            ));
        } else if let Some(stall_label) = runner.waiting_for_peer_label().or_else(|| {
            if runner.mode == GameModeKind::Multiplayer && runner.clock_paused() {
                Some(String::from("Game Paused"))
            } else {
                runner.surrender_prompt.map(|(votes, total)| {
                    format!("Votes to surrender {votes}/{total} · Esc to vote")
                })
            }
        }) {
            let slot = compute_top_center_banner_slot(
                screen_rect,
                top_left_edge,
                top_right_edge,
                minimap_outer,
                right_cluster_min_x,
                below_top_y,
                metrics.replay_rect.is_some(),
                false,
                next_banner_min_y,
            );
            metrics.toast_rect = Some(draw_top_center_toast(
                &ctx,
                &stall_label,
                accent_amber,
                slot.pos,
                slot.max_width,
            ));
        } else if let Some(banner) = runner.input.mode.banner_label() {
            let slot = compute_top_center_banner_slot(
                screen_rect,
                top_left_edge,
                top_right_edge,
                minimap_outer,
                right_cluster_min_x,
                below_top_y,
                metrics.replay_rect.is_some(),
                false,
                next_banner_min_y,
            );
            metrics.toast_rect = Some(draw_top_center_toast(
                &ctx,
                banner,
                accent_amber,
                slot.pos,
                slot.max_width,
            ));
        } else if let Some(toast) = &runner.input.toast {
            let col = if toast.is_smart_flank {
                accent_cyan
            } else {
                accent_magenta
            };
            let slot = compute_top_center_banner_slot(
                screen_rect,
                top_left_edge,
                top_right_edge,
                minimap_outer,
                right_cluster_min_x,
                below_top_y,
                metrics.replay_rect.is_some(),
                false,
                next_banner_min_y,
            );
            metrics.toast_rect = Some(draw_top_center_toast(
                &ctx,
                &toast.text,
                col,
                slot.pos,
                slot.max_width,
            ));
        }

        // Advance left_top_occupied_bottom if a dropped banner sits on the left column below minimap
        for b_rect in [
            metrics.survival_banner_rect,
            metrics.out_of_production_rect,
            metrics.toast_rect,
        ]
        .into_iter()
        .flatten()
        {
            if b_rect.min.x < minimap_outer.max.x + 12.0 && b_rect.max.y > left_top_occupied_bottom
            {
                left_top_occupied_bottom = b_rect.max.y + 6.0;
            }
        }

        // Reserve space for bottom-left selection + chat so upper left-column feeds
        // (leaderboard, profiler) never collide with chat or selection at 720p (`UI-026`).
        let chat_reserve_h = if runner.input.chat_open {
            92.0
        } else if runner.input.show_player_chat && !runner.chat_messages.is_empty() {
            52.0
        } else {
            0.0
        };
        let left_bottom_reserved_top = metrics
            .selection_rect
            .map_or(screen_rect.max.y - HUD_MARGIN, |r| r.min.y - 8.0)
            - chat_reserve_h;

        // 8b. Live Toggleable Leaderboard (compact panel below top-left minimap when active;
        //     yields when F3 profiler is open on compact viewports so panels never overlap, `UI-026`)
        if runner.leaderboard_metric != LeaderboardMetric::None {
            let lb_bottom_limit = if runner.input.show_profiler_overlay {
                left_bottom_reserved_top - 172.0
            } else {
                left_bottom_reserved_top - 6.0
            };
            if lb_bottom_limit > left_top_occupied_bottom + 64.0 {
                let lb_rect = draw_live_leaderboard(
                    &ctx,
                    runner,
                    audio,
                    Pos2::new(HUD_MARGIN, left_top_occupied_bottom),
                    (lb_bottom_limit - left_top_occupied_bottom).clamp(48.0, 200.0),
                    hud_disabled,
                );
                metrics.leaderboard_rect = Some(lb_rect);
                left_top_occupied_bottom = lb_rect.max.y + 6.0;
            }
        }

        // 9. F3 Mod & Perf Profiler Floating Overlay (`Order::Middle` diagnostic panel, tracked in `active_rects`, `UI-026`)
        if runner.input.show_profiler_overlay {
            let prof_max_bottom = left_bottom_reserved_top - 6.0;
            if prof_max_bottom > left_top_occupied_bottom + 96.0 {
                let prof_rect = draw_profiler_overlay(
                    &ctx,
                    runner,
                    mods,
                    left_top_occupied_bottom,
                    prof_max_bottom,
                );
                if let Some(pr) = prof_rect {
                    metrics.profiler_rect = Some(pr);
                    left_top_occupied_bottom = left_top_occupied_bottom.max(pr.max.y + 6.0);
                }
            }
        }
        // Also advance left_top_occupied_bottom if ping palette reaches below minimap (`UI-026`)
        if let Some(pp) = metrics.ping_palette_rect
            && pp.min.x < chat_max_w + HUD_MARGIN
        {
            left_top_occupied_bottom = left_top_occupied_bottom.max(pp.max.y + 6.0);
        }

        chat_bottom_offset = metrics
            .selection_rect
            .map_or(-HUD_MARGIN, |r| -(screen_rect.max.y - r.min.y + 8.0));
    }

    let outcome_modal_active = runner.match_outcome.is_some() && !runner.outcome_dismissed;
    let modal_blocking_now = runner.input.show_pause_menu
        || runner.input.show_in_game_settings
        || runner.input.show_players_panel
        || runner.input.show_help_modal
        || runner.input.show_keybinds_overlay
        || runner.input.external_modal_blocking
        || outcome_modal_active;
    if modal_blocking_now && runner.input.chat_open {
        runner.input.chat_open = false;
    }

    // 9b. Enter/T/Y In-Game Tactical Chat Feed & Input Bar (`Order::Middle`, rendered BEFORE War Log
    //     so War Log receives the exact measured chat height and NEVER overlaps chat!)
    if !ui_hidden || runner.input.chat_open {
        let chat_bottom_y = screen_rect.max.y + chat_bottom_offset;
        let chat_avail_h = (chat_bottom_y - left_top_occupied_bottom - 6.0).max(0.0);
        if runner.input.chat_open || chat_avail_h >= 34.0 {
            metrics.chat_rect = draw_chat_overlay(
                &ctx,
                runner,
                audio,
                chat_bottom_offset,
                chat_max_w,
                chat_avail_h.max(36.0),
                chat_opened_this_frame,
                modal_blocking_now,
            );
        }
    }

    // 9c. Clickable War Log Feed (above bottom-left selection / actual rendered chat, strictly below minimap/leaderboard)
    if !ui_hidden
        && runner.input.show_war_log
        && !runner.war_log.is_empty()
        && !runner.input.show_profiler_overlay
    {
        let war_bottom_y = match metrics.chat_rect {
            Some(chat_r) => (chat_r.min.y - 6.0)
                .min(screen_rect.max.y + chat_bottom_offset - chat_r.height() - 6.0),
            None => screen_rect.max.y + chat_bottom_offset,
        };
        let war_bottom_offset = war_bottom_y - screen_rect.max.y;
        let avail_war_h = war_bottom_y - left_top_occupied_bottom - 6.0;
        if avail_war_h >= 42.0 {
            metrics.war_log_rect = draw_war_log_feed(
                &ctx,
                runner,
                audio,
                war_bottom_offset,
                chat_max_w.min(296.0),
                avail_war_h.clamp(42.0, 128.0),
                hud_disabled,
            );
        }
    }

    // 10. Full-screen interactive modal scrim (`Order::Foreground`, `Sense::click_and_drag`)
    //     painted above ALL `Order::Middle` HUD panels and strictly below the topmost active modal!
    if modal_blocking_now {
        egui::Area::new(egui::Id::unique("rw_modal_input_scrim"))
            .order(Order::Foreground)
            .fixed_pos(screen_rect.min)
            .interactable(true)
            .show(&ctx, |ui| {
                let (rect, _resp) =
                    ui.allocate_exact_size(screen_rect.size(), Sense::click_and_drag());
                ui.painter().rect_filled(
                    rect,
                    CornerRadius::ZERO,
                    Color32::from_rgba_unmultiplied(5, 9, 16, 178),
                );
            });
    }

    // 10b. Topmost Active Modal (priority: Outcome > Help > F1 > Quick Settings > Players > Pause)
    if let Some(outcome) = runner.match_outcome
        && !runner.outcome_dismissed
    {
        draw_match_outcome_overlay(&ctx, runner, outcome, audio, &mut action);
        if runner.outcome_dismissed {
            runner.snap_fog_smoother();
            runner.refresh_snapshot_now(quality);
        }
    } else if runner.input.show_help_modal {
        // P2CU-042: Split borrows (`&runner.world` and `&mut runner.input`) to eliminate per-frame
        // `BakedRegistry::clone()`!
        let viewer_player = runner.active_viewer_player();
        let viewer_team = runner.active_viewer_team();
        let world_ref = &runner.world;
        let input_mut = &mut runner.input;
        let mut open = input_mut.show_help_modal;
        draw_unit_encyclopedia_modal_inner(
            &ctx,
            world_ref.registry(),
            Some(world_ref),
            viewer_player,
            viewer_team,
            0.0,
            &mut input_mut.help_search_query,
            &mut input_mut.help_category,
            &mut input_mut.help_selected_unit,
            &mut open,
            audio,
        );
        input_mut.show_help_modal = open;
    } else if runner.input.show_keybinds_overlay {
        draw_keybinds_overlay(&ctx, runner, audio, &mut action, rebind_captured_this_frame);
    } else if runner.input.show_in_game_settings {
        draw_in_game_settings_overlay(&ctx, runner, path_bridge, audio, &mut action);
    } else if runner.input.show_players_panel {
        draw_players_list_overlay(&ctx, runner, audio);
    } else if runner.input.show_pause_menu {
        draw_pause_menu_overlay(&ctx, runner, audio, &mut action);
    }

    // 12. Handle world viewport mouse clicks & drag box-select (only if no modal is blocking)
    let modal_blocking_end = runner.input.show_pause_menu
        || runner.input.show_in_game_settings
        || runner.input.show_players_panel
        || runner.input.show_help_modal
        || runner.input.show_keybinds_overlay
        || runner.input.external_modal_blocking
        || (runner.match_outcome.is_some() && !runner.outcome_dismissed);
    let modal_open_this_frame = modal_blocking || modal_blocking_now || modal_blocking_end;
    let hover_pos_now = ctx.input(|i| i.pointer.hover_pos());
    let pointer_over_hud_panel = hover_pos_now.is_some_and(|p| {
        metrics.contains_interactive_panel(p, runner.input.chat_open)
            || ping_palette_drawn_rect.is_some_and(|r| r.contains(p))
    });
    let ping_palette_active_this_frame = ping_palette_drawn_rect.is_some()
        || (runner.input.show_ping_palette && !hud_disabled && !runner.is_local_observer());
    let pointer_over_ui_now = is_pointer_over_active_ui(
        &ctx,
        hover_pos_now,
        pointer_over_hud_panel,
        modal_open_this_frame,
        ping_palette_active_this_frame,
    );
    if modal_open_this_frame {
        runner.input.hovered = None;
        runner.input.build_ghost = None;
        runner.input.cancel_build_drag();
    } else {
        handle_viewport_pointer(
            &ctx,
            runner,
            path_bridge,
            audio,
            bf_viewport,
            ui_scale,
            pointer_over_ui_now,
        );
    }

    // 13. Paint egui-only world overlays (`Order::Background`, strictly behind all `Order::Middle`
    //     HUD panels and `Order::Foreground` modals) AFTER `handle_viewport_pointer` so
    //     `build_ghost`, `hovered`, and modal reticles track the exact current-frame pointer
    //     with zero 1-frame lag! Suppressed uniformly when HUD is hidden (`UI-024`).
    if !ui_hidden {
        // P2CU-102: Include both Right Sidebar and Sandbox panel bounds in `safe_world_rect`!
        let right_edge_rect = match (metrics.build_action_rect, metrics.sandbox_rect) {
            (Some(a), Some(b)) => Some(if a.min.x <= b.min.x { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        paint_world_overlays(
            &ctx,
            runner,
            bf_viewport,
            ui_scale,
            modal_open_this_frame,
            pointer_over_ui_now,
            right_edge_rect,
        );
    }

    // Track whether a TextEdit was focused this frame for Escape-unfocus gating on the next frame,
    // and surrender stray non-TextEdit button/minimap focus ONLY when no modal is open (`UI-009`).
    let te_focused = ctx.text_edit_focused();
    runner.input.was_text_edit_focused = te_focused;
    if !modal_open_this_frame && !te_focused {
        ctx.memory_mut(|mem| {
            if let Some(focused_id) = mem.focused() {
                mem.surrender_focus(focused_id);
            }
        });
    }

    (action, metrics)
}

/// Downsamples a `step_x × step_y` minimap tile block using max-fog + priority-terrain sampling.
///
/// - Never brightens pure unexplored blocks (if every tile in the block is [`FogState::Unexplored`],
///   returns [`FogState::Unexplored`] without inspecting hidden terrain).
/// - Preserves narrow scout corridors (`Explored` / `Visible` tiles win over `Unexplored`).
/// - Among non-unexplored tiles in the block, prioritizes high-signal tactical landmarks
///   (`ResourceNode` > `Bridge` > `Cliff`/`Lava` > water > open land) so scouted resource pools
///   and narrow crossings are never dropped on large maps.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn sample_minimap_block(
    map: &MapData,
    fog: &FogOfWar,
    viewer: TeamId,
    reveal_all: bool,
    tx: usize,
    ty: usize,
    step_x: usize,
    step_y: usize,
) -> Option<(TerrainKind, FogState)> {
    sample_minimap_block_visual(map, fog, viewer, reveal_all, tx, ty, step_x, step_y)
        .map(|(kind, _, state)| (kind, state))
}

/// Computes the effective passive income (or negative upkeep) per real second (`60` ticks =
/// `1.5` 40-tick cycles) for a unit or modular bonus, matching `SimWorld::player_income_per_sec`
/// (`P3CU-005`): applies global, team, and per-player income multipliers to positive generation
/// only, leaves negative upkeep unscaled, and normalizes custom `generation_delay_ticks`.
#[must_use]
pub fn effective_unit_income_per_sec(
    world: Option<&rw_sim::SimWorld>,
    viewer_player: Option<rw_types::PlayerId>,
    viewer_team: TeamId,
    base_per_cycle: i32,
    generation_delay_ticks: u16,
) -> i32 {
    const CYCLE_SCALE: i128 = 720_720;
    if base_per_cycle == 0 {
        return 0;
    }
    let base_i128 = i128::from(base_per_cycle);
    let inc_scaled = if generation_delay_ticks > 0 {
        base_i128.saturating_mul(40).saturating_mul(CYCLE_SCALE)
            / i128::from(generation_delay_ticks)
    } else {
        base_i128.saturating_mul(CYCLE_SCALE)
    };
    if inc_scaled < 0 {
        let neg = inc_scaled.saturating_mul(3) / (2_i128 * CYCLE_SCALE);
        return i32::try_from(neg).unwrap_or(i32::MIN);
    }
    let mult_pct: u32 = world.map_or(100, |w| {
        let cfg = w.config();
        viewer_player.map_or_else(
            || {
                let global = u32::from(cfg.income_multiplier_pct.max(1));
                let team_m = u32::from(
                    cfg.team_income_multiplier_pct
                        .get(&viewer_team.0)
                        .copied()
                        .unwrap_or(100),
                );
                global.saturating_mul(team_m) / 100
            },
            |pid| cfg.effective_player_income_pct(pid, viewer_team),
        )
    });
    if mult_pct == 0 {
        return 0;
    }
    let scaled = inc_scaled
        .saturating_mul(i128::from(mult_pct))
        .saturating_mul(3)
        / (200_i128 * CYCLE_SCALE);
    i32::try_from(scaled).unwrap_or(i32::MAX)
}

/// Visual-material-aware minimap block sampler (`MAP-007`), preserving fog secrecy and
/// priority terrain sampling while keeping frozen ice, temperate grass, and coastal sand
/// transitions distinct on the minimap.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn sample_minimap_block_visual(
    map: &MapData,
    fog: &FogOfWar,
    viewer: TeamId,
    reveal_all: bool,
    tx: usize,
    ty: usize,
    step_x: usize,
    step_y: usize,
) -> Option<(TerrainKind, rw_types::TerrainVisualMaterial, FogState)> {
    sample_minimap_block_with_fog_fn(map, tx, ty, step_x, step_y, |x, y| {
        if reveal_all {
            FogState::Visible
        } else {
            fog.tile_state(
                viewer,
                TilePos::new(i32::try_from(x).unwrap_or(0), i32::try_from(y).unwrap_or(0)),
            )
        }
    })
}

/// World-aware minimap block sampler honoring isolated per-player Fog of War
/// (`!world.shares_fog_with_allies()`, `P3CU-002`) and paused Sandbox `revealed_map` + `FOG: ON`
/// (`P3CU-006`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn sample_minimap_block_for_world(
    world: &rw_sim::SimWorld,
    viewer: TeamId,
    viewer_player: Option<rw_types::PlayerId>,
    shroud_disabled: bool,
    suppress_sim_reveal: bool,
    tx: usize,
    ty: usize,
    step_x: usize,
    step_y: usize,
) -> Option<(TerrainKind, rw_types::TerrainVisualMaterial, FogState)> {
    let map = world.map();
    let isolated_player = (!shroud_disabled && !world.shares_fog_with_allies())
        .then_some(viewer_player)
        .flatten();
    if let Some(vp) = isolated_player {
        return sample_minimap_block_with_fog_fn(map, tx, ty, step_x, step_y, |x, y| {
            world.player_fog_tile_state(
                vp,
                TilePos::new(i32::try_from(x).unwrap_or(0), i32::try_from(y).unwrap_or(0)),
            )
        });
    }
    if !shroud_disabled
        && suppress_sim_reveal
        && let Some(tf) = world.fog().team_fog_snapshot(viewer)
    {
        return sample_minimap_block_with_fog_snap(
            map,
            &tf,
            world.fog().is_terrain_revealed(),
            tx,
            ty,
            step_x,
            step_y,
        );
    }
    sample_minimap_block_visual(
        map,
        world.fog(),
        viewer,
        shroud_disabled,
        tx,
        ty,
        step_x,
        step_y,
    )
}

fn sample_minimap_block_with_fog_fn(
    map: &MapData,
    tx: usize,
    ty: usize,
    step_x: usize,
    step_y: usize,
    mut tile_fog_fn: impl FnMut(usize, usize) -> FogState,
) -> Option<(TerrainKind, rw_types::TerrainVisualMaterial, FogState)> {
    let tiles_w = usize::from(map.width);
    let tiles_h = usize::from(map.height);
    if tx >= tiles_w || ty >= tiles_h || tiles_w == 0 || tiles_h == 0 {
        return None;
    }
    let end_x = tx.saturating_add(step_x.max(1)).min(tiles_w);
    let end_y = ty.saturating_add(step_y.max(1)).min(tiles_h);
    let fallback_idx = ty * tiles_w + tx;
    let fallback_kind = *map.tiles.get(fallback_idx)?;
    let fallback_vmat = map.visual_material.get(fallback_idx).copied().map_or(
        rw_types::TerrainVisualMaterial::Default,
        rw_types::TerrainVisualMaterial::from_u8,
    );

    let mut max_fog = FogState::Unexplored;
    let mut best_kind = fallback_kind;
    let mut best_vmat = fallback_vmat;
    let mut best_score = 0_u8;

    for y in ty..end_y {
        let row_base = y * tiles_w;
        for x in tx..end_x {
            let idx = row_base + x;
            let Some(&kind) = map.tiles.get(idx) else {
                continue;
            };
            let tile_fog = tile_fog_fn(x, y);
            let fog_rank = match tile_fog {
                FogState::Unexplored => 0_u8,
                FogState::Explored => 1,
                FogState::Visible => 2,
            };
            let cur_max_rank = match max_fog {
                FogState::Unexplored => 0_u8,
                FogState::Explored => 1,
                FogState::Visible => 2,
            };
            if fog_rank > cur_max_rank {
                max_fog = tile_fog;
            }
            // Strictly NEVER inspect terrain priority from unexplored tiles!
            if tile_fog == FogState::Unexplored {
                continue;
            }
            let vmat = map.visual_material.get(idx).copied().map_or(
                rw_types::TerrainVisualMaterial::Default,
                rw_types::TerrainVisualMaterial::from_u8,
            );
            let terrain_prio = minimap_terrain_priority(kind, vmat);
            // Weight terrain priority ahead of Explored vs Visible so a scouted ResourceNode
            // in explored fog isn't masked by an adjacent visible grass tile in the same block.
            let score = terrain_prio * 4 + fog_rank;
            if score > best_score {
                best_score = score;
                best_kind = kind;
                best_vmat = vmat;
            }
        }
    }

    if max_fog == FogState::Unexplored {
        Some((
            TerrainKind::IndustrialFloor,
            rw_types::TerrainVisualMaterial::Default,
            FogState::Unexplored,
        ))
    } else {
        Some((best_kind, best_vmat, max_fog))
    }
}

const fn minimap_terrain_priority(kind: TerrainKind, vmat: rw_types::TerrainVisualMaterial) -> u8 {
    if matches!(vmat, rw_types::TerrainVisualMaterial::CoastalSandTransition) {
        return 1;
    }
    match kind {
        TerrainKind::ResourceNode => 5,
        TerrainKind::Bridge => 4,
        TerrainKind::MegastructureCliff | TerrainKind::MoltenSlag => 3,
        TerrainKind::DeepWater | TerrainKind::ShallowWater | TerrainKind::AcidSwamp => 2,
        TerrainKind::IndustrialFloor | TerrainKind::AshSand => 1,
    }
}

/// Resolves the minimap dot color for a live unit or remembered fog-ghost structure (`CN-023`).
///
/// - `TeamId::NEUTRAL` always renders in neutral slate-gray (never hostile red).
/// - In Observer / Replay "All" view (`observer_reveal_all == true`) or when `ally_colors == false`,
///   each combatant team renders in its configured team color so multi-team FFA/replays stay distinct.
/// - When `ally_colors == true` for a team perspective, own units render cyan, allied teammates
///   render emerald, and enemies render red.
#[must_use]
pub fn minimap_unit_color(
    config: &rw_types::MatchConfig,
    ally_colors: bool,
    observer_reveal_all: bool,
    viewer: TeamId,
    local_player: rw_types::PlayerId,
    unit_team: TeamId,
    unit_owner: Option<rw_types::PlayerId>,
) -> Color32 {
    const NEUTRAL_COLOR: Color32 = Color32::from_rgb(0xB8, 0xC2, 0xCC);
    if unit_team == rw_sim::world::NEUTRAL_TEAM {
        return NEUTRAL_COLOR;
    }
    if !ally_colors || observer_reveal_all {
        return unit_owner.map_or_else(
            || team_color32_for_config(config, unit_team),
            |pid| crate::theme::owner_color32_for_config(config, pid, unit_team),
        );
    }
    if unit_team == viewer {
        if unit_owner == Some(local_player) {
            RW_ACCENT_CYAN
        } else {
            RW_ACCENT_EMERALD
        }
    } else {
        RW_ACCENT_RED
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MinimapRasterKey {
    map_hash: [u8; 32],
    width: u16,
    height: u16,
    biome: rw_types::BiomeKind,
    viewer: TeamId,
    viewer_player: Option<rw_types::PlayerId>,
    shroud_disabled: bool,
    suppress_sim_reveal: bool,
    fog_tick: u64,
    unit_count: usize,
}

#[derive(Clone)]
struct MinimapRasterCache {
    key: MinimapRasterKey,
    texture: egui::TextureHandle,
    rebuild_count: u64,
}

fn minimap_raster_cache_id() -> egui::Id {
    egui::Id::unique("rw_minimap_raster_cache")
}

/// Returns how many times the cached minimap terrain/fog texture has been rasterized in `ctx`
/// (diagnostic helper verifying `CN-027` caching avoids per-frame full-map CPU scans).
#[must_use]
pub fn minimap_raster_rebuild_count(ctx: &Context) -> u64 {
    ctx.data(|d| {
        d.get_temp::<MinimapRasterCache>(minimap_raster_cache_id())
            .map_or(0, |c| c.rebuild_count)
    })
}

fn build_minimap_color_image(
    world: &rw_sim::SimWorld,
    viewer: TeamId,
    isolated_player: Option<rw_types::PlayerId>,
    shroud_disabled: bool,
    suppress_sim_reveal: bool,
) -> egui::ColorImage {
    let map = world.map();
    let fog = world.fog();
    let tiles_w = usize::from(map.width.max(1));
    let tiles_h = usize::from(map.height.max(1));
    let step_x = (tiles_w / 48).max(1);
    let step_y = (tiles_h / 48).max(1);
    let cols = tiles_w.div_ceil(step_x).max(1);
    let rows = tiles_h.div_ceil(step_y).max(1);
    let terrain_revealed = fog.is_terrain_revealed();
    let suppressed_snap = (!shroud_disabled && suppress_sim_reveal && isolated_player.is_none())
        .then(|| fog.team_fog_snapshot(viewer))
        .flatten();

    let mut rgba = vec![0_u8; cols * rows * 4];
    for row in 0..rows {
        let ty = row * step_y;
        for col in 0..cols {
            let tx = col * step_x;
            let sample = if let Some(vp) = isolated_player {
                sample_minimap_block_with_fog_fn(map, tx, ty, step_x, step_y, |x, y| {
                    world.player_fog_tile_state(
                        vp,
                        TilePos::new(i32::try_from(x).unwrap_or(0), i32::try_from(y).unwrap_or(0)),
                    )
                })
            } else if let Some(tf) = suppressed_snap.as_ref() {
                sample_minimap_block_with_fog_snap(
                    map,
                    tf,
                    terrain_revealed,
                    tx,
                    ty,
                    step_x,
                    step_y,
                )
            } else {
                sample_minimap_block_visual(
                    map,
                    fog,
                    viewer,
                    shroud_disabled,
                    tx,
                    ty,
                    step_x,
                    step_y,
                )
            };
            let px = match sample {
                Some((kind, vmat, FogState::Explored)) => {
                    let c = terrain_visual_preview_rgba(map.biome, kind, vmat);
                    [c.r() / 2, c.g() / 2, c.b() / 2, 0xFF]
                }
                Some((kind, vmat, FogState::Visible)) => {
                    let c = terrain_visual_preview_rgba(map.biome, kind, vmat);
                    [c.r(), c.g(), c.b(), 0xFF]
                }
                _ => [0x04, 0x07, 0x0C, 0xFF],
            };
            let off = (row * cols + col) * 4;
            rgba[off..off + 4].copy_from_slice(&px);
        }
    }
    egui::ColorImage::from_rgba_unmultiplied([cols, rows], &rgba)
}

fn sample_minimap_block_with_fog_snap(
    map: &MapData,
    tf: &rw_sim::TeamFogSnapshot,
    terrain_revealed: bool,
    tx: usize,
    ty: usize,
    step_x: usize,
    step_y: usize,
) -> Option<(TerrainKind, rw_types::TerrainVisualMaterial, FogState)> {
    let tiles_w = usize::from(map.width);
    sample_minimap_block_with_fog_fn(map, tx, ty, step_x, step_y, |x, y| {
        let idx = y * tiles_w + x;
        let word = idx / 64;
        let mask = 1_u64 << (idx % 64);
        if tf.visible.get(word).copied().unwrap_or(0) & mask != 0 {
            FogState::Visible
        } else if terrain_revealed || tf.explored.get(word).copied().unwrap_or(0) & mask != 0 {
            FogState::Explored
        } else {
            FogState::Unexplored
        }
    })
}

/// Clean translucent obsidian-gunmetal frame with crisp 1px cyberpunk hairline border.
fn rw_hud_frame(border: Color32, margin: i8) -> Frame {
    Frame::new()
        .fill(Color32::from_rgba_unmultiplied(11, 16, 24, 224))
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(2))
        .inner_margin(Margin::same(margin))
}

/// Paints subtle 5px cyberpunk dystopia corner brackets onto an in-game HUD panel rect
/// (rendered on `Order::Middle` so foreground modals and their scrim always sit cleanly above!).
fn paint_cyber_corner_hints(ctx: &Context, rect: Rect, color: Color32) {
    let painter = ctx.layer_painter(egui::LayerId::new(
        Order::Middle,
        egui::Id::unique("rw_hud_cyber_brackets"),
    ));
    draw_corner_brackets(&painter, rect, color, 5.5, 1.35);
}

/// Horizontal padding inside [`rw_order_button`] on the left edge (clears the 2px neon accent bar).
const ORDER_BTN_PAD_LEFT: f32 = 7.0;
/// Horizontal padding inside [`rw_order_button`] on the right edge.
const ORDER_BTN_PAD_RIGHT: f32 = 5.5;
/// Minimum horizontal gap between the action label and right-aligned keybind badge in [`rw_order_button`].
const ORDER_BTN_TEXT_GAP: f32 = 4.0;
/// Maximum share of [`rw_order_button`] inner width reserved for a compacted/ellipsized keybind badge.
const ORDER_BTN_KEY_MAX_FRACTION: f32 = 0.40;

/// Measured, non-overlapping text layout produced by [`rw_order_button_with_layout`].
#[derive(Clone, Debug)]
pub struct OrderButtonTextLayout {
    /// Outer button bounding rect.
    pub button_rect: Rect,
    /// Rendered left-aligned action label (ellipsized cleanly if needed to clear the key badge).
    pub label_text: String,
    /// Bounding rect of the rendered label galley.
    pub label_rect: Rect,
    /// Rendered right-aligned keybind badge (abbreviated/ellipsized if needed, or empty if omitted).
    pub key_text: String,
    /// Bounding rect of the rendered keybind badge galley, if rendered.
    pub key_rect: Option<Rect>,
    /// True when the raw key hint was abbreviated or ellipsized to fit the badge budget.
    pub key_was_compacted: bool,
}

/// Abbreviates verbose modifier and key names for compact order-button keycap badges
/// (e.g. `"Ctrl+Shift+Backspace"` -> `"C+S+Bksp"`), while full chord text remains in tooltips.
#[must_use]
pub fn abbreviate_key_badge(clean_key: &str) -> String {
    clean_key
        .split('+')
        .map(|part| match part.trim() {
            "Ctrl" => "C",
            "Shift" => "S",
            "Alt" => "A",
            "Backspace" => "Bksp",
            "Delete" => "Del",
            "Escape" => "Esc",
            "Space" => "Spc",
            "Enter" | "Return" => "Ent",
            "PageUp" => "PgUp",
            "PageDown" => "PgDn",
            "Insert" => "Ins",
            "ArrowUp" => "Up",
            "ArrowDown" => "Dn",
            "ArrowLeft" => "Lt",
            "ArrowRight" => "Rt",
            other => other,
        })
        .collect::<Vec<_>>()
        .join("+")
}

/// Measures `text` without wrapping and ellipsizes with `'…'` if wider than `max_width`.
/// Returns an empty string + galley if `max_width` cannot even fit `'…'`.
fn fit_text_galley_to_width(
    painter: &egui::Painter,
    text: &str,
    font_id: &FontId,
    color: Color32,
    max_width: f32,
) -> (String, std::sync::Arc<egui::Galley>) {
    if text.is_empty() || max_width <= 0.0 {
        let empty = painter.layout_no_wrap(String::new(), font_id.clone(), color);
        return (String::new(), empty);
    }
    let full = painter.layout_no_wrap(text.to_owned(), font_id.clone(), color);
    if full.size().x <= max_width {
        return (text.to_owned(), full);
    }

    let char_indices: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    let mut lo = 0_usize;
    let mut hi = char_indices.len().saturating_sub(1);
    let mut best: Option<(String, std::sync::Arc<egui::Galley>)> = None;

    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let prefix = &text[..char_indices[mid]];
        let candidate = format!("{}…", prefix.trim_end());
        let galley = painter.layout_no_wrap(candidate.clone(), font_id.clone(), color);
        if galley.size().x <= max_width {
            best = Some((candidate, galley));
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }

    if let Some(found) = best {
        return found;
    }

    let ellipsis = String::from("…");
    let ellipsis_galley = painter.layout_no_wrap(ellipsis.clone(), font_id.clone(), color);
    if ellipsis_galley.size().x <= max_width {
        (ellipsis, ellipsis_galley)
    } else {
        let empty = painter.layout_no_wrap(String::new(), font_id.clone(), color);
        (String::new(), empty)
    }
}

/// Plain-English RTS order button with subtle cyberpunk left accent bar,
/// right-aligned hotkey hint, and guaranteed zero text overlap at every width/chord length.
///
/// Returns both the [`Response`] and measured [`OrderButtonTextLayout`] for layout inspection/tests.
#[allow(clippy::too_many_lines)]
pub fn rw_order_button_with_layout(
    ui: &mut Ui,
    label: &str,
    key_hint: &str,
    accent: Color32,
    active: bool,
    size: Vec2,
) -> (Response, OrderButtonTextLayout) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let p = ui.painter();

    let fill = if active {
        Color32::from_rgba_unmultiplied(
            accent.r() / 5 + 14,
            accent.g() / 5 + 22,
            accent.b() / 5 + 30,
            242,
        )
    } else if resp.hovered() {
        Color32::from_rgba_unmultiplied(24, 36, 52, 238)
    } else {
        Color32::from_rgba_unmultiplied(16, 23, 34, 228)
    };
    let border = if active || resp.hovered() {
        accent
    } else {
        Color32::from_rgba_unmultiplied(
            accent.r() / 3 + 26,
            accent.g() / 3 + 36,
            accent.b() / 3 + 48,
            195,
        )
    };
    p.rect_filled(rect, CornerRadius::same(2), fill);
    // Subtle 2px cyberpunk vertical accent bar on left edge
    p.rect_filled(
        Rect::from_min_size(
            Pos2::new(rect.min.x + 1.0, rect.min.y + 2.0),
            Vec2::new(2.0, (rect.height() - 4.0).max(2.0)),
        ),
        CornerRadius::ZERO,
        if active || resp.hovered() {
            accent
        } else {
            accent.gamma_multiply(0.65)
        },
    );
    p.rect_stroke(
        rect,
        CornerRadius::same(2),
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );

    let text_col = if active {
        accent
    } else {
        rgba8_to_color32(CYBERPUNK_HUD.text_primary)
    };
    let key_col = if active {
        accent.gamma_multiply(0.95)
    } else {
        rgba8_to_color32(CYBERPUNK_HUD.text_muted)
    };
    let label_font = FontId::proportional(11.0);
    let key_font = FontId::monospace(9.0);
    let inner_w = (rect.width() - ORDER_BTN_PAD_LEFT - ORDER_BTN_PAD_RIGHT).max(0.0);
    let clean_key = key_hint.trim_matches(|c| c == '[' || c == ']').trim();

    let (label_text, label_galley, key_text, key_galley, key_was_compacted) = if clean_key
        .is_empty()
    {
        let (lbl, gal) = fit_text_galley_to_width(p, label, &label_font, text_col, inner_w);
        (lbl, gal, String::new(), None, false)
    } else {
        let full_label = p.layout_no_wrap(label.to_owned(), label_font.clone(), text_col);
        let full_key = p.layout_no_wrap(clean_key.to_owned(), key_font.clone(), key_col);
        if full_label.size().x + ORDER_BTN_TEXT_GAP + full_key.size().x <= inner_w {
            (
                label.to_owned(),
                full_label,
                clean_key.to_owned(),
                Some(full_key),
                false,
            )
        } else {
            let key_budget = (inner_w * ORDER_BTN_KEY_MAX_FRACTION)
                .min((inner_w - ORDER_BTN_TEXT_GAP).max(0.0))
                .max(0.0);
            let (chosen_key, chosen_key_galley, compacted) = if full_key.size().x <= key_budget {
                (clean_key.to_owned(), Some(full_key), false)
            } else {
                let compact = abbreviate_key_badge(clean_key);
                let (fitted, gal) =
                    fit_text_galley_to_width(p, &compact, &key_font, key_col, key_budget);
                if fitted.is_empty() {
                    (String::new(), None, true)
                } else {
                    let was_compacted = fitted != clean_key;
                    (fitted, Some(gal), was_compacted)
                }
            };

            let label_budget = if let Some(kg) = &chosen_key_galley {
                (inner_w - kg.size().x - ORDER_BTN_TEXT_GAP).max(0.0)
            } else {
                inner_w
            };
            let (chosen_label, chosen_label_galley) = if full_label.size().x <= label_budget {
                (label.to_owned(), full_label)
            } else {
                fit_text_galley_to_width(p, label, &label_font, text_col, label_budget)
            };
            (
                chosen_label,
                chosen_label_galley,
                chosen_key,
                chosen_key_galley,
                compacted,
            )
        }
    };

    let label_pos = Pos2::new(
        rect.min.x + ORDER_BTN_PAD_LEFT,
        rect.center().y - label_galley.size().y * 0.5,
    );
    let label_rect = Rect::from_min_size(label_pos, label_galley.size());
    let key_rect = key_galley.as_ref().map(|kg| {
        let key_pos = Pos2::new(
            rect.max.x - ORDER_BTN_PAD_RIGHT - kg.size().x,
            rect.center().y - kg.size().y * 0.5,
        );
        Rect::from_min_size(key_pos, kg.size())
    });

    let label_right_limit = key_rect
        .map_or(rect.max.x - ORDER_BTN_PAD_RIGHT, |kr| {
            kr.min.x - ORDER_BTN_TEXT_GAP
        })
        .max(rect.min.x + ORDER_BTN_PAD_LEFT);
    let label_clip = Rect::from_min_max(
        Pos2::new(rect.min.x + ORDER_BTN_PAD_LEFT, rect.min.y),
        Pos2::new(label_right_limit, rect.max.y),
    )
    .intersect(p.clip_rect());
    if !label_text.is_empty() && label_clip.is_positive() {
        p.with_clip_rect(label_clip)
            .galley(label_rect.min, label_galley, text_col);
    }

    if let (Some(kr), Some(kg)) = (key_rect, key_galley) {
        let key_clip = Rect::from_min_max(
            Pos2::new(kr.min.x.max(rect.min.x + ORDER_BTN_PAD_LEFT), rect.min.y),
            Pos2::new(rect.max.x - ORDER_BTN_PAD_RIGHT, rect.max.y),
        )
        .intersect(p.clip_rect());
        if key_clip.is_positive() {
            p.with_clip_rect(key_clip).galley(kr.min, kg, key_col);
        }
    }

    let layout = OrderButtonTextLayout {
        button_rect: rect,
        label_text,
        label_rect,
        key_text,
        key_rect,
        key_was_compacted,
    };
    (resp, layout)
}

/// Plain-English RTS order button with subtle cyberpunk left accent bar and right-aligned hotkey hint.
fn rw_order_button(
    ui: &mut Ui,
    label: &str,
    key_hint: &str,
    accent: Color32,
    active: bool,
    size: Vec2,
) -> Response {
    rw_order_button_with_layout(ui, label, key_hint, accent, active, size).0
}

/// Subtle border color for low-noise HUD panels.
fn rw_subtle_border() -> Color32 {
    Color32::from_rgba_unmultiplied(46, 76, 98, 220)
}

/// Formats integer credits with classic comma thousands separators (e.g. `4000` -> `$4,000`).
fn format_credits(amount: i32) -> String {
    let neg = amount < 0;
    let digits = amount.unsigned_abs().to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3 + 2);
    if neg {
        out.push('-');
    }
    out.push('$');
    let len = digits.len();
    for (idx, ch) in digits.chars().enumerate() {
        if idx > 0 && (len - idx).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Formats integer credits compactly when large (`>= $100k` -> `$125.4k`, `>= $1M` -> `$1.25M`)
/// so Top-Right credits NEVER collide with `||` / `1x` / `Menu` inside `264px`.
fn format_credits_compact(amount: i32) -> String {
    let abs = amount.unsigned_abs();
    let sign = if amount < 0 { "-" } else { "" };
    if abs >= 1_000_000 {
        let m = f64::from(abs) / 1_000_000.0;
        format!("{sign}${m:.2}M")
    } else if abs >= 100_000 {
        let k = f64::from(abs) / 1_000.0;
        format!("{sign}${k:.1}k")
    } else {
        format_credits(amount)
    }
}

/// Compact cyberpunk-accented micro button styled for the clean HUD.
fn rw_micro_button(
    ui: &mut Ui,
    label: &str,
    accent: Color32,
    active: bool,
    min_size: Vec2,
) -> Response {
    let fill = if active {
        Color32::from_rgba_unmultiplied(
            accent.r() / 5 + 14,
            accent.g() / 5 + 20,
            accent.b() / 5 + 28,
            236,
        )
    } else {
        Color32::from_rgba_unmultiplied(18, 25, 36, 224)
    };
    let border = if active {
        accent
    } else {
        Color32::from_rgba_unmultiplied(
            accent.r() / 2 + 22,
            accent.g() / 2 + 28,
            accent.b() / 2 + 36,
            200,
        )
    };
    let text_col = if active {
        accent
    } else {
        rgba8_to_color32(CYBERPUNK_HUD.text_primary)
    };
    let prev_pad = ui.spacing().button_padding;
    ui.spacing_mut().button_padding = Vec2::new(3.0, 2.0);
    let btn = egui::Button::new(
        RichText::new(label)
            .monospace()
            .strong()
            .size(10.5)
            .color(text_col),
    )
    .fill(fill)
    .stroke(Stroke::new(1.0, border))
    .corner_radius(CornerRadius::same(2))
    .truncate()
    .min_size(min_size);
    let resp = if min_size.x > 0.0 && min_size.y > 0.0 {
        ui.add_sized(min_size, btn)
    } else {
        ui.add(btn)
    };
    ui.spacing_mut().button_padding = prev_pad;
    resp
}

/// Crisp slim progress bar for HP, shields, upgrades, and production progress.
fn rw_slim_bar(ui: &mut Ui, frac: f32, fill_color: Color32, height: f32, label: &str) {
    let desired = Vec2::new(ui.available_width().max(54.0), height.max(9.0));
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let p = ui.painter();
    p.rect_filled(
        rect,
        CornerRadius::same(1),
        Color32::from_rgba_unmultiplied(8, 12, 18, 235),
    );
    let clamped = frac.clamp(0.0, 1.0);
    if clamped > 0.0 {
        let fill_rect =
            Rect::from_min_size(rect.min, Vec2::new(rect.width() * clamped, rect.height()));
        p.rect_filled(
            fill_rect,
            CornerRadius::same(1),
            fill_color.gamma_multiply(0.9),
        );
    }
    p.rect_stroke(
        rect,
        CornerRadius::same(1),
        Stroke::new(1.0, fill_color.gamma_multiply(0.55)),
        StrokeKind::Inside,
    );
    if !label.is_empty() {
        draw_outlined_text(
            p,
            rect.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::monospace(9.5),
            Color32::from_rgb(0xF4, 0xFB, 0xFF),
        );
    }
}

/// Computes the true-aspect-ratio minimap pixel dimensions fitted cleanly inside `MINIMAP_SIZE`
/// so rectangular maps NEVER distort into stretched squares (`#250 #6`).
#[must_use]
pub fn compute_minimap_size(map_width: u16, map_height: u16) -> Vec2 {
    let mw = f32::from(map_width.max(1));
    let mh = f32::from(map_height.max(1));
    let aspect = mw / mh;
    let min_side = 72.0_f32;
    if aspect >= 1.0 {
        let w = MINIMAP_SIZE;
        let h = (MINIMAP_SIZE / aspect).clamp(min_side, MINIMAP_SIZE);
        Vec2::new(w, h)
    } else {
        let h = MINIMAP_SIZE;
        let w = (MINIMAP_SIZE * aspect).clamp(min_side, MINIMAP_SIZE);
        Vec2::new(w, h)
    }
}

/// Computes the centered true-aspect content rectangle inside `outer_rect` so extreme aspect
/// ratio maps (e.g. `4:1`) never stretch vertically or horizontally (`UI-030`).
#[must_use]
pub fn compute_minimap_content_rect(outer_rect: Rect, map_width: u16, map_height: u16) -> Rect {
    let mw = f32::from(map_width.max(1));
    let mh = f32::from(map_height.max(1));
    let scale = (outer_rect.width() / mw).min(outer_rect.height() / mh);
    let content_size = Vec2::new((mw * scale).max(4.0), (mh * scale).max(4.0));
    Rect::from_center_size(outer_rect.center(), content_size)
}

/// Top-Left true-aspect minimap (natural terrain, fog, 10-team blips,
/// camera box, synced pings, LMB pan, RMB Move / active modal command, Alt+LMB ping).
#[allow(clippy::too_many_lines)]
fn draw_top_left_minimap(
    ctx: &Context,
    runner: &mut MatchRunner,
    path_bridge: &mut SmartPathBridge,
    audio: &mut SynthAudioEngine,
    viewport: [f32; 2],
    disabled: bool,
) -> Rect {
    let accent_cyan = rgba8_to_color32(CYBERPUNK_HUD.accent_cyan);
    let accent_amber = rgba8_to_color32(CYBERPUNK_HUD.accent_amber);
    let minimap_dims = compute_minimap_size(runner.world.map().width, runner.world.map().height);

    let area_resp = egui::Area::new(egui::Id::unique("rw_hud_minimap"))
        .order(Order::Middle)
        .interactable(!disabled)
        .fixed_pos(Pos2::new(HUD_MARGIN, HUD_MARGIN))
        .show(ctx, |ui| {
            rw_hud_frame(accent_cyan.gamma_multiply(0.75), 3).show(ui, |ui| {
                let (outer_rect, resp) =
                    ui.allocate_exact_size(minimap_dims, Sense::click_and_drag());
                let outer_painter = ui.painter();

                outer_painter.rect_filled(
                    outer_rect,
                    CornerRadius::same(1),
                    Color32::from_rgb(0x0B, 0x10, 0x18),
                );

                let map = runner.world.map();
                // True-aspect centered content rect inside `outer_rect` (`UI-030`)
                let rect = compute_minimap_content_rect(outer_rect, map.width, map.height);
                let painter = outer_painter.with_clip_rect(rect);
                let viewer = runner.active_viewer_team();
                let shroud_disabled = runner.effective_reveal_all_fog();
                let suppress_sim_reveal = runner.suppress_sim_reveal_all();
                let observer_reveal_all = runner.is_observer_reveal_all();
                let isolated_player = (!shroud_disabled && !runner.world.shares_fog_with_allies())
                    .then(|| runner.active_viewer_player())
                    .flatten();

                // Cached terrain + fog minimap texture (`CN-027`): rasterized once per map load
                // when shroud is disabled, or only when the simulation tick / viewer / fog toggle
                // changes under active FoW, and painted as 1 textured quad instead of up to 2,304
                // per-frame `rect_filled` quads and 36,100 tile lookups.
                let cache_key = MinimapRasterKey {
                    map_hash: runner.map_hash,
                    width: map.width,
                    height: map.height,
                    biome: map.biome,
                    viewer,
                    viewer_player: isolated_player,
                    shroud_disabled,
                    suppress_sim_reveal,
                    fog_tick: if shroud_disabled {
                        0
                    } else {
                        runner.world.tick().0
                    },
                    unit_count: if shroud_disabled {
                        0
                    } else {
                        runner.world.units().len()
                    },
                };
                let cache_id = minimap_raster_cache_id();
                let existing = ctx.data(|d| d.get_temp::<MinimapRasterCache>(cache_id));
                let tex_id = match existing {
                    Some(cached) if cached.key == cache_key => cached.texture.id(),
                    Some(mut cached) => {
                        let image = build_minimap_color_image(
                            &runner.world,
                            viewer,
                            isolated_player,
                            shroud_disabled,
                            suppress_sim_reveal,
                        );
                        cached.texture.set(image, egui::TextureOptions::NEAREST);
                        cached.key = cache_key;
                        cached.rebuild_count = cached.rebuild_count.saturating_add(1);
                        let id = cached.texture.id();
                        ctx.data_mut(|d| d.insert_temp(cache_id, cached));
                        id
                    }
                    None => {
                        let image = build_minimap_color_image(
                            &runner.world,
                            viewer,
                            isolated_player,
                            shroud_disabled,
                            suppress_sim_reveal,
                        );
                        let texture = ctx.load_texture(
                            "rw_minimap_raster",
                            image,
                            egui::TextureOptions::NEAREST,
                        );
                        let id = texture.id();
                        ctx.data_mut(|d| {
                            d.insert_temp(
                                cache_id,
                                MinimapRasterCache {
                                    key: cache_key,
                                    texture,
                                    rebuild_count: 1,
                                },
                            );
                        });
                        id
                    }
                };
                painter.image(
                    tex_id,
                    rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );

                // Live units + last-seen enemy structure ghosts ("Fog Memory") respecting Fog of War
                let world_w = map.world_width().to_f32().max(1.0);
                let world_h = map.world_height().to_f32().max(1.0);
                if !shroud_disabled {
                    let terrain_revealed = runner.world.fog().is_terrain_revealed();
                    let fog_snap = if suppress_sim_reveal && isolated_player.is_none() {
                        runner.world.fog().team_fog_snapshot(viewer)
                    } else {
                        None
                    };
                    let map_w_tiles = usize::from(map.width);
                    for r in runner.world.fog().remembered_structures(viewer) {
                        let st = if let Some(vp) = isolated_player {
                            runner.world.player_fog_tile_state(vp, r.tile)
                        } else if let Some(snap) = fog_snap.as_ref() {
                            let (Ok(tx), Ok(ty)) =
                                (usize::try_from(r.tile.x), usize::try_from(r.tile.y))
                            else {
                                continue;
                            };
                            let idx = ty * map_w_tiles + tx;
                            let word = idx / 64;
                            let mask = 1_u64 << (idx % 64);
                            if snap.visible.get(word).copied().unwrap_or(0) & mask != 0 {
                                FogState::Visible
                            } else if terrain_revealed
                                || snap.explored.get(word).copied().unwrap_or(0) & mask != 0
                            {
                                FogState::Explored
                            } else {
                                FogState::Unexplored
                            }
                        } else {
                            runner.world.fog().tile_state(viewer, r.tile)
                        };
                        if st != FogState::Explored {
                            continue;
                        }
                        let ux = (r.world_pos.x.to_f32() / world_w).clamp(0.0, 1.0);
                        let uy = (r.world_pos.y.to_f32() / world_h).clamp(0.0, 1.0);
                        let p = Pos2::new(
                            rect.min.x + ux * rect.width(),
                            rect.min.y + uy * rect.height(),
                        );
                        let col = minimap_unit_color(
                            runner.world.config(),
                            runner.input.minimap_ally_colors,
                            observer_reveal_all,
                            viewer,
                            runner.input.local_player,
                            r.team,
                            None,
                        )
                        .gamma_multiply(0.55);
                        let srect = Rect::from_center_size(p, Vec2::splat(3.6));
                        painter.rect_filled(
                            srect.expand(0.5),
                            CornerRadius::ZERO,
                            Color32::from_rgba_unmultiplied(6, 10, 16, 175),
                        );
                        painter.rect_filled(srect, CornerRadius::ZERO, col);
                    }
                }
                for u in runner.world.units().dense_slice() {
                    if u.is_embarked() {
                        continue;
                    }
                    let vis = runner.effective_unit_visibility(u.id);
                    if vis == UnitVisibility::Hidden {
                        continue;
                    }
                    let ux = (u.pos.x.to_f32() / world_w).clamp(0.0, 1.0);
                    let uy = (u.pos.y.to_f32() / world_h).clamp(0.0, 1.0);
                    let p = Pos2::new(
                        rect.min.x + ux * rect.width(),
                        rect.min.y + uy * rect.height(),
                    );
                    if vis == UnitVisibility::RadarBlip {
                        painter.circle_stroke(p, 2.6, Stroke::new(1.1, accent_amber));
                    } else {
                        let col = minimap_unit_color(
                            runner.world.config(),
                            runner.input.minimap_ally_colors,
                            observer_reveal_all,
                            viewer,
                            runner.input.local_player,
                            u.team,
                            Some(u.owner),
                        );
                        if u.is_structure {
                            let srect = Rect::from_center_size(p, Vec2::splat(4.0));
                            painter.rect_filled(
                                srect.expand(0.6),
                                CornerRadius::ZERO,
                                Color32::from_rgba_unmultiplied(6, 10, 16, 210),
                            );
                            painter.rect_filled(srect, CornerRadius::ZERO, col);
                        } else {
                            painter.circle_filled(
                                p,
                                2.4,
                                Color32::from_rgba_unmultiplied(6, 10, 16, 200),
                            );
                            painter.circle_filled(p, 1.8, col);
                        }
                    }
                }

                // Airborne strategic Nuke & Anti-Nuke dots rendered globally ignoring fog
                // (minimap ping/warning visibility).
                let pulse_phase = (runner.time_secs * 2.8).fract();
                for dot in runner.airborne_strategic_minimap_dots() {
                    let dx = (dot.pos[0] / world_w).clamp(0.0, 1.0);
                    let dy = (dot.pos[1] / world_h).clamp(0.0, 1.0);
                    let dp = Pos2::new(
                        rect.min.x + dx * rect.width(),
                        rect.min.y + dy * rect.height(),
                    );
                    match dot.kind {
                        ProjectileKind::Nuke => {
                            let nuke_col = Color32::from_rgb(0xFF, 0x4E, 0x2A);
                            let pulse_r = 4.0 + pulse_phase * 5.0;
                            painter.circle_stroke(
                                dp,
                                pulse_r,
                                Stroke::new(1.4, nuke_col.gamma_multiply(1.0 - pulse_phase * 0.5)),
                            );
                            painter.circle_filled(
                                dp,
                                4.6,
                                Color32::from_rgba_unmultiplied(6, 10, 16, 220),
                            );
                            painter.circle_filled(dp, 4.0, nuke_col);
                        }
                        ProjectileKind::AntiNuke => {
                            painter.circle_filled(
                                dp,
                                2.8,
                                Color32::from_rgba_unmultiplied(6, 10, 16, 210),
                            );
                            painter.circle_filled(dp, 2.0, accent_cyan);
                        }
                        _ => {}
                    }
                }

                // Active rich tactical pings & all 4 minimap alert ring styles
                // (`Base`, `Unit`, `Nuke`, `Message`); honors `show_map_pings_on_minimap` for
                // player tactical pings while preserving critical combat/nuke warning alerts!
                for ping in &runner.tactical_pings {
                    if !observer_reveal_all
                        && ping.team != viewer
                        && ping.alert_style != MinimapAlertStyle::Nuke
                    {
                        continue;
                    }
                    if !runner.input.show_map_pings_on_minimap
                        && ping.alert_style == MinimapAlertStyle::Message
                    {
                        continue;
                    }
                    let px = (ping.world_pos[0] / world_w).clamp(0.0, 1.0);
                    let py = (ping.world_pos[1] / world_h).clamp(0.0, 1.0);
                    let center = Pos2::new(
                        rect.min.x + px * rect.width(),
                        rect.min.y + py * rect.height(),
                    );
                    let col = rgba8_to_color32(ping.alert_style.accent_color());
                    match ping.alert_style {
                        MinimapAlertStyle::Base => {
                            let r1 = 4.0 + pulse_phase * 8.5;
                            let r2 = 2.0 + ((pulse_phase + 0.5).fract()) * 6.5;
                            painter.circle_stroke(center, r1, Stroke::new(1.8, col));
                            painter.circle_stroke(center, r2, Stroke::new(1.2, col));
                        }
                        MinimapAlertStyle::Unit => {
                            let r = 3.5 + pulse_phase * 6.5;
                            painter.circle_stroke(center, r, Stroke::new(1.4, col));
                            for (dx, dy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
                                painter.line_segment(
                                    [
                                        Pos2::new(
                                            center.x + dx * (r - 1.5),
                                            center.y + dy * (r - 1.5),
                                        ),
                                        Pos2::new(
                                            center.x + dx * (r + 2.0),
                                            center.y + dy * (r + 2.0),
                                        ),
                                    ],
                                    Stroke::new(1.1, col),
                                );
                            }
                        }
                        MinimapAlertStyle::Nuke => {
                            let r1 = 5.0 + pulse_phase * 11.0;
                            let r2 = 2.5 + ((pulse_phase + 0.45).fract()) * 8.0;
                            painter.circle_stroke(center, r1, Stroke::new(2.0, col));
                            painter.circle_stroke(center, r2, Stroke::new(1.4, accent_amber));
                            let d = 3.0;
                            painter.line_segment(
                                [
                                    Pos2::new(center.x - d, center.y - d),
                                    Pos2::new(center.x + d, center.y + d),
                                ],
                                Stroke::new(1.4, col),
                            );
                            painter.line_segment(
                                [
                                    Pos2::new(center.x + d, center.y - d),
                                    Pos2::new(center.x - d, center.y + d),
                                ],
                                Stroke::new(1.4, col),
                            );
                        }
                        MinimapAlertStyle::Message => {
                            let r = 3.5 + pulse_phase * 7.0;
                            painter.circle_stroke(center, r, Stroke::new(1.5, col));
                            painter.circle_filled(center, 1.8, col);
                        }
                    }
                }
                // Legacy fallback rings if any caller pushed directly to `runner.input.pings`
                if runner.input.show_map_pings_on_minimap && runner.tactical_pings.is_empty() {
                    for ping in &runner.input.pings {
                        if !observer_reveal_all && ping.team != viewer {
                            continue;
                        }
                        let px = (ping.world_pos[0] / world_w).clamp(0.0, 1.0);
                        let py = (ping.world_pos[1] / world_h).clamp(0.0, 1.0);
                        let center = Pos2::new(
                            rect.min.x + px * rect.width(),
                            rect.min.y + py * rect.height(),
                        );
                        let radius = 3.5 + (pulse_phase * 7.0);
                        painter.circle_stroke(center, radius, Stroke::new(1.4, accent_amber));
                    }
                }

                // Crisp camera viewport indicator rectangle
                let bounds = runner.input.camera.visible_world_bounds(viewport);
                let min_p = Pos2::new(
                    rect.min.x + (bounds[0] / world_w).clamp(0.0, 1.0) * rect.width(),
                    rect.min.y + (bounds[1] / world_h).clamp(0.0, 1.0) * rect.height(),
                );
                let max_p = Pos2::new(
                    rect.min.x + (bounds[2] / world_w).clamp(0.0, 1.0) * rect.width(),
                    rect.min.y + (bounds[3] / world_h).clamp(0.0, 1.0) * rect.height(),
                );
                painter.rect_stroke(
                    Rect::from_min_max(min_p, max_p),
                    CornerRadius::ZERO,
                    Stroke::new(1.25, Color32::from_rgb(0xE8, 0xFA, 0xFF)),
                    StrokeKind::Inside,
                );

                // Full Minimap Interaction (`#250 #6`):
                // Honors `MouseOrdersMode::LeftActionRightSelect` (swapping camera-jump vs order click!)
                // and `MousePlacementMode::LeftCancelRightApply` for modal targeting / pings.
                let (alt_held, shift_held, now_secs) =
                    ui.input(|i| (i.modifiers.alt, i.modifiers.shift, i.time));
                let is_replay = runner.mode == GameModeKind::Replay;
                let is_observer = runner.is_local_observer();
                let is_read_only = runner.is_local_read_only();
                let swap_orders =
                    runner.input.mouse_orders == MouseOrdersMode::LeftActionRightSelect;
                let swap_place =
                    runner.input.mouse_placement == MousePlacementMode::LeftCancelRightApply;
                let (cam_btn, ord_btn) = if swap_orders {
                    (egui::PointerButton::Secondary, egui::PointerButton::Primary)
                } else {
                    (egui::PointerButton::Primary, egui::PointerButton::Secondary)
                };
                let cam_clicked = if swap_orders {
                    resp.secondary_clicked()
                } else {
                    resp.clicked()
                };
                let cam_dragged = resp.dragged_by(cam_btn);
                let cam_drag_started = resp.drag_started_by(cam_btn);
                let ord_clicked = if swap_orders {
                    resp.clicked()
                } else {
                    resp.secondary_clicked()
                };
                let ord_drag_stopped = resp.drag_stopped_by(ord_btn);

                // Dispatch ALL active modal modes on the minimap using explicit `modal_apply` /
                // `modal_cancel` derived from `swap_place` (`MousePlacementMode::LeftCancelRightApply`),
                // matching the main battlefield cleanly regardless of `MouseOrdersMode`!
                let modal_apply = if swap_place {
                    resp.secondary_clicked()
                } else {
                    resp.clicked()
                };
                let modal_cancel = if swap_place {
                    resp.clicked()
                } else {
                    resp.secondary_clicked()
                };
                let mut handled_modal = false;
                if !disabled && runner.input.mode != CommandMode::Normal {
                    match runner.input.mode {
                        CommandMode::Normal => {}
                        CommandMode::TeamPing => {
                            if !is_observer {
                                if modal_apply
                                    && let Some(pointer) = resp.interact_pointer_pos()
                                    && rect.contains(pointer)
                                {
                                    let u =
                                        ((pointer.x - rect.min.x) / rect.width()).clamp(0.0, 1.0);
                                    let v =
                                        ((pointer.y - rect.min.y) / rect.height()).clamp(0.0, 1.0);
                                    let target_world = [u * world_w, v * world_h];
                                    let kind = runner.selected_ping_kind;
                                    if is_replay {
                                        runner.push_minimap_alert(
                                            target_world,
                                            viewer,
                                            kind.alert_style(),
                                            kind.label(),
                                        );
                                        audio.trigger(SfxCue::TeamPing);
                                    } else {
                                        let res = runner.emit_tactical_ping(target_world, kind);
                                        if res
                                            == crate::match_runner::PingDispatchResult::Dispatched
                                        {
                                            audio.trigger(SfxCue::TeamPing);
                                        } else {
                                            audio.trigger(SfxCue::ErrorAlert);
                                        }
                                    }
                                    runner.input.mode = CommandMode::Normal;
                                    runner.input.show_ping_palette = false;
                                    handled_modal = true;
                                } else if modal_cancel {
                                    runner.input.mode = CommandMode::Normal;
                                    runner.input.show_ping_palette = false;
                                    audio.trigger(SfxCue::UiClick);
                                    handled_modal = true;
                                }
                            } else if modal_apply || modal_cancel {
                                runner.input.mode = CommandMode::Normal;
                                runner.input.show_ping_palette = false;
                                handled_modal = true;
                            }
                        }
                        CommandMode::SandboxPlaceUnit(utype) => {
                            if modal_cancel {
                                runner.input.mode = CommandMode::Normal;
                                audio.trigger(SfxCue::UiClick);
                                handled_modal = true;
                            } else if modal_apply
                                && let Some(pointer) = resp.interact_pointer_pos()
                                && rect.contains(pointer)
                            {
                                if is_read_only || runner.mode != GameModeKind::Sandbox {
                                    runner.input.mode = CommandMode::Normal;
                                } else {
                                    let u =
                                        ((pointer.x - rect.min.x) / rect.width()).clamp(0.0, 1.0);
                                    let v =
                                        ((pointer.y - rect.min.y) / rect.height()).clamp(0.0, 1.0);
                                    let target_world = [u * world_w, v * world_h];
                                    runner.enqueue_command(SimCommand::SandboxSpawnUnit {
                                        team: runner.sandbox.active_team,
                                        owner: Some(runner.input.local_player),
                                        unit_type: utype,
                                        pos: vec2_from_f32(target_world),
                                        count: runner.sandbox.spawn_count,
                                    });
                                    audio.trigger(SfxCue::BuildConfirm);
                                }
                                handled_modal = true;
                            }
                        }
                        CommandMode::SandboxTool(tool) => {
                            if modal_cancel {
                                runner.input.mode = CommandMode::Normal;
                                audio.trigger(SfxCue::UiClick);
                                handled_modal = true;
                            } else if modal_apply
                                && let Some(pointer) = resp.interact_pointer_pos()
                                && rect.contains(pointer)
                            {
                                if is_read_only || runner.mode != GameModeKind::Sandbox {
                                    runner.input.mode = CommandMode::Normal;
                                } else {
                                    let u =
                                        ((pointer.x - rect.min.x) / rect.width()).clamp(0.0, 1.0);
                                    let v =
                                        ((pointer.y - rect.min.y) / rect.height()).clamp(0.0, 1.0);
                                    let target_world = [u * world_w, v * world_h];
                                    match tool {
                                        SandboxCursorTool::Clone50 => {
                                            runner.enqueue_command(SimCommand::SandboxBrush {
                                                pos: vec2_from_f32(target_world),
                                                tool: rw_types::SandboxBrush::Clone,
                                            });
                                        }
                                        SandboxCursorTool::Delete => {
                                            runner.enqueue_command(SimCommand::SandboxBrush {
                                                pos: vec2_from_f32(target_world),
                                                tool: rw_types::SandboxBrush::Delete,
                                            });
                                        }
                                        SandboxCursorTool::Kill => {
                                            runner.enqueue_command(SimCommand::SandboxBrush {
                                                pos: vec2_from_f32(target_world),
                                                tool: rw_types::SandboxBrush::Kill,
                                            });
                                        }
                                        SandboxCursorTool::FinishQueue => {
                                            runner.enqueue_command(SimCommand::SandboxBrush {
                                                pos: vec2_from_f32(target_world),
                                                tool: rw_types::SandboxBrush::FinishQueue,
                                            });
                                        }
                                        SandboxCursorTool::DropNuke => {
                                            runner.sandbox_drop_nuke(
                                                target_world,
                                                runner.sandbox.active_team,
                                            );
                                        }
                                        SandboxCursorTool::ChangeTeam => {
                                            runner.sandbox_set_unit_team_at(
                                                target_world,
                                                3.0,
                                                runner.sandbox.active_team,
                                            );
                                        }
                                    }
                                    audio.trigger(SfxCue::BuildConfirm);
                                }
                                handled_modal = true;
                            }
                        }
                        CommandMode::NukeTarget => {
                            // Minimap clicks never submit point-action nuke launches;
                            // right-click/cancel still exits targeting cleanly.
                            if modal_cancel {
                                runner.input.mode = CommandMode::Normal;
                                audio.trigger(SfxCue::UiClick);
                                handled_modal = true;
                            } else if modal_apply {
                                handled_modal = true;
                            }
                        }
                        CommandMode::BuildPlacement(_) => {
                            // Minimap left-click/drag pans the camera while keeping BuildPlacement
                            // armed so the player can navigate to a distant base cleanly; right-click
                            // cancels placement (`CN-028`).
                            if modal_cancel {
                                runner.input.mode = CommandMode::Normal;
                                runner.input.build_ghost = None;
                                audio.trigger(SfxCue::UiClick);
                                handled_modal = true;
                            }
                        }
                        CommandMode::AttackMove
                        | CommandMode::Patrol
                        | CommandMode::Guard
                        | CommandMode::Repair
                        | CommandMode::Reclaim
                        | CommandMode::LoadTransport
                        | CommandMode::UnloadTransport
                        | CommandMode::SetRally
                        | CommandMode::AbilityTarget(_) => {
                            if modal_apply
                                && let Some(pointer) = resp.interact_pointer_pos()
                                && rect.contains(pointer)
                            {
                                if is_read_only {
                                    runner.input.mode = CommandMode::Normal;
                                    runner.input.build_ghost = None;
                                } else {
                                    let u =
                                        ((pointer.x - rect.min.x) / rect.width()).clamp(0.0, 1.0);
                                    let v =
                                        ((pointer.y - rect.min.y) / rect.height()).clamp(0.0, 1.0);
                                    let target_world = [u * world_w, v * world_h];
                                    let cmds = runner.input.confirm_modal_command_with_rules(
                                        &runner.world,
                                        target_world,
                                        shift_held,
                                        runner.nukes_enabled,
                                        audio,
                                    );
                                    runner.enqueue_commands(cmds);
                                }
                                handled_modal = true;
                            } else if modal_cancel {
                                runner.input.mode = CommandMode::Normal;
                                runner.input.build_ghost = None;
                                audio.trigger(SfxCue::UiClick);
                                handled_modal = true;
                            }
                        }
                    }
                }

                if !handled_modal
                    && !disabled
                    && (cam_clicked || cam_dragged)
                    && let Some(pointer) = resp.interact_pointer_pos()
                    && rect.contains(pointer)
                {
                    let u = ((pointer.x - rect.min.x) / rect.width()).clamp(0.0, 1.0);
                    let v = ((pointer.y - rect.min.y) / rect.height()).clamp(0.0, 1.0);
                    let target_world = [u * world_w, v * world_h];
                    if alt_held && !is_observer && runner.input.mode == CommandMode::Normal {
                        if cam_clicked || cam_drag_started {
                            let kind = runner.selected_ping_kind;
                            if is_replay {
                                runner.push_minimap_alert(
                                    target_world,
                                    viewer,
                                    kind.alert_style(),
                                    kind.label(),
                                );
                                audio.trigger(SfxCue::TeamPing);
                            } else {
                                let res = runner.emit_tactical_ping(target_world, kind);
                                if res == crate::match_runner::PingDispatchResult::Dispatched {
                                    audio.trigger(SfxCue::TeamPing);
                                } else {
                                    audio.trigger(SfxCue::ErrorAlert);
                                }
                            }
                            runner.input.mode = CommandMode::Normal;
                            runner.input.show_ping_palette = false;
                        }
                    } else {
                        runner.input.jump_camera_to(target_world, world_w, world_h);
                    }
                }
                if !handled_modal
                    && !disabled
                    && runner.input.mode == CommandMode::Normal
                    && (ord_clicked || ord_drag_stopped)
                    && !is_read_only
                    && let Some(pointer) = resp.interact_pointer_pos()
                    && rect.contains(pointer)
                {
                    let u = ((pointer.x - rect.min.x) / rect.width()).clamp(0.0, 1.0);
                    let v = ((pointer.y - rect.min.y) / rect.height()).clamp(0.0, 1.0);
                    let target_world = [u * world_w, v * world_h];
                    let screen = egui_point_to_battlefield_logical(
                        [pointer.x, pointer.y],
                        runner.ui_scale_factor(),
                    );
                    let report = runner.input.right_click_order_at(
                        &mut runner.world,
                        path_bridge,
                        target_world,
                        screen,
                        shift_held,
                        alt_held,
                        now_secs,
                        audio,
                    );
                    runner.enqueue_commands(report.commands);
                }
            });
        });

    paint_cyber_corner_hints(ctx, area_resp.response.rect, accent_cyan);
    area_resp.response.rect
}

/// Compact Ping & Strategic Zoom buttons tucked right beside the top-left minimap.
fn draw_top_left_micro_controls(
    ctx: &Context,
    runner: &mut MatchRunner,
    audio: &mut SynthAudioEngine,
    pos: Pos2,
    disabled: bool,
) -> Rect {
    let accent_cyan = rgba8_to_color32(CYBERPUNK_HUD.accent_cyan);
    let accent_amber = rgba8_to_color32(CYBERPUNK_HUD.accent_amber);

    let area_resp = egui::Area::new(egui::Id::unique("rw_hud_micro_controls"))
        .order(Order::Middle)
        .interactable(!disabled)
        .fixed_pos(pos)
        .show(ctx, |ui| {
            if disabled {
                ui.disable();
            }
            rw_hud_frame(rw_subtle_border(), 3).show(ui, |ui| {
                ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
                ui.horizontal(|ui| {
                    let is_observer = runner.is_local_observer();
                    let ping_active = !is_observer
                        && (runner.input.mode == CommandMode::TeamPing
                            || runner.input.show_ping_palette);
                    let ping_btn_lbl = if runner.selected_ping_kind == TacticalPingKind::Normal {
                        "Ping"
                    } else {
                        runner.selected_ping_kind.label()
                    };
                    #[allow(clippy::cast_precision_loss)]
                    let ping_btn_w = 42.0_f32.max((ping_btn_lbl.len() as f32 * 6.8 + 10.0).ceil());
                    let ping_clicked = ui
                        .add_enabled_ui(!is_observer, |ui| {
                            rw_micro_button(
                                ui,
                                ping_btn_lbl,
                                rgba8_to_color32(runner.selected_ping_kind.accent_color()),
                                ping_active,
                                Vec2::new(ping_btn_w, 20.0),
                            )
                            .on_hover_text(if is_observer {
                                String::from("Observers cannot send tactical map pings")
                            } else {
                                format!(
                                    "{}\nClick to choose from 11 tactical pings | Also Alt + Click on Minimap",
                                    runner.input.keybinds.tooltip_for(KeyAction::MapPing)
                                )
                            })
                            .clicked()
                        })
                        .inner;
                    if ping_clicked && !is_observer {
                        let next_open = !runner.input.show_ping_palette;
                        runner.input.show_ping_palette = next_open;
                        runner.input.mode = if next_open {
                            CommandMode::TeamPing
                        } else {
                            CommandMode::Normal
                        };
                        audio.trigger(SfxCue::UiClick);
                    }
                    if rw_micro_button(ui, "+", accent_cyan, false, Vec2::new(20.0, 20.0))
                        .on_hover_text(runner.input.keybinds.tooltip_for(KeyAction::CameraZoomIn))
                        .clicked()
                    {
                        runner.input.zoom_camera(2.0);
                        audio.trigger(SfxCue::UiClick);
                    }
                    if rw_micro_button(ui, "-", accent_cyan, false, Vec2::new(20.0, 20.0))
                        .on_hover_text(runner.input.keybinds.tooltip_for(KeyAction::CameraZoomOut))
                        .clicked()
                    {
                        runner.input.zoom_camera(-2.0);
                        audio.trigger(SfxCue::UiClick);
                    }
                    let _ = accent_amber;
                });
            });
        });

    area_resp.response.rect
}

/// Compact live FPS readout pill rendered right beside top-left micro controls when `show_fps == true`.
fn draw_fps_pill(ctx: &Context, fps: f32, pos: Pos2) -> Rect {
    let fps_col = if fps >= 55.0 {
        RW_ACCENT_EMERALD
    } else if fps >= 30.0 {
        RW_ACCENT_AMBER
    } else {
        RW_ACCENT_RED
    };
    let area_resp = egui::Area::new(egui::Id::unique("rw_hud_fps_pill"))
        .order(Order::Middle)
        .interactable(false)
        .fixed_pos(pos)
        .show(ctx, |ui| {
            rw_hud_frame(fps_col.gamma_multiply(0.75), 3).show(ui, |ui| {
                ui.label(
                    RichText::new(format!("{fps:.0} FPS"))
                        .monospace()
                        .strong()
                        .size(10.5)
                        .color(fps_col),
                );
            });
        });
    area_resp.response.rect
}

/// Compact 11-ping tactical selector dropdown opened beneath the top-left `Ping` button.
fn draw_tactical_ping_palette(
    ctx: &Context,
    runner: &mut MatchRunner,
    audio: &mut SynthAudioEngine,
    pos: Pos2,
) -> Rect {
    let accent_amber = RW_ACCENT_AMBER;
    let area_resp = egui::Area::new(egui::Id::unique("rw_hud_ping_palette"))
        .order(Order::Foreground)
        .fixed_pos(pos)
        .show(ctx, |ui| {
            rw_hud_frame(accent_amber.gamma_multiply(0.85), 5).show(ui, |ui| {
                ui.set_width(184.0);
                ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                ui.label(
                    RichText::new("Select Tactical Ping")
                        .strong()
                        .size(10.5)
                        .color(accent_amber),
                );
                let pings_disabled = !runner.input.show_map_pings_on_battlefield
                    && !runner.input.show_map_pings_on_minimap;
                if pings_disabled {
                    ui.label(
                        RichText::new("Pings hidden in Settings (World & Minimap off)")
                            .size(9.5)
                            .color(RW_ACCENT_AMBER),
                    );
                }
                ui.add_enabled_ui(!pings_disabled, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                        for kind in TacticalPingKind::ALL {
                            let col = rgba8_to_color32(kind.accent_color());
                            let selected = runner.selected_ping_kind == kind;
                            if rw_micro_button(
                                ui,
                                kind.label(),
                                col,
                                selected,
                                Vec2::new(56.0, 20.0),
                            )
                            .clicked()
                            {
                                runner.selected_ping_kind = kind;
                                runner.input.mode = CommandMode::TeamPing;
                                runner.input.show_ping_palette = false;
                                audio.trigger(SfxCue::UiClick);
                            }
                        }
                    });
                });
            });
        });
    area_resp.response.rect
}

/// Live toggleable Leaderboard widget anchored below the top-left minimap.
#[allow(clippy::too_many_lines)]
fn draw_live_leaderboard(
    ctx: &Context,
    runner: &mut MatchRunner,
    audio: &mut SynthAudioEngine,
    pos: Pos2,
    max_height: f32,
    disabled: bool,
) -> Rect {
    let accent_cyan = RW_ACCENT_CYAN;
    let accent_amber = RW_ACCENT_AMBER;
    let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
    let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

    let metric = runner.leaderboard_metric;
    let rows = runner.leaderboard_rows(metric, runner.leaderboard_group_by_team);
    let fow_redacted = runner.is_leaderboard_fow_redacted();
    let header_pad = if fow_redacted { 44.0 } else { 28.0 };
    let scroll_h = (max_height - header_pad).clamp(26.0, 160.0);
    let inner_max_h = max_height.max(scroll_h + header_pad);

    let area_resp = egui::Area::new(egui::Id::unique("rw_hud_live_leaderboard"))
        .order(Order::Middle)
        .interactable(!disabled)
        .default_size(Vec2::new(194.0, inner_max_h + 12.0))
        .fixed_pos(pos)
        .show(ctx, |ui| {
            ui.add_enabled_ui(!disabled, |ui| {
                rw_hud_frame(accent_cyan.gamma_multiply(0.7), 5).show(ui, |ui| {
                    ui.set_width(182.0);
                    ui.set_max_height(inner_max_h);
                    ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(metric.label())
                                .strong()
                                .size(11.0)
                                .color(accent_cyan),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if rw_micro_button(ui, "×", RW_ACCENT_RED, false, Vec2::new(17.0, 16.0))
                                .on_hover_text("Hide Leaderboard")
                                .clicked()
                            {
                                runner.leaderboard_metric = LeaderboardMetric::None;
                                audio.trigger(SfxCue::UiClick);
                            }
                            if rw_micro_button(ui, ">", accent_amber, false, Vec2::new(17.0, 16.0))
                                .on_hover_text("Cycle Leaderboard Metric")
                                .clicked()
                            {
                                let next = runner.leaderboard_metric.cycle_next();
                                runner.leaderboard_metric = if next == LeaderboardMetric::None {
                                    LeaderboardMetric::Income
                                } else {
                                    next
                                };
                                audio.trigger(SfxCue::UiClick);
                            }
                            let grp_lbl = if runner.leaderboard_group_by_team {
                                "Teams"
                            } else {
                                "Players"
                            };
                            if rw_micro_button(
                                ui,
                                grp_lbl,
                                accent_cyan,
                                runner.leaderboard_group_by_team,
                                Vec2::new(54.0, 16.0),
                            )
                            .on_hover_text("Toggle Players vs Teams grouping")
                            .clicked()
                            {
                                runner.leaderboard_group_by_team =
                                    !runner.leaderboard_group_by_team;
                                audio.trigger(SfxCue::UiClick);
                            }
                        });
                    });
                    ui.separator();
                    if fow_redacted {
                        ui.label(
                            RichText::new("Fog of War active — enemy stats hidden")
                                .size(9.2)
                                .color(text_muted),
                        );
                    }
                    egui::ScrollArea::vertical()
                        .id_salt("rw_live_leaderboard_scroll")
                        .max_height(scroll_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            for row in &rows {
                                let col = team_color32(usize::from(row.color_index));
                                let val_str = match metric {
                                    LeaderboardMetric::Income => format!("+${}/s", row.value),
                                    LeaderboardMetric::None => String::new(),
                                    _ => {
                                        let v32 = i32::try_from(row.value).unwrap_or(i32::MAX);
                                        format_credits_compact(v32)
                                    }
                                };
                                ui.horizontal(|ui| {
                                    let (sw, _) =
                                        ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                                    ui.painter().rect_filled(sw, CornerRadius::same(1), col);
                                    let name_col = if row.eliminated {
                                        text_muted
                                    } else {
                                        text_primary
                                    };
                                    let disp = truncate_display_name(&row.label, 14);
                                    ui.label(RichText::new(disp).size(10.5).color(name_col));
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            ui.label(
                                                RichText::new(val_str)
                                                    .monospace()
                                                    .strong()
                                                    .size(10.0)
                                                    .color(if row.eliminated {
                                                        text_muted
                                                    } else {
                                                        accent_amber
                                                    }),
                                            );
                                        },
                                    );
                                });
                            }
                        });
                });
            });
        });

    area_resp.response.rect
}

/// Clickable War Log feed anchored cleanly above bottom-left selection & chat.
/// Clicking an entry jumps the camera immediately to `entry.world_pos`.
struct WarLogRow {
    ts: String,
    tag: String,
    col: Color32,
    text: String,
    pos_opt: Option<[f32; 2]>,
}

fn draw_war_log_feed(
    ctx: &Context,
    runner: &mut MatchRunner,
    audio: &mut SynthAudioEngine,
    bottom_offset_y: f32,
    max_width: f32,
    max_height: f32,
    disabled: bool,
) -> Option<Rect> {
    if runner.war_log.is_empty() {
        return None;
    }
    let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
    let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);
    let max_entries = if max_height < 58.0 {
        1
    } else if max_height < 96.0 {
        2
    } else {
        4
    };
    let cur_tick = runner.world.tick().0;
    let mut recent: Vec<WarLogRow> = runner
        .war_log
        .iter()
        .rev()
        .filter(|e| {
            cur_tick.saturating_sub(e.tick) <= crate::match_runner::WAR_LOG_VISIBLE_LIFETIME_TICKS
        })
        .take(max_entries)
        .map(|e| WarLogRow {
            ts: e.formatted_timestamp(),
            tag: e.kind.label().to_owned(),
            col: rgba8_to_color32(e.kind.accent_color()),
            text: e.text.clone(),
            pos_opt: e.world_pos,
        })
        .collect();
    recent.reverse();
    if recent.is_empty() {
        return None;
    }

    let clamped_w = max_width.clamp(150.0, 296.0);
    #[allow(clippy::cast_precision_loss)]
    let est_h = (recent.len() as f32 * 20.0 + 12.0).min(max_height);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let max_chars = ((clamped_w / 6.8).floor() as usize).clamp(20, 44);
    let mut jump_target: Option<[f32; 2]> = None;
    let area_resp = egui::Area::new(egui::Id::unique("rw_hud_war_log"))
        .order(Order::Middle)
        .interactable(!disabled)
        .default_size(Vec2::new(clamped_w, est_h))
        .anchor(Align2::LEFT_BOTTOM, Vec2::new(HUD_MARGIN, bottom_offset_y))
        .show(ctx, |ui| {
            ui.add_enabled_ui(!disabled, |ui| {
                rw_hud_frame(rw_subtle_border(), 4).show(ui, |ui| {
                    ui.set_max_width(clamped_w);
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                    for row in &recent {
                        let line = format!("[{}] [{}] {}", row.ts, row.tag, row.text);
                        let btn = ui.add(
                            egui::Button::new(
                                RichText::new(truncate_display_name(&line, max_chars))
                                    .monospace()
                                    .size(10.0)
                                    .color(if row.pos_opt.is_some() {
                                        row.col
                                    } else {
                                        text_primary
                                    }),
                            )
                            .truncate()
                            .frame(false),
                        );
                        let jump_hk = runner
                            .input
                            .keybinds
                            .active_primary(KeyAction::JumpToLastEvent)
                            .map(crate::input::KeyChord::display_label)
                            .unwrap_or_default();
                        let resp = if row.pos_opt.is_some() {
                            let hint = if jump_hk.is_empty() {
                                format!("{}\nClick to jump camera", row.text)
                            } else {
                                format!("{}\nClick to jump camera {jump_hk}", row.text)
                            };
                            btn.on_hover_text(hint)
                        } else {
                            btn.on_hover_text(&row.text)
                        };
                        if resp.clicked()
                            && let Some(pos) = row.pos_opt
                        {
                            jump_target = Some(pos);
                        }
                    }
                    let _ = text_muted;
                });
            });
        });

    if let Some(pos) = jump_target {
        let map_w = runner.world.map().world_width().to_f32();
        let map_h = runner.world.map().world_height().to_f32();
        runner.input.jump_camera_to(pos, map_w, map_h);
        audio.trigger(SfxCue::UiClick);
    }

    Some(area_resp.response.rect)
}

/// Top-Right Credits & Income header aligned directly above the Right Sidebar:
/// - Row 1: Bold `$credits` on left; `||` / `-` / `1x` / `+` / `Menu` on right.
/// - Row 2: `+$income/s` on left; plain-English `Auto-Micro` toggle (or timer/cap in Replay) on right.
/// - Row 3 (non-Replay): Match timer on left; active mobile units / team unit cap on right.
#[allow(clippy::too_many_lines)]
fn draw_top_right_resources(
    ctx: &Context,
    runner: &mut MatchRunner,
    path_bridge: &mut SmartPathBridge,
    audio: &mut SynthAudioEngine,
    action: &mut HudFrameAction,
    disabled: bool,
) -> (Rect, Vec<(Rect, Rect)>) {
    let accent_cyan = rgba8_to_color32(CYBERPUNK_HUD.accent_cyan);
    let accent_amber = rgba8_to_color32(CYBERPUNK_HUD.accent_amber);
    let accent_acid = rgba8_to_color32(CYBERPUNK_HUD.accent_acid);
    let accent_magenta = rgba8_to_color32(CYBERPUNK_HUD.accent_magenta);
    let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
    let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

    let viewer = runner.active_viewer_team();
    let single_player_cap = runner.world.config().effective_unit_cap();
    let is_replay_all = runner.mode == GameModeKind::Replay && runner.replay.observer_reveal_fog;
    let viewer_player = runner.active_viewer_player();
    let (credits, income, mobile_cnt, unit_cap, unit_cap_text, econ_hover_breakdown) = if let Some(
        pid,
    ) =
        viewer_player
    {
        // P2CU-089: Use authoritative `player_unit_count` (based on `unit_counts_toward_cap`)
        // so deployed mobile units like Mobile Turret are never misreported as "queued"!
        let owned_mobile = runner.world.player_unit_count(pid);
        let total = runner.world.player_unit_and_queue_count(pid);
        let queued = total.saturating_sub(owned_mobile);
        let cap_txt = if queued > 0 {
            format!("Units: {total}/{single_player_cap} ({queued} queued)")
        } else {
            format!("Units: {total}/{single_player_cap}")
        };
        (
            runner.world.player_credits(pid),
            runner.player_income_per_sec(pid),
            total,
            single_player_cap,
            cap_txt,
            format!(
                "Credits: {} (+${}/s)\nUnits: {owned_mobile} live + {queued} queued / {single_player_cap} cap",
                format_credits(runner.world.player_credits(pid)),
                runner.player_income_per_sec(pid),
            ),
        )
    } else {
        // UI-029: Observer / Replay economy clearly labels team aggregate & sums actual
        // participating player limits instead of mixing a team numerator with 1 player's cap!
        let team_players: Vec<_> = runner
            .world
            .config()
            .players
            .iter()
            .filter(|p| p.control != PlayerControl::Observer && (is_replay_all || p.team == viewer))
            .collect();
        let member_count = u32::try_from(team_players.len()).unwrap_or(1).max(1);
        let aggregate_cap = single_player_cap.saturating_mul(member_count);
        let (team_mobile, total_cnt, sum_credits, sum_income) = if is_replay_all {
            let mut m = 0_u32;
            let mut tot = 0_u32;
            let mut c = 0_i32;
            let mut inc = 0_i32;
            for p in &team_players {
                let pm = runner.world.player_unit_count(p.id);
                m = m.saturating_add(pm);
                tot = tot.saturating_add(runner.world.player_unit_and_queue_count(p.id));
                c = c.saturating_add(runner.world.player_credits(p.id));
                inc = inc.saturating_add(runner.player_income_per_sec(p.id));
            }
            (m, tot, c, inc)
        } else {
            let tm = runner.world.team_unit_count(viewer);
            (
                tm,
                runner.world.team_unit_and_queue_count(viewer),
                runner.world.team_credits(viewer),
                runner.team_income_per_sec(viewer),
            )
        };
        let queued = total_cnt.saturating_sub(team_mobile);
        let scope_lbl = if is_replay_all {
            String::from("All Teams")
        } else {
            crate::theme::team_short_label(viewer)
        };
        let cap_txt = if queued > 0 {
            format!("{scope_lbl}: {total_cnt}/{aggregate_cap} ({queued}q)")
        } else {
            format!("{scope_lbl}: {total_cnt}/{aggregate_cap}")
        };
        let mut tip_lines = vec![format!(
            "{scope_lbl} Aggregate ({member_count} seats): {} (+${sum_income}/s)",
            format_credits(sum_credits)
        )];
        for p in &team_players {
            let pm = runner.world.player_unit_count(p.id);
            let pt = runner.world.player_unit_and_queue_count(p.id);
            let pq = pt.saturating_sub(pm);
            tip_lines.push(format!(
                "  {} (T{}): {} (+${}/s) · {pt}/{single_player_cap} ({pq}q)",
                p.name,
                u16::from(p.team.0) + 1,
                format_credits(runner.world.player_credits(p.id)),
                runner.player_income_per_sec(p.id),
            ));
        }
        (
            sum_credits,
            sum_income,
            total_cnt,
            aggregate_cap,
            cap_txt,
            tip_lines.join("\n"),
        )
    };
    let outcome_modal_active = runner.match_outcome.is_some() && !runner.outcome_dismissed;
    let mut row_pairs: Vec<(Rect, Rect)> = Vec::with_capacity(3);

    let area_resp = egui::Area::new(egui::Id::unique("rw_hud_top_right_resources"))
        .order(Order::Middle)
        .interactable(!disabled)
        .anchor(Align2::RIGHT_TOP, Vec2::new(-HUD_MARGIN, HUD_MARGIN))
        .show(ctx, |ui| {
            if disabled {
                ui.disable();
            }
            rw_hud_frame(accent_amber.gamma_multiply(0.72), 6).show(ui, |ui| {
                ui.set_width(RW_SIDEBAR_WIDTH - 14.0);
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);

                let credits_display = format_credits_compact(credits);
                let credits_font_sz = if credits.unsigned_abs() >= 100_000 {
                    13.5
                } else {
                    15.0
                };
                let income_display = if income >= 10_000 {
                    let k = f64::from(income) / 1_000.0;
                    format!("+${k:.1}k/s")
                } else {
                    format!("+${income}/s")
                };

                let kb = runner.input.keybinds.clone();
                // Row 1: Bold RW Credits on left; Pause / Speed / Menu on right (zero collision, live keybind hints `UI-028`)
                ui.horizontal(|ui| {
                    let credits_resp = ui
                        .label(
                            RichText::new(credits_display)
                                .monospace()
                                .strong()
                                .size(credits_font_sz)
                                .color(accent_amber),
                        )
                        .on_hover_text(&econ_hover_breakdown);

                    let mut controls_rect = Rect::NOTHING;
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(2.5, 0.0);
                        let menu_open = runner.input.show_pause_menu;
                        let menu_hk = kb.active_hint_label(KeyAction::CancelOrClear);
                        let menu_resp = rw_micro_button(
                            ui,
                            "Menu",
                            accent_magenta,
                            menu_open,
                            Vec2::new(38.0, 19.0),
                        )
                        .on_hover_text(format!("Open Pause & Command Menu [{menu_hk}]"));
                        controls_rect = controls_rect.union(menu_resp.rect);
                        if menu_resp.clicked() && !outcome_modal_active {
                            let opening = !runner.input.show_pause_menu;
                            runner.input.show_pause_menu = opening;
                            runner.input.show_in_game_settings = false;
                            if opening {
                                runner.input.pause_before_menu = Some(runner.paused);
                                runner.input.show_keybinds_overlay = false;
                                runner.input.pending_rebind = None;
                                runner.input.chat_open = false;
                            }
                            if matches!(
                                runner.mode,
                                GameModeKind::Skirmish | GameModeKind::Sandbox
                            ) {
                                runner.paused = if opening {
                                    true
                                } else {
                                    runner.input.pause_before_menu.take().unwrap_or(false)
                                };
                            }
                            audio.trigger(SfxCue::UiClick);
                        }

                        if runner.mode != GameModeKind::Replay
                            && runner.mode != GameModeKind::Multiplayer
                        {
                            let spd = runner.current_game_speed();
                            let non_default = (spd - 1.0).abs() > 0.04;
                            let spd_label = if (spd - spd.round()).abs() < 0.02 {
                                format!("{:.0}x", spd.round())
                            } else if ((spd * 10.0) - (spd * 10.0).round()).abs() < 0.05 {
                                format!("{spd:.1}x")
                            } else {
                                format!("{spd:.2}x")
                            };
                            let fast_hk = kb.active_hint_label(KeyAction::SpeedUp);
                            let slow_hk = kb.active_hint_label(KeyAction::SpeedDown);
                            let plus_resp =
                                rw_micro_button(ui, "+", accent_amber, false, Vec2::new(16.0, 19.0))
                                    .on_hover_text(format!("Faster [{fast_hk}] (up to 5.0x)"));
                            controls_rect = controls_rect.union(plus_resp.rect);
                            if plus_resp.clicked() {
                                let _ = runner.step_game_speed_faster();
                                audio.trigger(SfxCue::UiClick);
                            }
                            let spd_resp = rw_micro_button(
                                ui,
                                &spd_label,
                                accent_amber,
                                non_default,
                                Vec2::new(40.0, 19.0),
                            )
                            .on_hover_text(
                                "Game Speed — Left-click: reset to 1x | Right-click: slower",
                            );
                            controls_rect = controls_rect.union(spd_resp.rect);
                            if spd_resp.clicked() {
                                let _ = runner.set_game_speed(1.0);
                                audio.trigger(SfxCue::UiClick);
                            } else if spd_resp.secondary_clicked() {
                                let _ = runner.step_game_speed_slower();
                                audio.trigger(SfxCue::UiClick);
                            }
                            let minus_resp =
                                rw_micro_button(ui, "-", accent_amber, false, Vec2::new(16.0, 19.0))
                                    .on_hover_text(format!(
                                        "Slower [{slow_hk}] (down to 0.1x Sandbox / 0.25x SP)"
                                    ));
                            controls_rect = controls_rect.union(minus_resp.rect);
                            if minus_resp.clicked() {
                                let _ = runner.step_game_speed_slower();
                                audio.trigger(SfxCue::UiClick);
                            }
                        }

                        let is_paused = runner.clock_paused();
                        let pause_hk = kb.active_hint_label(KeyAction::TogglePause);
                        let pause_resp = rw_micro_button(
                            ui,
                            if is_paused { ">" } else { "||" },
                            if is_paused {
                                accent_magenta
                            } else {
                                accent_cyan
                            },
                            is_paused,
                            Vec2::new(22.0, 19.0),
                        )
                        .on_hover_text(if is_paused {
                            format!("Resume Match [{pause_hk}]")
                        } else {
                            format!("Pause Match [{pause_hk}]")
                        });
                        controls_rect = controls_rect.union(pause_resp.rect);
                        if pause_resp.clicked() {
                            runner.toggle_pause();
                            audio.trigger(SfxCue::UiClick);
                        }
                    });
                    if controls_rect.is_positive() {
                        row_pairs.push((credits_resp.rect, controls_rect));
                    }
                });

                // Row 2: Income cleanly stacked directly under Credits; Auto-Micro (or Replay timer/cap) on right
                ui.horizontal(|ui| {
                    let income_resp = ui
                        .label(
                            RichText::new(income_display)
                                .monospace()
                                .strong()
                                .size(11.0)
                                .color(accent_acid),
                        )
                        .on_hover_text(format!("Passive & Extractor Income: +${income}/s"));

                    let mut right_rect = Rect::NOTHING;
                    if runner.mode == GameModeKind::Replay {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let cap_r = ui
                                .label(
                                    RichText::new(&unit_cap_text)
                                        .monospace()
                                        .size(10.0)
                                        .color(if mobile_cnt >= unit_cap {
                                            accent_magenta
                                        } else {
                                            text_muted
                                        }),
                                )
                                .on_hover_text("Active Mobile Units / Team Unit Cap");
                            let sep_r = ui.label(RichText::new("·").size(10.0).color(text_muted));
                            let clk_r = ui.label(
                                RichText::new(runner.formatted_match_timer())
                                    .monospace()
                                    .size(10.0)
                                    .color(text_primary),
                            );
                            right_rect = cap_r.rect.union(sep_r.rect).union(clk_r.rect);
                        });
                    } else if runner.is_local_observer() {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let obs_resp = ui
                                .label(
                                    RichText::new("Observer")
                                        .strong()
                                        .size(10.5)
                                        .color(accent_cyan),
                                )
                                .on_hover_text(
                                    "Spectator / Observer mode: full vision, read-only controls",
                                );
                            right_rect = right_rect.union(obs_resp.rect);
                        });
                    } else {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let mut micro_on = path_bridge.enable_offscreen_self_preservation;
                            let dot_col = if micro_on { accent_acid } else { accent_cyan };
                            let micro_col = if micro_on { accent_acid } else { text_muted };
                            let micro_label = if micro_on {
                                "Auto-Micro: On"
                            } else {
                                "Auto-Micro: Off"
                            };
                            let tip = "Automatic unit retreat\nToggle automatic retreats for exposed off-screen idle units";
                            let micro_resp = rw_micro_button(
                                ui,
                                micro_label,
                                micro_col,
                                micro_on,
                                Vec2::new(112.0, 18.0),
                            )
                            .on_hover_text(tip);
                            right_rect = right_rect.union(micro_resp.rect);
                            if micro_resp.clicked() {
                                micro_on = !micro_on;
                                path_bridge.enable_offscreen_self_preservation = micro_on;
                                action.settings_dirty = true;
                                audio.trigger(SfxCue::UiClick);
                            }
                            let (dot_rect, dot_resp) =
                                ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                            ui.painter().circle_filled(dot_rect.center(), 3.0, dot_col);
                            right_rect = right_rect.union(dot_rect);
                            dot_resp.on_hover_text(tip);
                        });
                    }
                    if right_rect.is_positive() {
                        row_pairs.push((income_resp.rect, right_rect));
                    }
                });

                // Row 3 (non-Replay): Match clock on left; Active Mobile Units / Cap on right
                if runner.mode != GameModeKind::Replay {
                    ui.horizontal(|ui| {
                        let clk_resp = ui.label(
                            RichText::new(runner.formatted_match_timer())
                                .monospace()
                                .size(10.0)
                                .color(text_primary),
                        );
                        let mut cap_rect = Rect::NOTHING;
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let cap_resp = ui
                                .label(
                                    RichText::new(&unit_cap_text)
                                        .monospace()
                                        .size(10.0)
                                        .color(if mobile_cnt >= unit_cap {
                                            accent_magenta
                                        } else {
                                            text_muted
                                        }),
                                )
                                .on_hover_text("Active Mobile Units / Team Unit Cap");
                            cap_rect = cap_resp.rect;
                        });
                        if cap_rect.is_positive() {
                            row_pairs.push((clk_resp.rect, cap_rect));
                        }
                    });
                }
            });
        });

    paint_cyber_corner_hints(ctx, area_resp.response.rect, accent_amber);
    (area_resp.response.rect, row_pairs)
}

/// Strips optional cyberpunk subtitle after `—` or ` - ` to keep in-game HUD labels crisp.
fn primary_unit_name(display_name: &str) -> &str {
    let base = display_name
        .split(" — ")
        .next()
        .unwrap_or(display_name)
        .split(" - ")
        .next()
        .unwrap_or(display_name);
    base.trim()
}

/// Clean readable English label for right-sidebar build/produce/upgrade tiles
/// (distinct concise labels for every T1/T2/T3 factory & turret; `"Upgrade T2"` ONLY on actual
/// `BuildTileKind::UpgradeTo` tiles!).
fn readable_tile_name(display_name: &str, is_upgrade_tile: bool) -> String {
    let normalized = primary_unit_name(display_name)
        .replace(" (T1)", " T1")
        .replace(" (T2)", " T2")
        .replace(" (T3)", " T3");
    if is_upgrade_tile
        && matches!(
            normalized.as_str(),
            "Land Factory T2" | "Air Factory T2" | "Sea Factory T2" | "Mech Factory T2"
        )
    {
        return String::from("Upgrade T2");
    }
    let base = normalized
        .replace("Command Center", "Cmd Center")
        .replace("Experimental ", "Exp. ")
        .replace("Land Factory T2", "Land Fac T2")
        .replace("Air Factory T2", "Air Fac T2")
        .replace("Sea Factory T2", "Sea Fac T2")
        .replace("Mech Factory T2", "Mech Fac T2")
        .replace("Land Factory T1", "Land Factory")
        .replace("Air Factory T1", "Air Factory")
        .replace("Sea Factory T1", "Sea Factory")
        .replace("Mech Factory T1", "Mech Factory")
        .replace("Anti-Air Turret T3", "AA Turret T3")
        .replace("Anti-Air Turret T2", "AA Turret T2")
        .replace("Anti-Air Turret T1", "AA Turret")
        .replace("Anti-Air Turret", "AA Turret")
        .replace("Artillery Turret T2", "Arty Tur T2")
        .replace("Artillery Turret T1", "Arty Tur T1")
        .replace("Artillery Turret", "Arty Tur T1")
        .replace("Lightning Turret T2", "Tesla T2")
        .replace("Lightning Turret T1", "Tesla T1")
        .replace("Lightning Turret", "Tesla T1")
        .replace("Tesla Turret T2", "Tesla T2")
        .replace("Tesla Turret T1", "Tesla T1")
        .replace("Tesla Turret", "Tesla T1")
        .replace("Laser Defense T2", "Laser Def T2")
        .replace("Laser Defense T1", "Laser Def")
        .replace("Laser Defense", "Laser Def")
        .replace("Turret T1", "Turret")
        .replace("Extractor T1", "Extractor")
        .replace("Fabricator T1", "Fabricator")
        .replace("Heavy Hover Tank", "Hvy Hover")
        .replace("Artillery Mech", "Arty Mech")
        .replace("Anti-Air Tank", "AA Tank")
        .replace("Anti-Air Ship", "AA Ship")
        .replace("Anti-Air Mech", "AA Mech")
        .replace("Anti-Nuke Defense", "Anti-Nuke")
        .replace("Nuclear Missile Silo", "Nuke Silo")
        .replace("Missile Airship", "Missile Ship")
        .replace("Amphibious Jet", "Amphib Jet")
        .replace("Combat Engineer", "Combat Eng")
        .replace("Mech Engineer", "Mech Eng")
        .replace(" T1", "");
    if base.chars().count() <= 13 {
        return base;
    }
    let mut out: String = base.chars().take(12).collect();
    out.push('…');
    out
}

/// Bottom-Left compact selection strip: clickable subgroup sprite chips (strictly height-budgeted
/// so 60+ mod types never overwhelm 720p, `UI-025`) + independent `Groups 1..0` recall row (visible
/// whenever any control group is populated even when nothing is selected, `UI-025`).
#[allow(clippy::too_many_lines)]
fn draw_bottom_left_selection(
    ctx: &Context,
    runner: &mut MatchRunner,
    audio: &mut SynthAudioEngine,
    max_width: f32,
    disabled: bool,
) -> Option<Rect> {
    let selected: Vec<UnitId> = runner.input.selected.iter().copied().collect();
    let first_id = runner.input.primary_selected_unit(&runner.world);
    let unit_opt = first_id.and_then(|id| runner.world.unit(id).cloned());
    let has_populated_groups = runner.input.control_groups.iter().any(|g| !g.is_empty());
    if unit_opt.is_none() && !has_populated_groups {
        return None;
    }
    let subgroups = if unit_opt.is_some() {
        runner.input.selection_subgroups(&runner.world)
    } else {
        Vec::new()
    };
    let selected_groups = runner.input.selected_control_groups();

    let accent_cyan = rgba8_to_color32(CYBERPUNK_HUD.accent_cyan);
    let accent_amber = rgba8_to_color32(CYBERPUNK_HUD.accent_amber);
    let accent_magenta = rgba8_to_color32(CYBERPUNK_HUD.accent_magenta);
    let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);
    let unit_color_idx = unit_opt
        .as_ref()
        .and_then(|u| {
            crate::theme::owner_color_index_in_config(runner.world.config(), u.owner, u.team)
        })
        .unwrap_or(0);

    let area_resp = egui::Area::new(egui::Id::unique("rw_hud_bottom_left_selection"))
        .order(Order::Middle)
        .interactable(!disabled)
        .constrain(true)
        .default_size(Vec2::new(max_width.clamp(140.0, 360.0), 92.0))
        .anchor(Align2::LEFT_BOTTOM, Vec2::new(HUD_MARGIN, -HUD_MARGIN))
        .show(ctx, |ui| {
            if disabled {
                ui.disable();
            }
            rw_hud_frame(accent_cyan.gamma_multiply(0.68), 5).show(ui, |ui| {
                ui.set_max_width((max_width - 14.0).clamp(126.0, 346.0));
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);

                // Row 1 (only when 2+ units selected and `show_selected_unit_list` enabled):
                // Height-budgeted scrollable Subgroup Chips OR Individual Unit Mini-Cards (`UI-025`, `UI-031`)
                if runner.input.show_selected_unit_list
                    && let Some(unit) = unit_opt.as_ref()
                    && subgroups.len() > 1
                {
                    let shift_held = ui.input(|i| i.modifiers.shift);
                    let mut isolate_type: Option<UnitTypeId> = None;
                    let mut remove_type: Option<UnitTypeId> = None;
                    let mut focus_type: Option<UnitTypeId> = None;

                    ui.add(
                        egui::Label::new(
                            RichText::new(format!(
                                "Types: {} ({} units)",
                                subgroups.len(),
                                selected.len()
                            ))
                            .size(10.0)
                            .color(text_muted),
                        )
                        .extend(),
                    );
                    let subgroup_budget_h = (ctx.content_rect().height() * 0.22).clamp(54.0, 112.0);
                    let mut draw_subgroup_chips = |ui: &mut Ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                        for (utype, members) in &subgroups {
                            let code_name = runner
                                .world
                                .registry()
                                .unit(*utype)
                                .map_or("tank", |p| p.code_name.as_str());
                            let sub_color_idx = members
                                .first()
                                .and_then(|&mid| runner.world.unit(mid))
                                .and_then(|mu| {
                                    crate::theme::owner_color_index_in_config(
                                        runner.world.config(),
                                        mu.owner,
                                        mu.team,
                                    )
                                })
                                .unwrap_or(unit_color_idx);
                            let tip = format_unit_stat_tooltip(
                                runner,
                                *utype,
                                None,
                                Some(&format!(
                                    "Selected: {}\nLeft-click: Isolate | Shift+Click: Remove | Right-click / Tab: Focus",
                                    members.len()
                                )),
                            );
                            let is_active = runner.input.active_subgroup_type == Some(*utype)
                                || (runner.input.active_subgroup_type.is_none()
                                    && unit.unit_type == *utype);
                            let (crect, cresp) =
                                ui.allocate_exact_size(Vec2::new(50.0, 24.0), Sense::click());
                            let cp = ui.painter();
                            cp.rect_filled(
                                crect,
                                CornerRadius::same(2),
                                if is_active {
                                    Color32::from_rgba_unmultiplied(20, 44, 62, 238)
                                } else {
                                    Color32::from_rgba_unmultiplied(16, 24, 36, 228)
                                },
                            );
                            let thumb_r = Rect::from_min_size(
                                Pos2::new(crect.min.x + 2.0, crect.min.y + 2.0),
                                Vec2::splat(20.0),
                            );
                            paint_unit_thumbnail(
                                ctx,
                                cp,
                                thumb_r,
                                code_name,
                                sub_color_idx,
                                Color32::WHITE,
                            );
                            draw_outlined_text(
                                cp,
                                Pos2::new(crect.max.x - 4.0, crect.center().y),
                                Align2::RIGHT_CENTER,
                                &format!("×{}", members.len()),
                                FontId::monospace(10.0),
                                if is_active { accent_cyan } else { accent_amber },
                            );
                            cp.rect_stroke(
                                crect,
                                CornerRadius::same(2),
                                Stroke::new(
                                    1.0,
                                    if is_active {
                                        accent_cyan
                                    } else {
                                        accent_amber.gamma_multiply(0.65)
                                    },
                                ),
                                StrokeKind::Inside,
                            );
                            let chip_resp = cresp.on_hover_text(tip);
                            if chip_resp.clicked() {
                                if shift_held {
                                    remove_type = Some(*utype);
                                } else {
                                    isolate_type = Some(*utype);
                                }
                            } else if chip_resp.secondary_clicked() {
                                focus_type = Some(*utype);
                            }
                        }
                    };
                    #[allow(clippy::cast_precision_loss)]
                    let need_wrap = subgroups.len() > 6
                        || (subgroups.len() as f32 * 53.0) > (max_width - 20.0);
                    if subgroups.len() > 6 {
                        egui::ScrollArea::vertical()
                            .id_salt("rw_hud_subgroups_scroll")
                            .max_height(subgroup_budget_h)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(&mut draw_subgroup_chips);
                            });
                    } else if need_wrap {
                        ui.horizontal_wrapped(&mut draw_subgroup_chips);
                    } else {
                        ui.horizontal(&mut draw_subgroup_chips);
                    }

                    if let Some(ty) = isolate_type {
                        let _ = runner.input.isolate_subgroup(&runner.world, ty);
                        audio.trigger(SfxCue::UiClick);
                    } else if let Some(ty) = remove_type {
                        let _ = runner.input.remove_subgroup(&runner.world, ty);
                        audio.trigger(SfxCue::UiClick);
                    } else if let Some(ty) = focus_type {
                        runner.input.active_subgroup_type = Some(ty);
                        audio.trigger(SfxCue::UiClick);
                    }
                } else if runner.input.show_selected_unit_list
                    && selected.len() > 1
                    && let Some(primary_uid) = first_id
                {
                    let mut focus_unit: Option<UnitId> = None;
                    let mut remove_unit: Option<UnitId> = None;
                    let shift_held = ui.input(|i| i.modifiers.shift);

                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                        for &uid in selected.iter().take(10) {
                            let Some(u) = runner.world.unit(uid) else {
                                continue;
                            };
                            let u_code = runner
                                .world
                                .registry()
                                .unit(u.unit_type)
                                .map_or("tank", |p| p.code_name.as_str());
                            let u_col_idx = crate::theme::owner_color_index_in_config(
                                runner.world.config(),
                                u.owner,
                                u.team,
                            )
                            .unwrap_or(0);
                            let resp = draw_selection_mini_tile(
                                ctx,
                                ui,
                                u,
                                u_code,
                                u_col_idx,
                                uid == primary_uid,
                                true,
                            );
                            if resp.clicked() {
                                if shift_held {
                                    remove_unit = Some(uid);
                                } else {
                                    focus_unit = Some(uid);
                                }
                            }
                        }
                        if selected.len() > 10 {
                            ui.label(
                                RichText::new(format!("+{}", selected.len() - 10))
                                    .monospace()
                                    .strong()
                                    .size(10.5)
                                    .color(accent_cyan),
                            );
                        }
                    });

                    if let Some(uid) = focus_unit {
                        runner.input.selected.clear();
                        runner.input.selected.insert(uid);
                        audio.trigger(SfxCue::UiClick);
                    } else if let Some(uid) = remove_unit {
                        runner.input.selected.remove(&uid);
                        audio.trigger(SfxCue::UiClick);
                    }
                }

                // Bottom row: Clean Control Groups bar (`Groups 1..9 0 ×`)
                {
                    let (ctrl_held, shift_held, alt_held) =
                        ui.input(|i| (i.modifiers.ctrl, i.modifiers.shift, i.modifiers.alt));
                    let mut group_action: Option<(usize, bool, bool)> = None;
                    let mut do_ungroup = false;

                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(2.0, 2.0);
                        ui.label(
                            RichText::new("Groups")
                                .size(10.0)
                                .color(text_muted),
                        );
                        for slot in [1_usize, 2, 3, 4, 5, 6, 7, 8, 9, 0] {
                            let in_sel = selected_groups.contains(&slot);
                            let occupied = !runner.input.control_groups[slot].is_empty();
                            let col = if in_sel {
                                accent_cyan
                            } else if occupied {
                                accent_amber
                            } else {
                                text_muted
                            };
                            let resp = rw_micro_button(
                                ui,
                                &format!("{slot}"),
                                col,
                                in_sel,
                                Vec2::new(16.0, 16.0),
                            )
                            .on_hover_text(format!(
                                "Control Group {slot}\nLeft-click: Recall/Assign | Double-click: Center camera | Ctrl+Click: Assign | Shift+Click: Add to selection | Alt+Click: Move to group | Right-click: Clear"
                            ));
                            if resp.double_clicked() {
                                group_action = Some((slot, false, true));
                            } else if resp.clicked() {
                                group_action = Some((slot, false, false));
                            } else if resp.secondary_clicked() {
                                group_action = Some((slot, true, false));
                            }
                        }
                        let has_any_group = !selected_groups.is_empty();
                        let ungroup_hk = runner
                            .input
                            .keybinds
                            .active_primary(KeyAction::UngroupSelected)
                            .map(crate::input::KeyChord::display_label)
                            .unwrap_or_default();
                        let ungroup_tip = if ungroup_hk.is_empty() {
                            String::from("Remove selected units from control groups")
                        } else {
                            format!("Remove selected units from control groups [{ungroup_hk}]")
                        };
                        if rw_micro_button(
                            ui,
                            "×",
                            if has_any_group {
                                accent_magenta
                            } else {
                                text_muted
                            },
                            has_any_group,
                            Vec2::new(18.0, 16.0),
                        )
                        .on_hover_text(ungroup_tip)
                        .clicked()
                        {
                            do_ungroup = true;
                        }
                    });

                    if do_ungroup {
                        let _ = runner.input.ungroup_selected();
                        audio.trigger(SfxCue::UiClick);
                    } else if let Some((slot, is_clear, is_double_click)) = group_action {
                        if is_clear {
                            let _ = runner.input.clear_control_group(slot);
                        } else if ctrl_held && shift_held {
                            runner.input.append_control_group(slot);
                        } else if ctrl_held {
                            runner.input.assign_control_group(slot);
                        } else if alt_held {
                            runner.input.steal_control_group(slot);
                        } else if shift_held {
                            let _ = runner
                                .input
                                .add_control_group_to_selection(slot, &runner.world);
                        } else if runner.input.control_groups[slot].is_empty() {
                            runner.input.assign_control_group(slot);
                        } else {
                            let _ = runner.input.recall_control_group(
                                slot,
                                &runner.world,
                                is_double_click,
                            );
                        }
                        audio.trigger(SfxCue::UiClick);
                    }
                }
            });
        });

    paint_cyber_corner_hints(ctx, area_resp.response.rect, accent_cyan);
    Some(area_resp.response.rect)
}

/// Paints a single compact multi-unit selection tile (`30x28 px`) with cached sprite thumbnail + HP/shield bars.
fn draw_selection_mini_tile(
    ctx: &Context,
    ui: &mut Ui,
    unit: &UnitState,
    code_name: &str,
    color_index: u8,
    primary: bool,
    clickable: bool,
) -> Response {
    let accent_cyan = rgba8_to_color32(CYBERPUNK_HUD.accent_cyan);
    let shield_cyan = rgba8_to_color32(CYBERPUNK_HUD.shield_cyan);
    let sense = if clickable {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(30.0, 28.0), sense);
    let p = ui.painter();

    let fill = if resp.hovered() {
        Color32::from_rgba_unmultiplied(28, 48, 68, 240)
    } else {
        Color32::from_rgba_unmultiplied(18, 26, 38, 232)
    };
    let border = if primary || resp.hovered() {
        accent_cyan
    } else {
        rw_subtle_border()
    };
    p.rect_filled(rect, CornerRadius::same(2), fill);

    let thumb_rect = Rect::from_min_max(
        Pos2::new(rect.min.x + 5.0, rect.min.y + 1.5),
        Pos2::new(rect.max.x - 5.0, rect.max.y - 7.5),
    );
    paint_unit_thumbnail(ctx, p, thumb_rect, code_name, color_index, Color32::WHITE);

    p.rect_stroke(
        rect,
        CornerRadius::same(2),
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );

    // Mini HP bar at bottom
    #[allow(clippy::cast_precision_loss)]
    let hp_frac = if unit.max_hp > 0 {
        (unit.hp.max(0) as f32 / unit.max_hp as f32).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let bar_bg = Rect::from_min_max(
        Pos2::new(rect.min.x + 2.0, rect.max.y - 5.0),
        Pos2::new(rect.max.x - 2.0, rect.max.y - 2.0),
    );
    p.rect_filled(
        bar_bg,
        CornerRadius::ZERO,
        Color32::from_rgb(0x0A, 0x0E, 0x15),
    );
    p.rect_filled(
        Rect::from_min_size(
            bar_bg.min,
            Vec2::new(bar_bg.width() * hp_frac, bar_bg.height()),
        ),
        CornerRadius::ZERO,
        health_bar_color(hp_frac),
    );

    // Optional mini shield sliver above HP bar
    if unit.max_shield > 0 {
        #[allow(clippy::cast_precision_loss)]
        let sh_frac = (unit.shield.max(0) as f32 / unit.max_shield as f32).clamp(0.0, 1.0);
        let sh_bar = Rect::from_min_max(
            Pos2::new(rect.min.x + 2.0, rect.max.y - 7.0),
            Pos2::new(rect.max.x - 2.0, rect.max.y - 5.5),
        );
        p.rect_filled(
            Rect::from_min_size(
                sh_bar.min,
                Vec2::new(sh_bar.width() * sh_frac, sh_bar.height()),
            ),
            CornerRadius::ZERO,
            shield_cyan,
        );
    }

    resp
}

/// Kind of context-sensitive tile shown in the bottom-right command grid.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum BuildTileKind {
    /// Queue a mobile unit on selected compatible factories / fabricators.
    ProduceUnit(UnitTypeId),
    /// Enter structure placement mode for selected capable builders.
    BuildStructure(UnitTypeId),
    /// Upgrade selected compatible structures to `UnitTypeId`.
    UpgradeTo(UnitTypeId),
    /// Queue a strategic nuclear warhead on silo `UnitId`.
    BuildNuke(UnitId),
    /// Queue an anti-nuke interceptor on launcher / Modular Spider `UnitId`.
    BuildAntiNuke(UnitId),
    /// Enter strategic nuclear launch targeting mode.
    LaunchNuke,
    /// Trigger an activated unit special ability (`AbilityId`).
    UseAbility(AbilityId),
    /// Install a base [`ModularSlotKind`] into empty Modular Spider slot `0..6`.
    ModularInstall(UnitId, u8, ModularSlotKind),
    /// Upgrade an occupied Modular Spider slot `0..6` into a T2 or specialized branch module.
    ModularUpgrade(UnitId, u8, ModularSlotKind),
    /// Reclaim an occupied Modular Spider slot `0..6` for a `50%` credit refund.
    ModularReclaim(UnitId, u8),
    /// Cancel an unfinished Modular Spider slot or the last queued work item on slot `0..6`.
    ModularCancel(UnitId, u8),
    /// Queue an Anti-Nuke interceptor directly on completed Modular Spider slot `0..6`.
    ModularBuildInterceptor(UnitId, u8),
    /// Toggle Anti-Nuke interception on or off directly on completed Modular Spider slot `0..6`.
    ModularToggleAntiNuke(UnitId, u8),
}

/// Human-readable short label, full description, and icon slug for every [`ModularSlotKind`].
#[must_use]
pub fn modular_slot_display_meta(
    kind: ModularSlotKind,
) -> (&'static str, &'static str, Option<&'static str>) {
    match kind {
        ModularSlotKind::Empty => ("Empty", "Empty Mounting Slot", None),
        ModularSlotKind::SmallGun => (
            "Small Gun",
            "Small Gun Turret (Air+Land, 70 dmg, 1000 HP)",
            Some("turret_t1"),
        ),
        ModularSlotKind::SmallGunT2 => (
            "Small Gun T2",
            "Twin Small Gun Turret T2 (Air+Land, rapid fire, 2000 HP)",
            Some("turret_t2"),
        ),
        ModularSlotKind::GunTurret => (
            "Heavy Gun",
            "Heavy Gun Turret (Land, rapid 44 dmg, 2000 HP)",
            Some("turret_t2"),
        ),
        ModularSlotKind::GunTurretT2 => (
            "Gun T2",
            "Rapid Heavy Gun T2 (Land, extreme DPS, 3000 HP)",
            Some("turret_t3"),
        ),
        ModularSlotKind::Artillery => (
            "Artillery",
            "Plasma Artillery Cannon (Long range, 190 dmg, 3000 HP)",
            Some("artillery_turret"),
        ),
        ModularSlotKind::Lightning => (
            "Lightning",
            "Lightning Coil (Instant arc, anti-shield, 2000 HP)",
            Some("lightning_turret"),
        ),
        ModularSlotKind::AaTurret => (
            "AA Turret",
            "Anti-Air Missile Turret (180 dmg, 2000 HP)",
            Some("aa_turret_t1"),
        ),
        ModularSlotKind::AaTurretT2 => (
            "AA T2",
            "Heavy Anti-Air Missile T2 (2x 200 dmg, range 20t, 3000 HP)",
            Some("aa_turret_t2"),
        ),
        ModularSlotKind::AaFlak => (
            "AA Flak",
            "Anti-Air Flak Turret (2x 100 AoE splash, 3000 HP)",
            Some("aa_turret_t2"),
        ),
        ModularSlotKind::Fabricator => (
            "Fabricator",
            "Fabricator Module (+$5/cycle income, 3000 HP)",
            Some("fabricator_t1"),
        ),
        ModularSlotKind::FabricatorT2 => (
            "Fab T2",
            "Fabricator Module T2 (+$10/cycle income, 3000 HP)",
            Some("fabricator_t2"),
        ),
        ModularSlotKind::ShieldGen => (
            "Shield Gen",
            "Shield Generator Module (+30/s parent shield regen, 3000 HP)",
            Some("laser_defense_t1"),
        ),
        ModularSlotKind::LaserDefense => (
            "Laser Def",
            "Laser Defense Module (20 shots, intercepts missiles/shells, 3000 HP)",
            Some("laser_defense_t1"),
        ),
        ModularSlotKind::AntiNuke => (
            "Anti-Nuke",
            "Anti-Nuke Module (Builds $3k interceptors, max 12, 3000 HP)",
            Some("anti_nuke_defense"),
        ),
        ModularSlotKind::Speed => (
            "Speed Mod",
            "Speed Actuator Module (Boosts Spider speed to flat 0.7, 3000 HP)",
            Some("modular_spider"),
        ),
        ModularSlotKind::Blink => (
            "Blink Mod",
            "Blink Teleporter Module (35t range teleport, 30s CD, 3000 HP)",
            Some("modular_spider"),
        ),
    }
}

/// All 11 base installable Modular Spider modules for an empty mounting slot.
pub const MODULAR_BASE_INSTALL_KINDS: [ModularSlotKind; 11] = [
    ModularSlotKind::SmallGun,
    ModularSlotKind::GunTurret,
    ModularSlotKind::Artillery,
    ModularSlotKind::Lightning,
    ModularSlotKind::AaTurret,
    ModularSlotKind::Fabricator,
    ModularSlotKind::ShieldGen,
    ModularSlotKind::LaserDefense,
    ModularSlotKind::AntiNuke,
    ModularSlotKind::Speed,
    ModularSlotKind::Blink,
];

/// Returns valid T2 / specialized branch upgrades available for an occupied [`ModularSlotKind`].
#[must_use]
pub fn modular_slot_upgrades(kind: ModularSlotKind) -> &'static [ModularSlotKind] {
    match kind {
        ModularSlotKind::SmallGun => &[ModularSlotKind::SmallGunT2],
        ModularSlotKind::GunTurret => &[ModularSlotKind::GunTurretT2],
        ModularSlotKind::AaTurret => &[ModularSlotKind::AaTurretT2, ModularSlotKind::AaFlak],
        ModularSlotKind::Fabricator => &[ModularSlotKind::FabricatorT2],
        _ => &[],
    }
}

/// Builds the contextual install/upgrade/reclaim [`BuildGridTile`] list for slot `slot_idx` (`0..6`)
/// on Modular Spider `unit`.
#[must_use]
pub fn collect_modular_slot_tiles(unit: &UnitState, slot_idx: u8) -> Vec<BuildGridTile> {
    collect_modular_slot_tiles_with_rules(unit, slot_idx, true, 6)
}

/// Builds the contextual install/upgrade/reclaim [`BuildGridTile`] list for slot `slot_idx` on
/// Modular Spider `unit`, respecting `max_module_slots`, `nukes_enabled`, and hiding already-installed
/// unique modules (`LaserDefense`, `AntiNuke`, `Blink`) so impossible duplicate installs are never offered.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn collect_modular_slot_tiles_with_rules(
    unit: &UnitState,
    slot_idx: u8,
    nukes_enabled: bool,
    max_module_slots: u8,
) -> Vec<BuildGridTile> {
    collect_modular_slot_tiles_inner(None, unit, slot_idx, nukes_enabled, max_module_slots)
}

/// Collects Modular Spider slot tiles using live `SimWorld` prices (`modular_ability_cost`) and
/// millisecond-clock slot cooldowns (`cooldown_until_ms - sim_clock_ms`) (`[M-6]`).
#[must_use]
pub fn collect_modular_slot_tiles_for_world(
    world: &SimWorld,
    unit: &UnitState,
    slot_idx: u8,
    nukes_enabled: bool,
    max_module_slots: u8,
) -> Vec<BuildGridTile> {
    collect_modular_slot_tiles_inner(Some(world), unit, slot_idx, nukes_enabled, max_module_slots)
}

#[allow(clippy::too_many_lines)]
fn collect_modular_slot_tiles_inner(
    world: Option<&SimWorld>,
    unit: &UnitState,
    slot_idx: u8,
    nukes_enabled: bool,
    max_module_slots: u8,
) -> Vec<BuildGridTile> {
    let max_idx = usize::from(max_module_slots.clamp(1, 6)) - 1;
    let idx = usize::from(slot_idx).min(max_idx);
    let slot_u8 = u8::try_from(idx).unwrap_or(0);
    let slot = unit.modular_slots[idx];
    let work = unit.modular_slot_work[idx];
    let child = &unit.modular_slot_children[idx];
    let slot_cd_secs = world.and_then(|w| {
        let rem_ms = child.cooldown_until_ms.saturating_sub(w.sim_clock_ms());
        #[allow(clippy::cast_precision_loss)]
        (rem_ms > 0).then(|| rem_ms as f32 / 1_000.0)
    });
    let an_spec = MODULAR_SPIDER_ANTI_NUKE_SPEC;
    let queued_interceptors = child
        .work_queue
        .iter()
        .filter(|item| item.kind == rw_sim::ModularSlotQueueKind::BuildInterceptor)
        .count();
    let an_prog = child.work_queue.first().and_then(|head| {
        (head.kind == rw_sim::ModularSlotQueueKind::BuildInterceptor)
            .then_some(f32::from_bits(head.progress_bits).clamp(0.0, 1.0))
    });
    let make_anti_nuke_tile = |cost: i32| {
        let (label, full_name) = if child.anti_nuke_disabled {
            (
                format!("Offline ({})", child.stored_interceptors),
                format!(
                    "Slot {} — Anti-Nuke Offline — Build Interceptor (Stored {}/{})",
                    idx + 1,
                    child.stored_interceptors,
                    an_spec.max_stored
                ),
            )
        } else {
            (
                format!("Anti-Nuke ({})", child.stored_interceptors),
                format!(
                    "Slot {} — Build Anti-Nuke Interceptor (Stored {}/{})",
                    idx + 1,
                    child.stored_interceptors,
                    an_spec.max_stored
                ),
            )
        };
        BuildGridTile {
            kind: BuildTileKind::ModularBuildInterceptor(unit.id, slot_u8),
            label,
            full_name,
            icon_code_name: Some(String::from("anti_nuke_defense")),
            cost,
            hotkey: String::new(),
            queue_count: queued_interceptors,
            cooldown_secs: slot_cd_secs,
            progress: an_prog,
            active: false,
        }
    };
    let make_toggle_an_tile = || {
        let (toggle_label, toggle_full) = if child.anti_nuke_disabled {
            (
                "Enable AN",
                format!("Slot {} — Enable Anti-Nuke Defense (Offline)", idx + 1),
            )
        } else {
            (
                "Disable AN",
                format!("Slot {} — Disable Anti-Nuke Defense", idx + 1),
            )
        };
        BuildGridTile {
            kind: BuildTileKind::ModularToggleAntiNuke(unit.id, slot_u8),
            label: toggle_label.to_owned(),
            full_name: toggle_full,
            icon_code_name: Some(String::from("anti_nuke_defense")),
            cost: 0,
            hotkey: String::new(),
            queue_count: 0,
            cooldown_secs: slot_cd_secs,
            progress: None,
            active: !child.anti_nuke_disabled,
        }
    };

    if let Some(w) = world {
        let nukes_ok = nukes_enabled && w.nukes_allowed() && w.config().nukes_enabled;
        let quotes = w.quote_modular_slot(unit.id, slot_u8);
        let mut tiles = Vec::with_capacity(quotes.len());
        for quote in quotes {
            match quote.action {
                ModularSlotAction::Install(kind) => {
                    if kind == ModularSlotKind::AntiNuke && !nukes_ok {
                        continue;
                    }
                    let (short, desc, icon) = modular_slot_display_meta(kind);
                    tiles.push(BuildGridTile {
                        kind: BuildTileKind::ModularInstall(unit.id, slot_u8, kind),
                        label: short.to_owned(),
                        full_name: format!("Slot {} — Install {desc}", idx + 1),
                        icon_code_name: icon.map(str::to_owned),
                        cost: quote.debit,
                        hotkey: String::new(),
                        queue_count: 0,
                        cooldown_secs: slot_cd_secs,
                        progress: None,
                        active: false,
                    });
                }
                ModularSlotAction::Upgrade(upgr) => {
                    if !child.work_queue.is_empty() {
                        continue;
                    }
                    let (short, desc, icon) = modular_slot_display_meta(upgr);
                    tiles.push(BuildGridTile {
                        kind: BuildTileKind::ModularUpgrade(unit.id, slot_u8, upgr),
                        label: format!("Up: {short}"),
                        full_name: format!("Slot {} — Upgrade to {desc}", idx + 1),
                        icon_code_name: icon.map(str::to_owned),
                        cost: quote.debit,
                        hotkey: String::new(),
                        queue_count: 0,
                        cooldown_secs: slot_cd_secs,
                        progress: None,
                        active: false,
                    });
                }
                ModularSlotAction::BuildInterceptor => {
                    if !nukes_ok {
                        continue;
                    }
                    tiles.push(make_anti_nuke_tile(quote.debit));
                }
                ModularSlotAction::ToggleAntiNuke => {
                    if !nukes_ok {
                        continue;
                    }
                    tiles.push(make_toggle_an_tile());
                }
                ModularSlotAction::Cancel => {
                    let refund = quote.refund;
                    let (label, full_name, cd) = if work.completed {
                        (
                            if refund > 0 {
                                format!("Cancel +${refund}")
                            } else {
                                String::from("Cancel Work")
                            },
                            format!("Slot {} — Cancel Queued Work (refund: +${refund})", idx + 1),
                            None,
                        )
                    } else {
                        (
                            format!("Cancel +${refund}"),
                            format!("Slot {} — Cancel Build (refund: +${refund})", idx + 1),
                            slot_cd_secs,
                        )
                    };
                    tiles.push(BuildGridTile {
                        kind: BuildTileKind::ModularCancel(unit.id, slot_u8),
                        label,
                        full_name,
                        icon_code_name: Some(String::from("modular_spider")),
                        cost: 0,
                        hotkey: String::new(),
                        queue_count: 0,
                        cooldown_secs: cd,
                        progress: None,
                        active: false,
                    });
                }
                ModularSlotAction::Reclaim => {
                    let refund = quote.refund;
                    tiles.push(BuildGridTile {
                        kind: BuildTileKind::ModularReclaim(unit.id, slot_u8),
                        label: format!("Reclaim +${refund}"),
                        full_name: format!(
                            "Slot {} — Reclaim Module (refund: +${refund})",
                            idx + 1
                        ),
                        icon_code_name: Some(String::from("modular_spider")),
                        cost: 0,
                        hotkey: String::new(),
                        queue_count: 0,
                        cooldown_secs: slot_cd_secs,
                        progress: None,
                        active: false,
                    });
                }
                ModularSlotAction::CancelKind(_) => {}
            }
        }
        return tiles;
    }

    let mut tiles = Vec::new();
    if slot.kind == ModularSlotKind::Empty {
        for kind in MODULAR_BASE_INSTALL_KINDS {
            if kind == ModularSlotKind::AntiNuke && !nukes_enabled {
                continue;
            }
            let (short, desc, icon) = modular_slot_display_meta(kind);
            tiles.push(BuildGridTile {
                kind: BuildTileKind::ModularInstall(unit.id, slot_u8, kind),
                label: short.to_owned(),
                full_name: format!("Slot {} — Install {desc}", idx + 1),
                icon_code_name: icon.map(str::to_owned),
                cost: kind.cost(),
                hotkey: String::new(),
                queue_count: 0,
                cooldown_secs: slot_cd_secs,
                progress: None,
                active: false,
            });
        }
    } else if !work.completed {
        let queued_paid = child
            .work_queue
            .iter()
            .fold(0_i32, |acc, item| acc.saturating_add(item.paid_credits));
        let refund = slot
            .kind
            .cancel_refund_for_paid(slot.paid_cost)
            .saturating_add(queued_paid);
        tiles.push(BuildGridTile {
            kind: BuildTileKind::ModularCancel(unit.id, slot_u8),
            label: format!("Cancel +${refund}"),
            full_name: format!("Slot {} — Cancel Build (refund: +${refund})", idx + 1),
            icon_code_name: Some(String::from("modular_spider")),
            cost: 0,
            hotkey: String::new(),
            queue_count: 0,
            cooldown_secs: slot_cd_secs,
            progress: None,
            active: false,
        });
        if child.work_queue.is_empty() {
            for &upgr in modular_slot_upgrades(slot.kind) {
                let (short, desc, icon) = modular_slot_display_meta(upgr);
                tiles.push(BuildGridTile {
                    kind: BuildTileKind::ModularUpgrade(unit.id, slot_u8, upgr),
                    label: format!("Up: {short}"),
                    full_name: format!("Slot {} — Upgrade to {desc}", idx + 1),
                    icon_code_name: icon.map(str::to_owned),
                    cost: upgr.cost(),
                    hotkey: String::new(),
                    queue_count: 0,
                    cooldown_secs: slot_cd_secs,
                    progress: None,
                    active: false,
                });
            }
        }
        if slot.kind == ModularSlotKind::AntiNuke && nukes_enabled {
            tiles.push(make_anti_nuke_tile(an_spec.interceptor_cost));
            tiles.push(make_toggle_an_tile());
        }
    } else {
        if child.work_queue.is_empty() {
            for &upgr in modular_slot_upgrades(slot.kind) {
                let (short, desc, icon) = modular_slot_display_meta(upgr);
                tiles.push(BuildGridTile {
                    kind: BuildTileKind::ModularUpgrade(unit.id, slot_u8, upgr),
                    label: format!("Up: {short}"),
                    full_name: format!("Slot {} — Upgrade to {desc}", idx + 1),
                    icon_code_name: icon.map(str::to_owned),
                    cost: upgr.cost(),
                    hotkey: String::new(),
                    queue_count: 0,
                    cooldown_secs: slot_cd_secs,
                    progress: None,
                    active: false,
                });
            }
        }
        if slot.kind == ModularSlotKind::AntiNuke && nukes_enabled {
            tiles.push(make_anti_nuke_tile(an_spec.interceptor_cost));
            tiles.push(make_toggle_an_tile());
        }
        let refund = modular_slot_reclaim_refund(slot);
        tiles.push(BuildGridTile {
            kind: BuildTileKind::ModularReclaim(unit.id, slot_u8),
            label: format!("Reclaim +${refund}"),
            full_name: format!("Slot {} — Reclaim Module (refund: +${refund})", idx + 1),
            icon_code_name: Some(String::from("modular_spider")),
            cost: 0,
            hotkey: String::new(),
            queue_count: 0,
            cooldown_secs: slot_cd_secs,
            progress: None,
            active: false,
        });
        if let Some(last_cancelable) = child
            .work_queue
            .iter()
            .rev()
            .find(|item| item.kind.is_cancelable())
        {
            let cancel_refund = last_cancelable.paid_credits;
            tiles.push(BuildGridTile {
                kind: BuildTileKind::ModularCancel(unit.id, slot_u8),
                label: if cancel_refund > 0 {
                    format!("Cancel +${cancel_refund}")
                } else {
                    String::from("Cancel Work")
                },
                full_name: format!(
                    "Slot {} — Cancel Queued Work (refund: +${cancel_refund})",
                    idx + 1
                ),
                icon_code_name: Some(String::from("modular_spider")),
                cost: 0,
                hotkey: String::new(),
                queue_count: 0,
                cooldown_secs: None,
                progress: None,
                active: false,
            });
        }
    }
    tiles
}

/// Modular Spider slot reclaim refund (base AA -> `$500`, Fabricator T2 -> `$3500`, others 50%).
#[must_use]
const fn modular_slot_reclaim_refund(slot: rw_sim::ModularSlotState) -> i32 {
    slot.kind.reclaim_refund(slot.paid_cost)
}

#[derive(Default)]
#[allow(clippy::struct_excessive_bools)]
struct PendingModularSlotOps {
    installed: bool,
    cancelled_unfinished: bool,
    queued_upgrade: bool,
    queued_reclaim: bool,
    queued_toggle: bool,
    pending_interceptors_delta: i32,
    pending_cancelable_delta: i32,
}

fn pending_modular_slot_ops(
    runner: &MatchRunner,
    spider: UnitId,
    slot_idx: u8,
    slot_completed: bool,
) -> PendingModularSlotOps {
    let mut ops = PendingModularSlotOps::default();
    for cmd in &runner.pending_commands {
        let action = match cmd {
            SimCommand::ModularSlotAction {
                spider: id,
                slot_index,
                action,
                ..
            }
            | SimCommand::Player {
                command:
                    PlayerCommand::ModularSlotAction {
                        unit: id,
                        slot_index,
                        action,
                    },
                ..
            } if *id == spider && *slot_index == slot_idx => *action,
            _ => continue,
        };
        match action {
            ModularSlotAction::Install(_) => ops.installed = true,
            ModularSlotAction::Upgrade(_) => {
                ops.queued_upgrade = true;
                ops.pending_cancelable_delta += 1;
            }
            ModularSlotAction::BuildInterceptor => {
                ops.pending_interceptors_delta += 1;
                ops.pending_cancelable_delta += 1;
            }
            ModularSlotAction::ToggleAntiNuke => ops.queued_toggle = true,
            ModularSlotAction::Reclaim => {
                if slot_completed {
                    ops.queued_reclaim = true;
                    ops.pending_cancelable_delta += 1;
                } else {
                    ops.cancelled_unfinished = true;
                }
            }
            ModularSlotAction::Cancel => {
                if slot_completed {
                    ops.pending_cancelable_delta -= 1;
                } else {
                    ops.cancelled_unfinished = true;
                }
            }
            ModularSlotAction::CancelKind(rw_types::ModularSlotCancelKind::BuildInterceptor) => {
                ops.pending_interceptors_delta -= 1;
                ops.pending_cancelable_delta -= 1;
            }
            ModularSlotAction::CancelKind(_) => {
                ops.pending_cancelable_delta -= 1;
            }
        }
    }
    ops
}

fn effective_nukes_enabled(runner: &MatchRunner) -> bool {
    runner.nukes_enabled && runner.world.nukes_allowed() && runner.world.config().nukes_enabled
}

/// Computes how many instances (`0..=max_batch`) of a Modular Spider slot action are currently
/// executable against `SimWorld::modular_slot_action_quote` plus same-tick pending commands.
#[allow(clippy::too_many_lines)]
fn modular_slot_action_capacity(
    runner: &MatchRunner,
    spider: UnitId,
    slot_idx: u8,
    action: ModularSlotAction,
    max_batch: u16,
) -> u16 {
    if max_batch == 0 {
        return 0;
    }
    let Some(u) = runner.world.unit(spider) else {
        return 0;
    };
    if !runner.input.can_control_unit(&runner.world, u) || u.under_construction || u.is_embarked() {
        return 0;
    }
    let max_slots = usize::from(runner.world.unit_profile(u.unit_type).max_module_slots).min(6);
    let s_idx = usize::from(slot_idx);
    if max_slots == 0 || s_idx >= max_slots {
        return 0;
    }
    let nukes_ok = effective_nukes_enabled(runner);
    if matches!(
        action,
        ModularSlotAction::Install(ModularSlotKind::AntiNuke) | ModularSlotAction::BuildInterceptor
    ) && !nukes_ok
    {
        return 0;
    }
    let Some(quote) = runner
        .world
        .modular_slot_action_quote(spider, slot_idx, action)
    else {
        return 0;
    };
    let work = u.modular_slot_work[s_idx];
    let child = &u.modular_slot_children[s_idx];
    let on_cooldown = child.cooldown_until_ms > runner.world.sim_clock_ms();
    let world_credits = runner.world.player_credits(u.owner);
    let credit_delta = runner.projected_credit_delta(u.owner);
    let projected_credits = world_credits.saturating_add(credit_delta);
    if projected_credits < quote.debit {
        return 0;
    }
    if !quote.available {
        let unlocked_by_pending_refund = credit_delta > 0
            && quote.debit > 0
            && world_credits < quote.debit
            && projected_credits >= quote.debit
            && !on_cooldown
            && match action {
                ModularSlotAction::Install(_) | ModularSlotAction::Upgrade(_) => {
                    child.work_queue.is_empty()
                }
                ModularSlotAction::BuildInterceptor => {
                    let queued = u16::try_from(
                        child
                            .work_queue
                            .iter()
                            .filter(|i| i.kind == rw_sim::ModularSlotQueueKind::BuildInterceptor)
                            .count(),
                    )
                    .unwrap_or(0);
                    nukes_ok
                        && child.stored_interceptors.saturating_add(queued)
                            < MODULAR_SPIDER_ANTI_NUKE_SPEC.max_stored
                }
                _ => false,
            };
        if !unlocked_by_pending_refund {
            return 0;
        }
    }
    let pending = pending_modular_slot_ops(runner, spider, slot_idx, work.completed);
    if pending.cancelled_unfinished {
        return 0;
    }
    match action {
        ModularSlotAction::Install(_) => u16::from(!pending.installed),
        ModularSlotAction::Upgrade(_) => u16::from(
            !pending.queued_upgrade
                && !pending.queued_reclaim
                && pending.pending_interceptors_delta <= 0,
        ),
        ModularSlotAction::BuildInterceptor => {
            let max_stored = i32::from(MODULAR_SPIDER_ANTI_NUKE_SPEC.max_stored);
            let world_queued = i32::try_from(
                child
                    .work_queue
                    .iter()
                    .filter(|i| i.kind == rw_sim::ModularSlotQueueKind::BuildInterceptor)
                    .count(),
            )
            .unwrap_or(i32::MAX);
            let projected_total = i32::from(child.stored_interceptors)
                .saturating_add(world_queued)
                .saturating_add(pending.pending_interceptors_delta)
                .max(0);
            let room = max_stored.saturating_sub(projected_total).max(0);
            let affordable = if quote.debit > 0 {
                projected_credits.max(0) / quote.debit
            } else {
                room
            };
            u16::try_from(room.min(affordable).min(i32::from(max_batch)).max(0)).unwrap_or(0)
        }
        ModularSlotAction::ToggleAntiNuke => u16::from(!pending.queued_toggle),
        ModularSlotAction::Reclaim => u16::from(!pending.queued_reclaim),
        ModularSlotAction::Cancel => {
            if work.completed {
                let world_cancelable = i32::try_from(
                    child
                        .work_queue
                        .iter()
                        .filter(|i| i.kind.is_cancelable())
                        .count(),
                )
                .unwrap_or(0);
                u16::from(world_cancelable.saturating_add(pending.pending_cancelable_delta) > 0)
            } else {
                1
            }
        }
        ModularSlotAction::CancelKind(_) => 0,
    }
}

/// Computes how many standalone warheads/interceptors (`0..=max_batch`) can be queued right now
/// on `unit_id`, honoring `SimWorld::can_admit_queued_work`, no-nukes policy, cap, and credits.
fn ordnance_queue_capacity(
    runner: &MatchRunner,
    unit_id: UnitId,
    is_anti_nuke: bool,
    max_batch: u16,
) -> u16 {
    if max_batch == 0 || !effective_nukes_enabled(runner) {
        return 0;
    }
    let Some(u) = runner.world.unit(unit_id) else {
        return 0;
    };
    if !runner.input.can_control_unit(&runner.world, u) || !runner.world.can_admit_queued_work(u) {
        return 0;
    }
    let profile = runner.world.unit_profile(u.unit_type);
    let (cost, max_stored, stored, queued) = if is_anti_nuke {
        let Some(spec) = profile.anti_nuke_spec else {
            return 0;
        };
        (
            spec.interceptor_cost.max(0),
            i32::from(spec.max_stored),
            i32::from(u.stored_anti_nukes),
            i32::from(u.anti_nuke_build_queue),
        )
    } else {
        let Some(spec) = profile.nuke_spec else {
            return 0;
        };
        (
            spec.missile_cost.max(0),
            i32::from(spec.max_stored),
            i32::from(u.stored_nukes),
            i32::from(u.nuke_build_queue),
        )
    };
    let mut pending_delta = 0_i32;
    for cmd in &runner.pending_commands {
        match cmd {
            SimCommand::QueueNukeMissile { silo, count, .. }
            | SimCommand::Player {
                command: PlayerCommand::QueueNukeMissile { silo, count },
                ..
            } if !is_anti_nuke && *silo == unit_id => {
                pending_delta = pending_delta.saturating_add(i32::from(*count));
            }
            SimCommand::QueueAntiNuke {
                launcher, count, ..
            }
            | SimCommand::Player {
                command: PlayerCommand::QueueAntiNuke { launcher, count },
                ..
            } if is_anti_nuke && *launcher == unit_id => {
                pending_delta = pending_delta.saturating_add(i32::from(*count));
            }
            SimCommand::Player {
                command: PlayerCommand::CancelWorkAction { factory, action },
                ..
            } if *factory == unit_id
                && ((is_anti_nuke && *action == CancelWorkTarget::BuildAntiNuke)
                    || (!is_anti_nuke && *action == CancelWorkTarget::BuildNuke)) =>
            {
                pending_delta = pending_delta.saturating_sub(1);
            }
            _ => {}
        }
    }
    let projected_occupied = stored
        .saturating_add(queued)
        .saturating_add(pending_delta)
        .max(0);
    let room = max_stored.saturating_sub(projected_occupied).max(0);
    let projected_credits = runner
        .world
        .player_credits(u.owner)
        .saturating_add(runner.projected_credit_delta(u.owner));
    let affordable = if cost > 0 {
        projected_credits.max(0) / cost
    } else {
        room
    };
    u16::try_from(room.min(affordable).min(i32::from(max_batch)).max(0)).unwrap_or(0)
}

/// Filters upgrade commands to selected units that can currently admit `target_type` (non-stacking
/// upgrade check, tech cap, queue capacity, and projected credits).
fn eligible_upgrade_commands(runner: &MatchRunner, target_type: UnitTypeId) -> Vec<SimCommand> {
    let Some(target_proto) = runner.world.registry().unit(target_type) else {
        return Vec::new();
    };
    if runner.world.unit_profile(target_type).tech_level > runner.world.max_tech_level() {
        return Vec::new();
    }
    let cost = target_proto.cost_credits.max(0);
    let mut pending_upgrades: std::collections::BTreeSet<UnitId> =
        std::collections::BTreeSet::new();
    for cmd in &runner.pending_commands {
        match cmd {
            SimCommand::UpgradeStructure { structure, .. }
            | SimCommand::Player {
                command: PlayerCommand::UpgradeStructure { structure, .. },
                ..
            } => {
                pending_upgrades.insert(*structure);
            }
            SimCommand::CancelUpgrade { structure, .. }
            | SimCommand::Player {
                command: PlayerCommand::CancelUpgrade { structure },
                ..
            } => {
                pending_upgrades.remove(structure);
            }
            SimCommand::Player {
                command:
                    PlayerCommand::CancelWorkAction {
                        factory,
                        action: CancelWorkTarget::Upgrade(_),
                    },
                ..
            } => {
                pending_upgrades.remove(factory);
            }
            _ => {}
        }
    }
    let mut owner_budgets: BTreeMap<rw_types::PlayerId, i32> = BTreeMap::new();
    let mut accepted = Vec::new();
    for cmd in runner
        .input
        .issue_upgrade_selected_to(&runner.world, target_type)
    {
        let (SimCommand::UpgradeStructure { structure, .. }
        | SimCommand::Player {
            command: PlayerCommand::UpgradeStructure { structure, .. },
            ..
        }) = cmd
        else {
            continue;
        };
        let Some(u) = runner.world.unit(structure) else {
            continue;
        };
        if u.upgrade.is_some()
            || u.production_queue.iter().any(|item| item.is_upgrade)
            || pending_upgrades.contains(&structure)
            || u.production_queue.len() >= rw_sim::MAX_PRODUCTION_QUEUE
        {
            continue;
        }
        let budget = owner_budgets.entry(u.owner).or_insert_with(|| {
            runner
                .world
                .player_credits(u.owner)
                .saturating_add(runner.projected_credit_delta(u.owner))
        });
        if *budget < cost {
            continue;
        }
        *budget = budget.saturating_sub(cost);
        pending_upgrades.insert(structure);
        accepted.push(cmd);
    }
    accepted
}

/// Executes a single [`BuildTileKind`] action (shared by mouse click and RW `Z..L` slot hotkeys).
#[allow(clippy::too_many_lines)]
pub fn execute_build_tile_action(
    runner: &mut MatchRunner,
    kind: BuildTileKind,
    shift_held: bool,
    ctrl_held: bool,
    audio: &mut SynthAudioEngine,
) -> bool {
    if runner.is_local_read_only() {
        return false;
    }
    let batch_qty: u16 = if ctrl_held {
        10
    } else if shift_held {
        5
    } else {
        1
    };
    match kind {
        BuildTileKind::ProduceUnit(utype) => {
            let cmds = runner.input.queue_factory_production_with_credit_delta(
                &runner.world,
                utype,
                shift_held,
                ctrl_held,
                |owner| runner.projected_credit_delta(owner),
            );
            let accepted: u16 = cmds
                .iter()
                .filter_map(|cmd| match cmd {
                    SimCommand::Player {
                        command: rw_types::PlayerCommand::QueueProduction { count, .. },
                        ..
                    } => Some(*count),
                    _ => None,
                })
                .sum();
            if accepted < batch_qty {
                runner.input.toast = Some(TacticalToast {
                    text: format!(
                        "Production orders {accepted}/{batch_qty}. Check the factory owner's credits, queue and unit cap."
                    ),
                    is_smart_flank: false,
                    ttl_secs: 3.0,
                });
            }
            if accepted == 0 {
                audio.trigger(SfxCue::ErrorAlert);
                return false;
            }
            runner.enqueue_commands(cmds);
            audio.trigger(SfxCue::BuildConfirm);
            true
        }
        BuildTileKind::BuildStructure(stype) => {
            runner.input.mode = CommandMode::BuildPlacement(stype);
            audio.trigger(SfxCue::UiClick);
            true
        }
        BuildTileKind::UpgradeTo(target_type) => {
            let cmds = eligible_upgrade_commands(runner, target_type);
            if !cmds.is_empty() {
                runner.enqueue_commands(cmds);
                audio.trigger(SfxCue::BuildConfirm);
                return true;
            }
            audio.trigger(SfxCue::ErrorAlert);
            false
        }
        BuildTileKind::BuildNuke(silo) => {
            let accepted = ordnance_queue_capacity(runner, silo, false, batch_qty);
            if accepted == 0 {
                audio.trigger(SfxCue::ErrorAlert);
                return false;
            }
            runner.enqueue_command(SimCommand::Player {
                player: runner.input.local_player,
                command: PlayerCommand::QueueNukeMissile {
                    silo,
                    count: accepted,
                },
            });
            audio.trigger(SfxCue::BuildConfirm);
            true
        }
        BuildTileKind::BuildAntiNuke(launcher) => {
            let accepted = ordnance_queue_capacity(runner, launcher, true, batch_qty);
            if accepted == 0 {
                audio.trigger(SfxCue::ErrorAlert);
                return false;
            }
            runner.enqueue_command(SimCommand::Player {
                player: runner.input.local_player,
                command: PlayerCommand::QueueAntiNuke {
                    launcher,
                    count: accepted,
                },
            });
            audio.trigger(SfxCue::BuildConfirm);
            true
        }
        BuildTileKind::LaunchNuke => {
            if effective_nukes_enabled(runner) {
                let has_stored = runner.input.selected.iter().any(|&id| {
                    runner.world.unit(id).is_some_and(|u| {
                        runner.input.can_control_unit(&runner.world, u)
                            && !u.under_construction
                            && u.stored_nukes > 0
                            && runner.world.unit_profile(u.unit_type).nuke_spec.is_some()
                    })
                });
                if has_stored {
                    runner.input.mode = CommandMode::NukeTarget;
                    audio.trigger(SfxCue::NukeWarning);
                    return true;
                }
                runner.input.toast = Some(TacticalToast {
                    text: String::from("No nuclear warheads stored in silo"),
                    is_smart_flank: false,
                    ttl_secs: 2.2,
                });
                audio.trigger(SfxCue::ErrorAlert);
            }
            false
        }
        BuildTileKind::UseAbility(aid) => {
            // P2CU-037: Clamp `selected_modular_slot`, check projected credits & same-tick dedup,
            // and only overwrite `blink_binding` when a targeted Blink transition actually succeeds!
            let binding = runner
                .input
                .primary_selected_unit(&runner.world)
                .and_then(|id| {
                    let unit = runner.world.unit(id)?;
                    let max_slots = runner.world.unit_profile(unit.unit_type).max_module_slots;
                    if runner.world.ability(aid)?.effect_kind() != rw_types::AbilityEffect::Blink
                        || max_slots == 0
                    {
                        return None;
                    }
                    let slot = runner
                        .input
                        .selected_modular_slot
                        .min(max_slots.clamp(1, 6) - 1);
                    Some((id, slot))
                });
            if binding.is_some_and(|(id, slot)| {
                !runner
                    .world
                    .action_availability(id, aid, None, Some(slot))
                    .available()
            }) {
                audio.trigger(SfxCue::ErrorAlert);
                return false;
            }
            // Check projected credit affordability & same-tick dedup for self-cast abilities
            if let Some(ab) = runner.world.ability(aid)
                && ab.energy_cost > 0
                && let Some(pid) = runner.input.primary_selected_unit(&runner.world)
                && let Some(u) = runner.world.unit(pid)
            {
                let proj = runner
                    .world
                    .player_credits(u.owner)
                    .saturating_add(runner.projected_credit_delta(u.owner));
                if proj < ab.energy_cost {
                    audio.trigger(SfxCue::ErrorAlert);
                    return false;
                }
            }
            let prev_mode = runner.input.mode;
            let mut cmds = runner.input.trigger_ability(&runner.world, aid, audio);
            // Dedup self-cast UseAbility against already-pending commands in this tick
            cmds.retain(|cmd| {
                if let SimCommand::Player {
                    command: PlayerCommand::UseAbility { units, ability, .. },
                    ..
                } = cmd
                {
                    let already_pending = runner.pending_commands.iter().any(|p| {
                        matches!(
                            p,
                            SimCommand::Player {
                                command: PlayerCommand::UseAbility {
                                    units: pu,
                                    ability: pa,
                                    ..
                                },
                                ..
                            } if pa == ability && pu == units
                        )
                    });
                    !already_pending
                } else {
                    true
                }
            });
            if !cmds.is_empty() {
                runner.input.blink_binding = None;
                runner.enqueue_commands(cmds);
                return true;
            }
            let targeted_ok = runner.input.mode == CommandMode::AbilityTarget(aid)
                && runner.world.ability(aid).is_some_and(|ab| {
                    runner.input.selected.iter().any(|&id| {
                        runner.world.unit(id).is_some_and(|u| {
                            runner.input.can_control_unit(&runner.world, u)
                                && !u.under_construction
                                && crate::input::RtsInputController::is_ability_available_in_world(
                                    &runner.world,
                                    u,
                                    ab,
                                    None,
                                )
                        })
                    })
                });
            if targeted_ok {
                runner.input.blink_binding = binding;
                return true;
            }
            // Restore mode if transition didn't stick (never clobber existing `blink_binding`!)
            let _ = prev_mode;
            audio.trigger(SfxCue::ErrorAlert);
            false
        }
        BuildTileKind::ModularInstall(spider, slot_idx, kind) => {
            let action = ModularSlotAction::Install(kind);
            if modular_slot_action_capacity(runner, spider, slot_idx, action, 1) == 0 {
                audio.trigger(SfxCue::ErrorAlert);
                return false;
            }
            runner.queue_modular_slot_action(spider, slot_idx, action);
            audio.trigger(SfxCue::BuildConfirm);
            true
        }
        BuildTileKind::ModularUpgrade(spider, slot_idx, kind) => {
            let action = ModularSlotAction::Upgrade(kind);
            if modular_slot_action_capacity(runner, spider, slot_idx, action, 1) == 0 {
                audio.trigger(SfxCue::ErrorAlert);
                return false;
            }
            runner.queue_modular_slot_action(spider, slot_idx, action);
            audio.trigger(SfxCue::BuildConfirm);
            true
        }
        BuildTileKind::ModularReclaim(spider, slot_idx) => {
            let action = ModularSlotAction::Reclaim;
            if modular_slot_action_capacity(runner, spider, slot_idx, action, 1) == 0 {
                audio.trigger(SfxCue::ErrorAlert);
                return false;
            }
            runner.queue_modular_slot_action(spider, slot_idx, action);
            audio.trigger(SfxCue::UiClick);
            true
        }
        BuildTileKind::ModularCancel(spider, slot_idx) => {
            let action = ModularSlotAction::Cancel;
            if modular_slot_action_capacity(runner, spider, slot_idx, action, 1) == 0 {
                audio.trigger(SfxCue::ErrorAlert);
                return false;
            }
            runner.queue_modular_slot_action(spider, slot_idx, action);
            audio.trigger(SfxCue::UiClick);
            true
        }
        BuildTileKind::ModularBuildInterceptor(spider, slot_idx) => {
            let action = ModularSlotAction::BuildInterceptor;
            let accepted =
                modular_slot_action_capacity(runner, spider, slot_idx, action, batch_qty);
            if accepted == 0 {
                audio.trigger(SfxCue::ErrorAlert);
                return false;
            }
            for _ in 0..accepted {
                runner.queue_modular_slot_action(spider, slot_idx, action);
            }
            audio.trigger(SfxCue::BuildConfirm);
            true
        }
        BuildTileKind::ModularToggleAntiNuke(spider, slot_idx) => {
            let action = ModularSlotAction::ToggleAntiNuke;
            if modular_slot_action_capacity(runner, spider, slot_idx, action, 1) == 0 {
                audio.trigger(SfxCue::ErrorAlert);
                return false;
            }
            runner.queue_modular_slot_action(spider, slot_idx, action);
            audio.trigger(SfxCue::UiClick);
            true
        }
    }
}

/// Triggers the `slot_index`-th (`0..10`) visible tile on the active Right-Sidebar command card
/// page (`Z, X, C, V, B, N, M, J, K, L` command-card slot hotkeys).
pub fn trigger_command_slot(
    runner: &mut MatchRunner,
    slot_index: usize,
    shift_held: bool,
    ctrl_held: bool,
    audio: &mut SynthAudioEngine,
) -> bool {
    if runner.is_local_read_only() || runner.input.selected.is_empty() {
        return false;
    }
    let selected: Vec<UnitId> = runner.input.selected.iter().copied().collect();
    let grid_ctx = collect_context_build_grid(runner, &selected);
    let key = grid_ctx.focus_unit_type.map(|ty| (ty, grid_ctx.active_tab));
    if runner.input.last_build_grid_key != key {
        runner.input.last_build_grid_key = key;
        runner.input.build_grid_page = 0;
    }
    let total_pages = grid_ctx.tiles.len().div_ceil(GRID_PAGE_SIZE).max(1);
    let page = runner.input.build_grid_page.min(total_pages - 1);
    runner.input.build_grid_page = page;
    let page_start = page * GRID_PAGE_SIZE;
    let page_end = (page_start + GRID_PAGE_SIZE).min(grid_ctx.tiles.len());
    let Some(tile) = grid_ctx.tiles[page_start..page_end].get(slot_index) else {
        return false;
    };
    execute_build_tile_action(runner, tile.kind, shift_held, ctrl_held, audio)
}

/// Single tile in the context-sensitive build/production/upgrade/ability grid.
#[derive(Clone, Debug)]
pub struct BuildGridTile {
    /// Semantic action triggered by clicking this tile.
    pub kind: BuildTileKind,
    /// Compact short label rendered inside the tile.
    pub label: String,
    /// Full human-readable display name shown in hover tooltips.
    pub full_name: String,
    /// Optional unit `code_name` used to render a cached sprite thumbnail inside the tile.
    pub icon_code_name: Option<String>,
    /// Credit or energy cost (`0` if free).
    pub cost: i32,
    /// Bound shortcut badge (never displays conflicting `1..8` control-group digits).
    pub hotkey: String,
    /// Currently queued production/ordnance count across selected units.
    pub queue_count: usize,
    /// Remaining ability cooldown in seconds (`Some` while on cooldown).
    pub cooldown_secs: Option<f32>,
    /// Active build/production/upgrade progress fraction (`0.0..=1.0`), if running.
    pub progress: Option<f32>,
    /// Whether this tile's command mode or upgrade is currently active.
    pub active: bool,
}

/// Complete uncapped context-sensitive command-card tile collection plus tab metadata.
#[derive(Clone, Debug)]
pub struct ContextBuildGrid {
    /// All reachable tiles for the active tab (paginated cleanly at [`GRID_PAGE_SIZE`] per page).
    pub tiles: Vec<BuildGridTile>,
    /// `true` for dual build+produce units (`combat_engineer`, `mech_engineer`, `nautilus`,
    /// `carrier`, `modular_spider`) that expose both `BUILD` and `PROD` tabs.
    pub is_dual: bool,
    /// Number of reachable structure build tiles on the `BUILD` tab.
    pub build_count: usize,
    /// Number of reachable unit production tiles on the `PROD` tab.
    pub produce_count: usize,
    /// Number of reachable special ability / module installer tiles on the `ABIL` tab.
    pub ability_count: usize,
    /// Active tab currently driving [`Self::tiles`].
    pub active_tab: BuildGridTab,
    /// Focused unit prototype ID (used to reset pagination cleanly when selection changes).
    pub focus_unit_type: Option<UnitTypeId>,
}

fn is_nuke_structure(runner: &MatchRunner, utype: UnitTypeId) -> bool {
    let p = runner.world.unit_profile(utype);
    p.is_structure && (p.nuke_spec.is_some() || p.anti_nuke_spec.is_some())
}

/// Labels follow the resolved effect, including when a pack replaces a stock action.
#[allow(clippy::too_many_lines)]
fn ability_display_meta(
    ability: &rw_types::AbilityProto,
) -> (String, String, Option<&'static str>) {
    match ability_effect(ability) {
        "script" => {
            let label = format_code_name_pretty(&ability.code_name);
            (label.clone(), label, None)
        }
        "bug_bee_explode" => (
            String::from("Explode"),
            String::from("Explode after 1 second, damaging nearby ground enemies"),
            None,
        ),
        "shield_boost" => (
            String::from("Overcharge"),
            String::from("Overcharge Shield"),
            None,
        ),
        "afterburner" => (
            String::from("Afterburn"),
            String::from("Afterburner Boost"),
            None,
        ),
        "cancel_afterburner" => (
            String::from("Cancel Boost"),
            String::from("Cancel Active Afterburner Boost"),
            None,
        ),
        "install_blink" => (
            String::from("Install Blink"),
            String::from("Install Blink Teleporter Upgrade"),
            Some("support_hovertank"),
        ),
        "blink" => (
            String::from("Blink"),
            String::from("Blink Teleport"),
            Some("support_hovertank"),
        ),
        "transform" => (
            String::from("Fly"),
            String::from("Transform Between Land & Air Mode"),
            Some("flying_mech"),
        ),
        "deploy_toggle" => (
            String::from("Deploy"),
            String::from("Deploy / Fortify"),
            None,
        ),
        "emp" => (
            String::from("EMP Pulse"),
            String::from("EMP Pulse (Targeted)"),
            None,
        ),
        "submerge_toggle" => (
            String::from("Submerge"),
            String::from("Submerge / Surface"),
            None,
        ),
        "revert" => (
            String::from("Revert T3"),
            String::from("Revert Extractor to T3"),
            Some("extractor_t3"),
        ),
        "area_heal" => (
            String::from("Area Heal"),
            format!("Heal nearby allies by {} HP", ability.parameters().amount),
            None,
        ),
        "spawn_pods" => (
            String::from("Scout Bot"),
            String::from("Launch Recon Scout Bot"),
            Some("scout"),
        ),
        "launch_nuke" => (
            String::from("Launch Nuke"),
            String::from("Launch Nuclear Warhead"),
            Some("nuke_launcher"),
        ),
        "modular_install_fabricator" => (
            String::from("Fabricator"),
            String::from("Install Fabricator Module (+income/s)"),
            Some("fabricator_t1"),
        ),
        "modular_install_turret" => (
            String::from("Turret Mod"),
            String::from("Install Ground Turret Module"),
            Some("turret_t1"),
        ),
        "modular_install_aa_turret" | "modular_install_aa" => (
            String::from("Anti-Air"),
            String::from("Install Anti-Air Turret Module"),
            Some("aa_turret_t1"),
        ),
        "modular_install_laser_defense" | "modular_install_laser" => (
            String::from("Laser Def"),
            String::from("Install Laser Defense Module"),
            Some("laser_defense_t1"),
        ),
        "modular_install_anti_nuke" => (
            String::from("Anti-Nuke"),
            String::from("Install Anti-Nuke Module"),
            Some("anti_nuke_defense"),
        ),
        "modular_install_blink" => (
            String::from("Blink Mod"),
            String::from("Install Blink Teleport Module"),
            Some("modular_spider"),
        ),
        "modular_install_speed" => (
            String::from("Speed Mod"),
            String::from("Install Speed Servo Module"),
            Some("modular_spider"),
        ),
        other => {
            let pretty = other
                .split('_')
                .filter(|s| !s.is_empty())
                .map(|w| {
                    let mut chars = w.chars();
                    match chars.next() {
                        Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                        None => String::new(),
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");
            let short = if pretty.chars().count() <= 11 {
                pretty.clone()
            } else {
                let mut s: String = pretty.chars().take(10).collect();
                s.push('.');
                s
            };
            (short, pretty, None)
        }
    }
}

/// Returns unit-state-aware `(short_label, full_tooltip, icon_code_name)` for an ability
/// (`deploy_toggle` -> `"Undeploy"`/`"Deploy"`, `transform` -> `"Land"`/`"Fly"`,
/// `submerge_toggle` -> `"Surface"`/`"Submerge"`).
#[must_use]
fn ability_display_meta_for_unit(
    ability: &rw_types::AbilityProto,
    unit: &UnitState,
) -> (String, String, Option<&'static str>) {
    match ability_effect(ability) {
        "deploy_toggle" => {
            if unit.is_deployed {
                (
                    String::from("Undeploy"),
                    String::from("Undeploy / Pack Up"),
                    None,
                )
            } else {
                (
                    String::from("Deploy"),
                    String::from("Deploy / Fortify"),
                    None,
                )
            }
        }
        "transform" => {
            if unit.move_domain == MoveDomain::Air {
                (
                    String::from("Land"),
                    String::from("Land on Ground"),
                    Some("flying_mech"),
                )
            } else {
                (
                    String::from("Fly"),
                    String::from("Take Off (Air Mode)"),
                    Some("flying_mech"),
                )
            }
        }
        "submerge_toggle" => {
            if unit.is_submerged {
                (
                    String::from("Surface"),
                    String::from("Surface Vessel"),
                    None,
                )
            } else {
                (
                    String::from("Submerge"),
                    String::from("Submerge Vessel"),
                    None,
                )
            }
        }
        _ => ability_display_meta(ability),
    }
}

/// Converts a raw `mod:snake_case_name` identifier into clean Title Case for UI display.
fn format_code_name_pretty(code_name: &str) -> String {
    let tail = code_name.rsplit_once(':').map_or(code_name, |(_, t)| t);
    tail.split('_')
        .filter(|s| !s.is_empty())
        .map(|w| match w {
            "aa" => String::from("AA"),
            "emp" => String::from("EMP"),
            "t1" => String::from("T1"),
            "t2" => String::from("T2"),
            "t3" => String::from("T3"),
            "t4" => String::from("T4"),
            "cc" => String::from("CC"),
            "sam" => String::from("SAM"),
            "dps" => String::from("DPS"),
            _ => {
                let mut chars = w.chars();
                match chars.next() {
                    Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                    None => String::new(),
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Collects ALL context-sensitive build/production/upgrade/ordnance/ability grid tiles
/// for the active focused subgroup (`Tab` / `Shift+Tab` switches seamlessly across units),
/// supporting dual build+produce units + abilities via `BUILD | PROD | ABIL` tabs and zero silent truncation.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn collect_context_build_grid(runner: &MatchRunner, selected: &[UnitId]) -> ContextBuildGrid {
    let empty = ContextBuildGrid {
        tiles: Vec::new(),
        is_dual: false,
        build_count: 0,
        produce_count: 0,
        ability_count: 0,
        active_tab: runner.input.build_grid_tab,
        focus_unit_type: None,
    };
    let Some(first_id) = runner.input.primary_selected_unit(&runner.world) else {
        return empty;
    };
    let Some(primary) = runner.world.unit(first_id) else {
        return empty;
    };
    let reg = runner.world.registry();
    let primary_prof = runner.world.unit_profile(primary.unit_type);
    let primary_proto = reg.unit(primary.unit_type);
    let kb = &runner.input.keybinds;
    let can_queue_work = runner.world.can_admit_queued_work(primary);
    let is_completed = !primary.under_construction && !primary.is_embarked();
    let nukes_ok = effective_nukes_enabled(runner);

    // Collect activated abilities + Modular Spider slot actions / anti-nuke launcher tiles
    // WITHOUT early-returning on Modular Spider so its Build (`MODULAR_SPIDER_STRUCTURES`) and
    // Units (9 producible units) tabs remain 100% reachable alongside its Abilities/Modules tab!
    let mut ability_tiles: Vec<BuildGridTile> = Vec::new();
    if primary_prof.max_module_slots > 0 {
        if is_completed {
            let max_slots = usize::from(primary_prof.max_module_slots).min(6);
            let sel_slot = runner
                .input
                .selected_modular_slot
                .min(u8::try_from(max_slots.saturating_sub(1)).unwrap_or(0));
            ability_tiles.extend(collect_modular_slot_tiles_for_world(
                &runner.world,
                primary,
                sel_slot,
                nukes_ok,
                primary_prof.max_module_slots,
            ));
            if primary.modular_slots[usize::from(sel_slot)].kind == ModularSlotKind::Blink
                && let Some(proto) = primary_proto
            {
                for &aid in &proto.abilities {
                    let Some(ab) = reg.ability(aid) else {
                        continue;
                    };
                    if ab.effect_kind() == rw_types::AbilityEffect::Blink {
                        let sel_queued = runner
                            .world
                            .modular_slot_has_queued_blink(primary.id, sel_slot);
                        let queued_count = usize::from(sel_queued);
                        let cd_ms = runner
                            .world
                            .modular_slot_blink_cooldown_ms(primary.id, sel_slot);
                        #[allow(clippy::cast_precision_loss)]
                        let cooldown_secs = (cd_ms > 0).then(|| cd_ms as f32 / 1_000.0);
                        let installing_blink =
                            !primary.modular_slot_work[usize::from(sel_slot)].completed;
                        let label = if sel_queued {
                            String::from("Blink (Q)")
                        } else {
                            String::from("Blink")
                        };
                        let full_name = if sel_queued {
                            format!(
                                "Slot {} — Modular Spider Blink (Queued — fires on completion)",
                                usize::from(sel_slot) + 1
                            )
                        } else if installing_blink {
                            format!(
                                "Slot {} — Modular Spider Blink (Queue while installing)",
                                usize::from(sel_slot) + 1
                            )
                        } else {
                            String::from("Modular Spider Blink Teleport")
                        };
                        ability_tiles.push(BuildGridTile {
                            kind: BuildTileKind::UseAbility(aid),
                            label,
                            full_name,
                            icon_code_name: Some(String::from("modular_spider")),
                            cost: ab.energy_cost,
                            hotkey: kb.badge_text(KeyAction::UseAbility1),
                            queue_count: queued_count,
                            cooldown_secs,
                            progress: None,
                            active: runner.input.mode == CommandMode::AbilityTarget(aid),
                        });
                    }
                }
            }
        }
    } else {
        let active_anti_nuke_spec = primary_prof.anti_nuke_spec;
        if let Some(an_spec) = active_anti_nuke_spec
            && can_queue_work
            && nukes_ok
        {
            #[allow(clippy::cast_precision_loss)]
            let an_prog = if primary.anti_nuke_build_queue > 0 && an_spec.build_ticks > 0 {
                Some(
                    (primary.anti_nuke_build_progress as f32 / an_spec.build_ticks as f32)
                        .clamp(0.0, 1.0),
                )
            } else {
                None
            };
            ability_tiles.push(BuildGridTile {
                kind: BuildTileKind::BuildAntiNuke(primary.id),
                label: format!("Anti-Nuke ({})", primary.stored_anti_nukes),
                full_name: format!(
                    "Build Anti-Nuke Interceptor (Stored {}/{})",
                    primary.stored_anti_nukes, an_spec.max_stored
                ),
                icon_code_name: primary_proto.map(|p| p.code_name.clone()),
                cost: an_spec.interceptor_cost,
                hotkey: String::new(),
                queue_count: usize::from(primary.anti_nuke_build_queue),
                cooldown_secs: None,
                progress: an_prog,
                active: false,
            });
        }
        if is_completed && let Some(proto) = primary_proto {
            let mut active_slot = 0_usize;
            for (ab_idx, ab) in
                crate::input::RtsInputController::card_abilities(&runner.world, primary)
            {
                let aid = ab.id;
                let tail = ability_effect(ab);
                let (label, mut full_name, icon_opt) = ability_display_meta_for_unit(ab, primary);
                if let rw_sim::ActionAvailability::Locked(reason) = runner
                    .world
                    .action_availability(primary.id, aid, None, None)
                {
                    full_name.push_str(" — ");
                    full_name.push_str(reason);
                }
                let cd_ticks = primary.ability_cooldowns.get(ab_idx).copied().unwrap_or(0);
                #[allow(clippy::cast_precision_loss)]
                let cooldown_secs = (cd_ticks > 0).then(|| cd_ticks as f32 / SIM_TICK_HZ as f32);
                let is_active_hotkey =
                    crate::input::RtsInputController::is_active_combat_ability_code(tail);
                let hotkey = if is_active_hotkey {
                    let hk = match active_slot {
                        0 => kb.badge_text(KeyAction::UseAbility1),
                        1 => kb.badge_text(KeyAction::UseAbility2),
                        _ => String::new(),
                    };
                    active_slot += 1;
                    hk
                } else {
                    String::new()
                };
                ability_tiles.push(BuildGridTile {
                    kind: BuildTileKind::UseAbility(aid),
                    label,
                    full_name,
                    icon_code_name: icon_opt
                        .map(str::to_owned)
                        .or_else(|| Some(proto.code_name.clone())),
                    cost: ab.energy_cost,
                    hotkey,
                    queue_count: 0,
                    cooldown_secs,
                    progress: None,
                    active: runner.input.mode == CommandMode::AbilityTarget(aid),
                });
            }
        }
    }

    // 1. Nuke Silo selected (respects `nukes_ok` and `can_admit_queued_work`!)
    if primary_prof.nuke_spec.is_some() {
        if !nukes_ok || !can_queue_work {
            return ContextBuildGrid {
                focus_unit_type: Some(primary.unit_type),
                ..empty
            };
        }
        let nuke_cost = primary_prof.nuke_spec.map_or(11_000, |s| s.missile_cost);
        let max_stored = primary_prof.nuke_spec.map_or(4, |s| s.max_stored);
        #[allow(clippy::cast_precision_loss)]
        let nuke_prog = primary_prof.nuke_spec.and_then(|s| {
            if primary.nuke_build_queue > 0 && s.build_ticks > 0 {
                Some((primary.nuke_build_progress as f32 / s.build_ticks as f32).clamp(0.0, 1.0))
            } else {
                None
            }
        });
        let silo_code = primary_proto.map(|p| p.code_name.clone());
        let mut tiles = vec![BuildGridTile {
            kind: BuildTileKind::BuildNuke(primary.id),
            label: String::from("Build Nuke"),
            full_name: format!(
                "Build Nuclear Warhead (Stored {}/{max_stored})",
                primary.stored_nukes
            ),
            icon_code_name: silo_code.clone(),
            cost: nuke_cost,
            hotkey: String::new(),
            queue_count: usize::from(primary.nuke_build_queue),
            cooldown_secs: None,
            progress: nuke_prog,
            active: false,
        }];
        if is_completed {
            tiles.push(BuildGridTile {
                kind: BuildTileKind::LaunchNuke,
                label: format!("Launch ({}/{max_stored})", primary.stored_nukes),
                full_name: String::from("Launch Nuclear Missile"),
                icon_code_name: silo_code,
                cost: 0,
                hotkey: kb.badge_text(KeyAction::LaunchNuke),
                queue_count: usize::from(primary.stored_nukes),
                cooldown_secs: None,
                progress: None,
                active: runner.input.mode == CommandMode::NukeTarget,
            });
        }
        return ContextBuildGrid {
            tiles,
            is_dual: false,
            build_count: 0,
            produce_count: 0,
            ability_count: 0,
            active_tab: BuildGridTab::Produce,
            focus_unit_type: Some(primary.unit_type),
        };
    }

    // 2. Inspect BOTH build & production capabilities (supports dual units like combat_engineer,
    // mech_engineer, nautilus, carrier, modular_spider!).
    // P2CU-034: Enforce `sandbox_only` and `starter_unit_only` filters so Experimental Factory
    // never exposes unbuildable `Modular Spider`/`Support Hovertank` outside Sandbox/Experimental Wars!
    let is_sandbox = runner.world.is_sandbox();
    let allow_starters = runner.world.can_produce_starter_units();
    let collect_placeable_structures =
        |producer_type: UnitTypeId, prof: &rw_sim::UnitSimProfile| {
            let mut list = Vec::new();
            for &st in prof
                .can_build
                .iter()
                .chain(prof.can_force_nano_build.iter())
            {
                let t_prof = runner.world.unit_profile(st);
                if !list.contains(&st)
                    && t_prof.is_structure
                    && (!t_prof.sandbox_only || is_sandbox)
                    && (!t_prof.starter_unit_only || allow_starters)
                    && runner.world.build_action(producer_type, st)
                        == Some(rw_sim::work::BuildAction::Place)
                    && (nukes_ok || !is_nuke_structure(runner, st))
                {
                    list.push(st);
                }
            }
            list
        };
    let collect_mobile_units =
        |producer_type: UnitTypeId, prof: &rw_sim::UnitSimProfile, allow_place: bool| {
            let mut list = Vec::new();
            for &ut in prof
                .can_produce
                .iter()
                .chain(prof.can_force_nano_build.iter())
                .chain(prof.can_build.iter())
            {
                let t_prof = runner.world.unit_profile(ut);
                let action = runner.world.build_action(producer_type, ut);
                let action_ok = action == Some(rw_sim::work::BuildAction::Produce)
                    || (allow_place && action.is_some());
                if !list.contains(&ut)
                    && !t_prof.is_structure
                    && (!t_prof.sandbox_only || is_sandbox)
                    && (!t_prof.starter_unit_only || allow_starters)
                    && action_ok
                    && (nukes_ok || !is_nuke_structure(runner, ut))
                {
                    list.push(ut);
                }
            }
            list
        };
    let primary_build_list: Vec<UnitTypeId> = if is_completed {
        collect_placeable_structures(primary.unit_type, primary_prof)
    } else {
        Vec::new()
    };
    let primary_produce_list: Vec<UnitTypeId> = if can_queue_work {
        collect_mobile_units(primary.unit_type, primary_prof, is_completed)
    } else {
        Vec::new()
    };
    let primary_is_producer = !primary_produce_list.is_empty();
    let primary_is_builder = !primary_build_list.is_empty();

    // Mixed selection with non-builder/non-producer primary: find actual selected builder's profile!
    let fallback_builder = if !primary_is_builder
        && !primary_is_producer
        && runner.input.active_subgroup_type.is_none()
    {
        selected
            .iter()
            .filter_map(|id| runner.world.unit(*id))
            .filter(|u| !u.under_construction && !u.is_embarked())
            .find_map(|u| {
                let p = runner.world.unit_profile(u.unit_type);
                let list = collect_placeable_structures(u.unit_type, p);
                (!list.is_empty()).then_some(list)
            })
    } else {
        None
    };

    let build_candidates: Vec<UnitTypeId> = if primary_is_builder {
        primary_build_list
    } else {
        fallback_builder.unwrap_or_default()
    };

    let produce_candidates: Vec<UnitTypeId> = if primary_is_producer {
        primary_produce_list
    } else {
        Vec::new()
    };

    let build_count = build_candidates.len();
    let produce_count = produce_candidates.len();
    let ability_count = ability_tiles.len();
    let is_dual = build_count > 0 && produce_count > 0;
    let active_tab = match runner.input.build_grid_tab {
        BuildGridTab::Abilities if ability_count > 0 => BuildGridTab::Abilities,
        BuildGridTab::Produce if produce_count > 0 => BuildGridTab::Produce,
        _ if build_count > 0 => BuildGridTab::Build,
        _ if produce_count > 0 => BuildGridTab::Produce,
        _ if ability_count > 0 => BuildGridTab::Abilities,
        _ => BuildGridTab::Build,
    };

    if active_tab == BuildGridTab::Abilities && ability_count > 0 {
        let mut tiles = ability_tiles;
        // Include upgrades alongside abilities on structures like Extractor T3 or Anti-Nuke
        if build_count == 0 && produce_count == 0 && can_queue_work {
            for &target in &primary_prof.upgrade_to {
                if runner.world.unit_profile(target).tech_level > runner.world.max_tech_level() {
                    continue;
                }
                if let Some(proto) = reg.unit(target) {
                    #[allow(clippy::cast_precision_loss)]
                    let prog = primary.upgrade.and_then(|u| {
                        if u.target_type == target && u.total_ticks > 0 {
                            Some((u.progress_ticks as f32 / u.total_ticks as f32).clamp(0.0, 1.0))
                        } else {
                            None
                        }
                    });
                    let queued_upg = primary.upgrade.is_some_and(|u| u.target_type == target);
                    tiles.push(BuildGridTile {
                        kind: BuildTileKind::UpgradeTo(target),
                        label: readable_tile_name(&proto.display_name, true),
                        full_name: format!("Upgrade to {}", proto.display_name),
                        icon_code_name: Some(proto.code_name.clone()),
                        cost: proto.cost_credits,
                        hotkey: kb.badge_text(KeyAction::Upgrade),
                        queue_count: usize::from(queued_upg),
                        cooldown_secs: None,
                        progress: prog,
                        active: queued_upg,
                    });
                }
            }
        }
        return ContextBuildGrid {
            tiles,
            is_dual,
            build_count,
            produce_count,
            ability_count,
            active_tab,
            focus_unit_type: Some(primary.unit_type),
        };
    }

    if active_tab == BuildGridTab::Build && build_count > 0 {
        let build_badge = kb.badge_text(KeyAction::OpenBuildMenu);
        let mut tiles: Vec<BuildGridTile> = build_candidates
            .into_iter()
            .enumerate()
            .filter_map(|(idx, stype)| {
                let proto = reg.unit(stype)?;
                Some(BuildGridTile {
                    kind: BuildTileKind::BuildStructure(stype),
                    label: readable_tile_name(&proto.display_name, false),
                    full_name: proto.display_name.clone(),
                    icon_code_name: Some(proto.code_name.clone()),
                    cost: runner.world.unit_profile(stype).cumulative_cost,
                    hotkey: if idx == 0 {
                        build_badge.clone()
                    } else {
                        String::new()
                    },
                    queue_count: 0,
                    cooldown_secs: None,
                    progress: None,
                    active: runner.input.mode == CommandMode::BuildPlacement(stype),
                })
            })
            .collect();
        // P2CU-093: Include upgrades on build-only upgradable units when `produce_count == 0`!
        if produce_count == 0 && can_queue_work {
            for &target in &primary_prof.upgrade_to {
                if runner.world.unit_profile(target).tech_level > runner.world.max_tech_level() {
                    continue;
                }
                if let Some(proto) = reg.unit(target) {
                    let (q_cnt, prog) = selected
                        .iter()
                        .filter_map(|&sid| runner.world.unit(sid))
                        .fold((0_usize, None::<f32>), |(cnt, best), u| {
                            if let Some(upg) = u.upgrade
                                && upg.target_type == target
                            {
                                #[allow(clippy::cast_precision_loss)]
                                let f = if upg.total_ticks > 0 {
                                    Some(
                                        (upg.progress_ticks as f32 / upg.total_ticks as f32)
                                            .clamp(0.0, 1.0),
                                    )
                                } else {
                                    None
                                };
                                (cnt + 1, best.map_or(f, |b| f.map(|v| b.max(v)).or(Some(b))))
                            } else {
                                (cnt, best)
                            }
                        });
                    tiles.push(BuildGridTile {
                        kind: BuildTileKind::UpgradeTo(target),
                        label: readable_tile_name(&proto.display_name, true),
                        full_name: format!("Upgrade to {}", proto.display_name),
                        icon_code_name: Some(proto.code_name.clone()),
                        cost: proto.cost_credits,
                        hotkey: kb.badge_text(KeyAction::Upgrade),
                        queue_count: q_cnt,
                        cooldown_secs: None,
                        progress: prog,
                        active: q_cnt > 0,
                    });
                }
            }
        }
        return ContextBuildGrid {
            tiles,
            is_dual,
            build_count,
            produce_count,
            ability_count,
            active_tab,
            focus_unit_type: Some(primary.unit_type),
        };
    }

    if produce_count > 0 {
        // Aggregate queued counts & front progress across all selected compatible factories
        let mut queue_counts: BTreeMap<UnitTypeId, usize> = BTreeMap::new();
        let mut active_progress: BTreeMap<UnitTypeId, f32> = BTreeMap::new();
        for &sid in selected {
            if let Some(u) = runner.world.unit(sid) {
                for (idx, item) in u.production_queue.iter().enumerate() {
                    *queue_counts.entry(item.unit_type).or_insert(0) += 1;
                    if idx == 0 && item.total_ticks > 0 {
                        #[allow(clippy::cast_precision_loss)]
                        let frac =
                            (item.progress_ticks as f32 / item.total_ticks as f32).clamp(0.0, 1.0);
                        active_progress
                            .entry(item.unit_type)
                            .and_modify(|p| *p = p.max(frac))
                            .or_insert(frac);
                    }
                }
            }
        }

        let mut tiles =
            Vec::with_capacity(produce_candidates.len() + primary_prof.upgrade_to.len());
        for utype in produce_candidates {
            let Some(proto) = reg.unit(utype) else {
                continue;
            };
            let is_place = runner.world.build_action(primary.unit_type, utype)
                == Some(rw_sim::work::BuildAction::Place);
            tiles.push(BuildGridTile {
                kind: if is_place {
                    BuildTileKind::BuildStructure(utype)
                } else {
                    BuildTileKind::ProduceUnit(utype)
                },
                label: readable_tile_name(&proto.display_name, false),
                full_name: proto.display_name.clone(),
                icon_code_name: Some(proto.code_name.clone()),
                cost: proto.cost_credits,
                hotkey: String::new(),
                queue_count: queue_counts.get(&utype).copied().unwrap_or(0),
                cooldown_secs: None,
                progress: active_progress.get(&utype).copied(),
                active: is_place && runner.input.mode == CommandMode::BuildPlacement(utype),
            });
        }
        // Always include factory upgrade tile(s) (e.g. T1 -> T2) without dropping any producible unit!
        for &upgr_target in &primary_prof.upgrade_to {
            if runner.world.unit_profile(upgr_target).tech_level > runner.world.max_tech_level() {
                continue;
            }
            let Some(proto) = reg.unit(upgr_target) else {
                continue;
            };
            #[allow(clippy::cast_precision_loss)]
            let prog = primary.upgrade.and_then(|u| {
                if u.target_type == upgr_target && u.total_ticks > 0 {
                    Some((u.progress_ticks as f32 / u.total_ticks as f32).clamp(0.0, 1.0))
                } else {
                    None
                }
            });
            let queued_upg = primary
                .upgrade
                .is_some_and(|u| u.target_type == upgr_target);
            tiles.push(BuildGridTile {
                kind: BuildTileKind::UpgradeTo(upgr_target),
                label: readable_tile_name(&proto.display_name, true),
                full_name: format!("Upgrade to {}", proto.display_name),
                icon_code_name: Some(proto.code_name.clone()),
                cost: proto.cost_credits,
                hotkey: kb.badge_text(KeyAction::Upgrade),
                queue_count: usize::from(queued_upg),
                cooldown_secs: None,
                progress: prog,
                active: queued_upg,
            });
        }
        return ContextBuildGrid {
            tiles,
            is_dual,
            build_count,
            produce_count,
            ability_count,
            active_tab,
            focus_unit_type: Some(primary.unit_type),
        };
    }

    // 4. Upgradeable structure (Extractor, Turret, etc.) -> Upgrade tile(s)
    if can_queue_work && !primary_prof.upgrade_to.is_empty() {
        let tiles = primary_prof
            .upgrade_to
            .iter()
            .copied()
            .filter(|&target| {
                runner.world.unit_profile(target).tech_level <= runner.world.max_tech_level()
            })
            .filter_map(|target| {
                let proto = reg.unit(target)?;
                #[allow(clippy::cast_precision_loss)]
                let prog = primary.upgrade.and_then(|u| {
                    if u.target_type == target && u.total_ticks > 0 {
                        Some((u.progress_ticks as f32 / u.total_ticks as f32).clamp(0.0, 1.0))
                    } else {
                        None
                    }
                });
                let queued_upg = primary.upgrade.is_some_and(|u| u.target_type == target);
                Some(BuildGridTile {
                    kind: BuildTileKind::UpgradeTo(target),
                    label: readable_tile_name(&proto.display_name, true),
                    full_name: format!("Upgrade to {}", proto.display_name),
                    icon_code_name: Some(proto.code_name.clone()),
                    cost: proto.cost_credits,
                    hotkey: kb.badge_text(KeyAction::Upgrade),
                    queue_count: usize::from(queued_upg),
                    cooldown_secs: None,
                    progress: prog,
                    active: queued_upg,
                })
            })
            .collect();
        return ContextBuildGrid {
            tiles,
            is_dual: false,
            build_count: 0,
            produce_count: 0,
            ability_count,
            active_tab: BuildGridTab::Build,
            focus_unit_type: Some(primary.unit_type),
        };
    }

    ContextBuildGrid {
        ability_count,
        focus_unit_type: Some(primary.unit_type),
        ..empty
    }
}

/// Paints a single right-sidebar build/production/ability icon tile (`76x58 px`)
/// with cached unit sprite thumbnail, plain-English label, `$cost`, `×N` badge, cooldown, and progress bar.
#[allow(clippy::too_many_lines)]
fn draw_build_grid_tile(
    ctx: &Context,
    ui: &mut Ui,
    tile: &BuildGridTile,
    color_index: u8,
    affordable: bool,
    accent: Color32,
    tile_width: f32,
) -> Response {
    let accent_amber = rgba8_to_color32(CYBERPUNK_HUD.accent_amber);
    let accent_acid = rgba8_to_color32(CYBERPUNK_HUD.accent_acid);
    let alert_danger = rgba8_to_color32(CYBERPUNK_HUD.alert_danger);
    let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
    let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

    let (rect, resp) = ui.allocate_exact_size(
        Vec2::new(tile_width.clamp(58.0, 78.0), 58.0),
        Sense::click(),
    );
    let p = ui.painter().with_clip_rect(rect);

    let on_cooldown = tile.cooldown_secs.is_some();
    let fill = if tile.active {
        Color32::from_rgba_unmultiplied(18, 46, 36, 240)
    } else if resp.hovered() && !on_cooldown {
        Color32::from_rgba_unmultiplied(24, 42, 60, 242)
    } else {
        Color32::from_rgba_unmultiplied(15, 22, 33, 232)
    };
    let border = if tile.active {
        accent_acid
    } else if resp.hovered() {
        accent
    } else if affordable && !on_cooldown {
        accent.gamma_multiply(0.58)
    } else {
        rw_subtle_border()
    };

    p.rect_filled(rect, CornerRadius::same(2), fill);

    // Cached unit/structure sprite thumbnail centered cleanly in upper section
    if let Some(code_name) = &tile.icon_code_name {
        let thumb_rect = Rect::from_center_size(
            Pos2::new(rect.center().x, rect.min.y + 19.5),
            Vec2::splat(30.0),
        );
        let tint = if !affordable || on_cooldown {
            Color32::from_rgba_unmultiplied(165, 175, 190, 195)
        } else {
            Color32::WHITE
        };
        paint_unit_thumbnail(ctx, &p, thumb_rect, code_name, color_index, tint);
    }

    p.rect_stroke(
        rect,
        CornerRadius::same(2),
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );

    // Top-left subtle hotkey badge
    if !tile.hotkey.is_empty() {
        let clean_hk = tile.hotkey.trim_matches(|c| c == '[' || c == ']');
        draw_outlined_text(
            &p,
            Pos2::new(rect.min.x + 3.5, rect.min.y + 2.0),
            Align2::LEFT_TOP,
            clean_hk,
            FontId::monospace(8.5),
            accent_amber,
        );
    }

    // Top-right queue count (`×5`) or cooldown badge (`12s`)
    if let Some(cd) = tile.cooldown_secs {
        draw_outlined_text(
            &p,
            Pos2::new(rect.max.x - 3.5, rect.min.y + 2.0),
            Align2::RIGHT_TOP,
            &format!("{cd:.0}s"),
            FontId::monospace(9.0),
            alert_danger,
        );
    } else if tile.queue_count > 0 {
        draw_outlined_text(
            &p,
            Pos2::new(rect.max.x - 3.5, rect.min.y + 2.0),
            Align2::RIGHT_TOP,
            &format!("×{}", tile.queue_count),
            FontId::monospace(9.5),
            accent_acid,
        );
    }

    // Lower readable name + `$cost` scrim for crisp contrast over sprite
    let scrim = Rect::from_min_max(
        Pos2::new(rect.min.x + 1.0, rect.max.y - 24.5),
        Pos2::new(rect.max.x - 1.0, rect.max.y - 1.0),
    );
    p.rect_filled(
        scrim,
        CornerRadius::ZERO,
        Color32::from_rgba_unmultiplied(8, 13, 22, 195),
    );
    draw_outlined_text(
        &p,
        Pos2::new(rect.center().x, rect.max.y - 17.5),
        Align2::CENTER_CENTER,
        &tile.label,
        FontId::proportional(9.8),
        if affordable && !on_cooldown {
            text_primary
        } else {
            text_muted
        },
    );

    // Bottom `$cost` readout
    if tile.cost > 0 {
        let cost_col = if affordable {
            accent_amber
        } else {
            alert_danger.gamma_multiply(0.92)
        };
        p.text(
            Pos2::new(rect.center().x, rect.max.y - 7.5),
            Align2::CENTER_CENTER,
            format!("${}", tile.cost),
            FontId::monospace(8.8),
            cost_col,
        );
    }

    // Live production/upgrade/ordnance progress bar along bottom edge
    if let Some(prog) = tile.progress {
        let clamped = prog.clamp(0.0, 1.0);
        let bar_rect = Rect::from_min_max(
            Pos2::new(rect.min.x + 1.0, rect.max.y - 3.5),
            Pos2::new(
                rect.min.x + 1.0 + (rect.width() - 2.0) * clamped,
                rect.max.y - 1.0,
            ),
        );
        p.rect_filled(bar_rect, CornerRadius::ZERO, accent);
    }

    resp
}

/// Cancels up to `count` pre-tick pending `QueueNukeMissile` / `QueueAntiNuke` commands in
/// `runner.pending_commands` on RMB click, or enqueues `PlayerCommand::CancelWorkAction`
/// (`BuildNuke` / `BuildAntiNuke`) through `runner.enqueue_command` (`[M-1]`).
#[allow(clippy::too_many_lines)]
fn cancel_pending_ordnance_or_notify(
    runner: &mut MatchRunner,
    unit_id: UnitId,
    is_anti_nuke: bool,
    count: u16,
) -> bool {
    if runner.is_local_read_only() {
        return false;
    }
    let mut rem = count;
    let mut cancelled = 0_u16;
    for idx in (0..runner.pending_commands.len()).rev() {
        if rem == 0 {
            break;
        }
        let matches = match &mut runner.pending_commands[idx] {
            SimCommand::QueueNukeMissile { silo, count: q, .. }
            | SimCommand::Player {
                command: PlayerCommand::QueueNukeMissile { silo, count: q },
                ..
            } if !is_anti_nuke && *silo == unit_id => Some(q),
            SimCommand::QueueAntiNuke {
                launcher, count: q, ..
            }
            | SimCommand::Player {
                command: PlayerCommand::QueueAntiNuke { launcher, count: q },
                ..
            } if is_anti_nuke && *launcher == unit_id => Some(q),
            _ => None,
        };
        if let Some(q) = matches {
            let take = (*q).min(rem);
            *q = q.saturating_sub(take);
            rem = rem.saturating_sub(take);
            cancelled = cancelled.saturating_add(take);
            if *q == 0 {
                runner.pending_commands.remove(idx);
            }
        }
    }
    if rem > 0
        && let Some(u) = runner.world.unit(unit_id)
    {
        let player = runner.input.local_player;
        let action = if is_anti_nuke {
            CancelWorkTarget::BuildAntiNuke
        } else {
            CancelWorkTarget::BuildNuke
        };
        // P2CU-094: Subtract already-pending `CancelWorkAction`s for this unit so rapid RMB clicks
        // in the same tick don't emit excess cancels!
        let already_cancelling = runner
            .pending_commands
            .iter()
            .filter(|cmd| {
                matches!(
                    cmd,
                    SimCommand::Player {
                        command: PlayerCommand::CancelWorkAction {
                            factory,
                            action: act,
                        },
                        ..
                    } if *factory == unit_id && *act == action
                )
            })
            .count();
        let matching_count = u
            .work_queue
            .iter()
            .filter(|item| {
                let is_match = if is_anti_nuke {
                    matches!(item.kind, rw_sim::ActionWorkKind::BuildAntiNuke)
                } else {
                    matches!(item.kind, rw_sim::ActionWorkKind::BuildNuke)
                };
                is_match && item.cancelable
            })
            .count()
            .saturating_sub(already_cancelling)
            .min(usize::from(rem));
        for _ in 0..matching_count {
            runner.enqueue_command(SimCommand::Player {
                player,
                command: PlayerCommand::CancelWorkAction {
                    factory: unit_id,
                    action,
                },
            });
            cancelled = cancelled.saturating_add(1);
        }
    }
    if cancelled > 0 {
        runner.input.toast = Some(TacticalToast {
            text: format!("Cancelled {cancelled} queued ordnance"),
            is_smart_flank: true,
            ttl_secs: 2.0,
        });
        true
    } else {
        let sell_hk = runner
            .input
            .keybinds
            .active_hint_label(KeyAction::SellStructure);
        let text = if sell_hk.is_empty() || sell_hk == "Unbound" {
            String::from("Ordnance already committed in silo (Sell refunds)")
        } else {
            format!("Ordnance already committed in silo ([{sell_hk}] Sell refunds)")
        };
        runner.input.toast = Some(TacticalToast {
            text,
            is_smart_flank: false,
            ttl_secs: 2.2,
        });
        false
    }
}

/// Right-Hand PC Sidebar (docked directly beneath Top-Right Credits when units/buildings
/// are selected):
/// 1. Selected Unit Header (sprite icon, plain-English name, HP/Shield/Energy/Queue/Cargo/Ordnance bars)
/// 2. Classic 3-column RW Build / Units / Abilities icon grid (`$cost`, `×N`, progress bar)
/// 3. Clean Plain-English Unit Orders (`Attack Move`, `Stop`, `Patrol`, `Guard`, `Repair`, `Reclaim`,
///    `Set Rally`, `Upgrade`, `Sell`, `Cancel`, etc. — zero cryptic abbreviations!).
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn draw_right_rw_sidebar(
    ctx: &Context,
    runner: &mut MatchRunner,
    audio: &mut SynthAudioEngine,
    top_y: f32,
    sandbox_offset_x: f32,
    sidebar_width: f32,
    disabled: bool,
) -> (Option<Rect>, Option<Rect>) {
    let selected: Vec<UnitId> = runner.input.selected.iter().copied().collect();
    if selected.is_empty() {
        return (None, None);
    }
    let Some(first_id) = runner.input.primary_selected_unit(&runner.world) else {
        return (None, None);
    };
    let Some(unit) = runner.world.unit(first_id).cloned() else {
        return (None, None);
    };

    let subgroup_count = selected
        .iter()
        .filter(|&&uid| {
            runner
                .world
                .unit(uid)
                .is_some_and(|u| u.unit_type == unit.unit_type)
        })
        .count()
        .max(1);

    let accent_cyan = rgba8_to_color32(CYBERPUNK_HUD.accent_cyan);
    let accent_magenta = rgba8_to_color32(CYBERPUNK_HUD.accent_magenta);
    let accent_amber = rgba8_to_color32(CYBERPUNK_HUD.accent_amber);
    let accent_acid = rgba8_to_color32(CYBERPUNK_HUD.accent_acid);
    let shield_cyan = rgba8_to_color32(CYBERPUNK_HUD.shield_cyan);
    let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
    let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

    let proto_info = runner.world.registry().unit(unit.unit_type).map(|p| {
        (
            primary_unit_name(&p.display_name).to_string(),
            p.code_name.clone(),
        )
    });
    let (proto_name, proto_code) =
        proto_info.unwrap_or_else(|| (format!("Unit {:?}", unit.unit_type), String::from("tank")));
    let profile = runner.world.unit_profile(unit.unit_type).clone();
    let unit_color_idx = team_color_index_in_config(runner.world.config(), unit.team);
    let team_col = team_color32(usize::from(unit_color_idx));
    let primary_stat_tip = format_unit_stat_tooltip(runner, unit.unit_type, None, None);

    let grid_ctx = collect_context_build_grid(runner, &selected);
    let key = grid_ctx.focus_unit_type.map(|ty| (ty, grid_ctx.active_tab));
    if runner.input.last_build_grid_key != key {
        runner.input.last_build_grid_key = key;
        runner.input.build_grid_page = 0;
    }
    let total_pages = grid_ctx.tiles.len().div_ceil(GRID_PAGE_SIZE).max(1);
    let page = runner.input.build_grid_page.min(total_pages - 1);
    runner.input.build_grid_page = page;
    let page_start = page * GRID_PAGE_SIZE;
    let page_end = (page_start + GRID_PAGE_SIZE).min(grid_ctx.tiles.len());
    let page_tiles = &grid_ctx.tiles[page_start..page_end];
    let is_read_only = runner.is_local_read_only();
    let viewer = runner.active_viewer_team();
    let viewer_color_idx = team_color_index_in_config(runner.world.config(), viewer);
    // D09/ECX010/[M-5]: Under shared control, resolve unit-scoped build/upgrade/ability
    // affordability against `first_id` (`primary_selected_unit`)'s owner wallet rather than
    // `selected.first()` or the local viewer's wallet.
    let credit_owner = if unit.team == viewer && runner.shared_control {
        Some(unit.owner)
    } else {
        runner.active_viewer_player()
    };
    let credits = credit_owner.map_or_else(
        || runner.world.team_credits(viewer),
        |pid| runner.world.player_credits(pid),
    );
    let kb = runner.input.keybinds.clone();

    // Detect contextual capabilities across selection cleanly — mobile units get movement/combat orders,
    // pure structures stay clean and uncluttered!
    let mut has_mobile = false;
    let mut has_attacker = false;
    let mut has_armed_structure = false;
    let mut has_builder = false;
    let mut has_upgradeable = false;
    let mut has_transport = false;
    let mut has_loaded_transport = false;
    let mut has_active_unload = false;
    let mut has_loadable_cargo = false;
    let mut has_nuke_silo = false;
    let mut has_surfaceable_sub = false;
    let mut any_sub_submerged = false;
    let mut has_producer = false;
    let mut has_sellable_structure = false;
    let mut has_revertible_structure = false;
    let mut has_cancellable_action = false;
    for &uid in &selected {
        if let Some(u) = runner.world.unit(uid) {
            if !runner.input.can_control_unit(&runner.world, u) {
                continue;
            }
            let p = runner.world.unit_profile(u.unit_type);
            let is_armed = runner
                .world
                .registry()
                .unit(u.unit_type)
                .is_some_and(|proto| !proto.weapons.is_empty())
                || u.modular_has_weapon();
            if is_armed {
                has_attacker = true;
            }
            if !u.is_structure {
                has_mobile = true;
            } else if is_armed {
                has_armed_structure = true;
            }
            if !u.under_construction
                && (!u.is_structure || p.role == UnitRole::RepairBay)
                && (p.build_power > 0
                    || p.can_reclaim
                    || p.repair_per_sec > Fixed::ZERO
                    || p.deployed_repair_per_sec.is_some_and(|r| r > Fixed::ZERO)
                    || p.role == UnitRole::RepairBay)
            {
                has_builder = true;
            }
            // P2CU-035: Enforce tech cap, non-stacking, and queue cap on Part 3 "Upgrade" visibility!
            if p.upgrade_to
                .iter()
                .any(|&t| runner.world.unit_profile(t).tech_level <= runner.world.max_tech_level())
                && runner.world.can_admit_queued_work(u)
                && u.upgrade.is_none()
                && !u.production_queue.iter().any(|i| i.is_upgrade)
                && u.production_queue.len() < rw_sim::MAX_PRODUCTION_QUEUE
            {
                has_upgradeable = true;
            }
            if p.transport_capacity > 0 {
                has_transport = true;
                if u.unloading_active || matches!(u.order, UnitOrder::UnloadAt { .. }) {
                    has_active_unload = true;
                } else if !u.passengers.is_empty() && !u.under_construction {
                    has_loaded_transport = true;
                }
            } else if !u.is_structure && p.transport_slot_cost > 0 {
                has_loadable_cargo = true;
            }
            if p.nuke_spec.is_some() && !u.under_construction && u.stored_nukes > 0 {
                has_nuke_silo = true;
            }
            if p.can_submerge && !p.submerged_only && runner.world.can_toggle_submerge(u.id) {
                has_surfaceable_sub = true;
                if effective_submerge_intent(u) {
                    any_sub_submerged = true;
                }
            }
            // P2CU-095: Define `has_producer` via `BuildAction::Produce` so nano-builders don't
            // show spurious factory Set Rally buttons!
            if matches!(p.role, UnitRole::Factory | UnitRole::CommandCenter)
                || p.can_produce.iter().any(|&ut| {
                    runner.world.build_action(u.unit_type, ut)
                        == Some(rw_sim::work::BuildAction::Produce)
                })
            {
                has_producer = true;
            }
            if u.is_structure {
                if p.role != UnitRole::CommandCenter {
                    has_sellable_structure = true;
                }
                if p.revert_to.is_some() && !u.under_construction && u.upgrade.is_none() {
                    has_revertible_structure = true;
                }
            }
            if u.under_construction
                || u.upgrade.is_some()
                || !u.production_queue.is_empty()
                || u.work_queue.iter().any(|item| item.cancelable)
            {
                has_cancellable_action = true;
            }
        }
    }

    let mut first_tile_rect: Option<Rect> = None;
    let screen = ctx.content_rect();
    let available_h = (screen.height() - top_y - HUD_MARGIN - 14.0).max(140.0);

    let area_resp = egui::Area::new(egui::Id::unique("rw_hud_right_sidebar"))
        .order(Order::Middle)
        .default_size(Vec2::new(sidebar_width, available_h + 14.0))
        .anchor(
            Align2::RIGHT_TOP,
            Vec2::new(-(HUD_MARGIN + sandbox_offset_x), top_y),
        )
        .show(ctx, |ui| {
            ui.add_enabled_ui(!disabled, |ui| {
                rw_hud_frame(accent_cyan.gamma_multiply(0.75), 6).show(ui, |ui| {
                    let inner_w = (sidebar_width - 14.0).max(196.0);
                    ui.set_width(inner_w);
                    ui.set_max_width(inner_w);
                    ui.set_max_height(available_h);
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);

                    egui::ScrollArea::vertical()
                        .id_salt("rw_right_sidebar_scroll")
                        .max_height(available_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.set_width(inner_w);
                            ui.set_max_width(inner_w);

                            // ── Part 1: Selected Unit Header & Plain-English Status Bars ──
                            ui.horizontal(|ui| {
                                let (thumb_rect, thumb_resp) =
                                    ui.allocate_exact_size(Vec2::splat(34.0), Sense::hover());
                                ui.painter().rect_filled(
                                    thumb_rect,
                                    CornerRadius::same(2),
                                    Color32::from_rgba_unmultiplied(10, 15, 24, 240),
                                );
                                paint_unit_thumbnail(
                                    ctx,
                                    ui.painter(),
                                    thumb_rect.shrink(1.0),
                                    &proto_code,
                                    unit_color_idx,
                                    Color32::WHITE,
                                );
                                ui.painter().rect_stroke(
                                    thumb_rect,
                                    CornerRadius::same(2),
                                    Stroke::new(1.0, team_col),
                                    StrokeKind::Inside,
                                );
                                thumb_resp.on_hover_text(&primary_stat_tip);

                                ui.vertical(|ui| {
                                    ui.spacing_mut().item_spacing = Vec2::new(3.0, 1.0);
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(&proto_name)
                                                .strong()
                                                .size(13.0)
                                                .color(text_primary),
                                        )
                                        .on_hover_text(&primary_stat_tip);
                                        if subgroup_count > 1 {
                                            ui.label(
                                                RichText::new(format!("×{subgroup_count}"))
                                                    .monospace()
                                                    .strong()
                                                    .size(11.5)
                                                    .color(accent_cyan),
                                            );
                                        }
                                    });
                                    if unit.is_submerged {
                                        ui.label(
                                            RichText::new("Submerged")
                                                .size(10.0)
                                                .color(accent_cyan),
                                        );
                                    } else if effective_submerge_intent(&unit) {
                                        ui.label(
                                            RichText::new("Submerging...")
                                                .size(10.0)
                                                .color(accent_cyan),
                                        );
                                    } else if unit.unloading_active {
                                        ui.label(
                                            RichText::new("Unloading")
                                                .size(10.0)
                                                .color(accent_amber),
                                        );
                                    } else if unit.is_deployed {
                                        ui.label(
                                            RichText::new("Deployed (Fortified)")
                                                .size(10.0)
                                                .color(accent_amber),
                                        );
                                    } else if profile.income_per_sec != 0 {
                                        let eff_income = effective_unit_income_per_sec(
                                            Some(&runner.world),
                                            runner.active_viewer_player(),
                                            runner.active_viewer_team(),
                                            profile.income_per_sec,
                                            profile.generation_delay_ticks,
                                        );
                                        if eff_income > 0 {
                                            ui.label(
                                                RichText::new(format!("Income +${eff_income}/s"))
                                                    .monospace()
                                                    .size(10.0)
                                                    .color(accent_acid),
                                            );
                                        } else if eff_income < 0 {
                                            ui.label(
                                                RichText::new(format!(
                                                    "Upkeep -${}/s",
                                                    eff_income.unsigned_abs()
                                                ))
                                                .monospace()
                                                .size(10.0)
                                                .color(accent_amber),
                                            );
                                        }
                                    }
                                    if (has_mobile || has_armed_structure)
                                        && (unit.stance != Stance::HoldPosition
                                            || runner.input.enable_stance_cycle_hotkey)
                                    {
                                        let stance_lbl = format!(
                                            "Stance: {}",
                                            stance_display_label(unit.stance)
                                        );
                                        if is_read_only {
                                            ui.label(
                                                RichText::new(stance_lbl)
                                                    .size(9.5)
                                                    .color(accent_amber),
                                            );
                                        } else if rw_micro_button(
                                            ui,
                                            &stance_lbl,
                                            accent_amber,
                                            unit.stance != Stance::HoldPosition,
                                            Vec2::new(inner_w - 46.0, 16.0),
                                        )
                                        .on_hover_text(kb.tooltip_for(KeyAction::CycleStance))
                                        .clicked()
                                            && let Some(cmd) =
                                                runner.input.cycle_stance(&runner.world)
                                        {
                                            runner.enqueue_command(cmd);
                                            audio.trigger(SfxCue::UiClick);
                                        }
                                    }
                                    if has_mobile {
                                        let primary_formation = if unit.is_structure {
                                            selected
                                                .iter()
                                                .find_map(|&uid| {
                                                    runner
                                                        .world
                                                        .unit(uid)
                                                        .filter(|u| !u.is_structure)
                                                        .map(|u| u.formation)
                                                })
                                                .unwrap_or(Formation::Default)
                                        } else {
                                            unit.formation
                                        };
                                        let form_lbl = format!(
                                            "Formation: {}",
                                            formation_display_label(primary_formation)
                                        );
                                        if is_read_only {
                                            ui.label(
                                                RichText::new(form_lbl)
                                                    .size(9.5)
                                                    .color(accent_cyan),
                                            );
                                        } else if rw_micro_button(
                                            ui,
                                            &form_lbl,
                                            accent_cyan,
                                            primary_formation != Formation::Default,
                                            Vec2::new(inner_w - 46.0, 16.0),
                                        )
                                        .on_hover_text(
                                            "Cycle squad formation (Default / Tanks Front / Spread / Column)",
                                        )
                                        .clicked()
                                            && let Some(cmd) =
                                                runner.input.cycle_formation(&runner.world)
                                        {
                                            runner.enqueue_command(cmd);
                                            audio.trigger(SfxCue::UiClick);
                                        }
                                    }
                                });
                            });

                            #[allow(clippy::cast_precision_loss)]
                            let hp_frac = if unit.max_hp > 0 {
                                (unit.hp.max(0) as f32 / unit.max_hp as f32).clamp(0.0, 1.0)
                            } else {
                                1.0
                            };
                            rw_slim_bar(
                                ui,
                                hp_frac,
                                health_bar_color(hp_frac),
                                13.0,
                                &format!("HP  {} / {}", unit.hp, unit.max_hp),
                            );
                            if unit.max_shield > 0 {
                                #[allow(clippy::cast_precision_loss)]
                                let sh_frac = (unit.shield.max(0) as f32 / unit.max_shield as f32)
                                    .clamp(0.0, 1.0);
                                rw_slim_bar(
                                    ui,
                                    sh_frac,
                                    shield_cyan,
                                    11.0,
                                    &format!("Shield  {} / {}", unit.shield, unit.max_shield),
                                );
                            }
                            if unit.max_energy > Fixed::ZERO {
                                let cur_en = unit.energy.to_f32();
                                let max_en = unit.max_energy.to_f32();
                                let en_frac = (cur_en / max_en.max(0.01)).clamp(0.0, 1.0);
                                let en_vals = if max_en <= 10.0 {
                                    format!("{cur_en:.1} / {max_en:.1}")
                                } else {
                                    format!("{:.0} / {:.0}", cur_en.floor(), max_en)
                                };
                                let en_label = if unit.energy_recharging {
                                    format!("Energy  {en_vals} (Recharging)")
                                } else {
                                    format!("Energy  {en_vals}")
                                };
                                rw_slim_bar(
                                    ui,
                                    en_frac,
                                    if unit.energy_recharging {
                                        accent_magenta
                                    } else {
                                        accent_amber
                                    },
                                    11.0,
                                    &en_label,
                                );
                            }
                            let active_laser = profile.laser_defense.or_else(|| {
                                unit.modular_has_laser.then_some(MODULAR_SPIDER_LASER_SPEC)
                            });
                            if let Some(ld) = active_laser {
                                // P2CU-038: Scale Modular Spider Laser Defense denominator by completed slots!
                                let completed_laser_slots = if profile.max_module_slots > 0
                                    && profile.laser_defense.is_none()
                                {
                                    let max_s = usize::from(profile.max_module_slots).min(6);
                                    let cnt = (0..max_s)
                                        .filter(|&i| {
                                            unit.modular_slots[i].kind
                                                == ModularSlotKind::LaserDefense
                                                && unit.modular_slot_work[i].completed
                                        })
                                        .count();
                                    u16::try_from(cnt).unwrap_or(1).max(1)
                                } else {
                                    1
                                };
                                let max_c = ld.max_charges.max(1).saturating_mul(completed_laser_slots);
                                let frac = (f32::from(unit.laser_charges) / f32::from(max_c))
                                    .clamp(0.0, 1.0);
                                let lbl = if unit.laser_recharging_to_full {
                                    format!(
                                        "Laser Defense  {}/{max_c} (Recharging)",
                                        unit.laser_charges
                                    )
                                } else {
                                    format!("Laser Defense  {}/{max_c}", unit.laser_charges)
                                };
                                rw_slim_bar(ui, frac, accent_cyan, 11.0, &lbl);
                            }

                            let totals = runner.cast_times(unit.id);
                            if unit.blink_cast_ticks > 0 {
                                #[allow(clippy::cast_precision_loss)]
                                let rem_s = f32::from(unit.blink_cast_ticks) / SIM_TICK_HZ as f32;
                                let frac = CastTimes::progress(unit.blink_cast_ticks, totals.blink);
                                rw_slim_bar(
                                    ui,
                                    frac,
                                    accent_cyan,
                                    11.0,
                                    &format!("Blink Casting  {rem_s:.1}s"),
                                );
                            }
                            if unit.blink_install_ticks > 0 {
                                #[allow(clippy::cast_precision_loss)]
                                let rem_s =
                                    f32::from(unit.blink_install_ticks) / SIM_TICK_HZ as f32;
                                let frac = CastTimes::progress(unit.blink_install_ticks, totals.install);
                                rw_slim_bar(
                                    ui,
                                    frac,
                                    accent_acid,
                                    11.0,
                                    &format!("Installing Blink  {rem_s:.1}s"),
                                );
                            }
                            if unit.deploy_transition_ticks > 0 {
                                let total_t = if unit.deploy_target_state {
                                    profile.effective_deploy_ticks().max(1)
                                } else {
                                    profile.effective_undeploy_ticks().max(1)
                                };
                                #[allow(clippy::cast_precision_loss)]
                                let rem_s =
                                    f32::from(unit.deploy_transition_ticks) / SIM_TICK_HZ as f32;
                                let frac = (1.0
                                    - f32::from(unit.deploy_transition_ticks) / f32::from(total_t))
                                .clamp(0.0, 1.0);
                                let action_lbl = if unit.deploy_target_state {
                                    "Deploying"
                                } else {
                                    "Undeploying"
                                };
                                rw_slim_bar(
                                    ui,
                                    frac,
                                    accent_amber,
                                    11.0,
                                    &format!("{action_lbl}  {rem_s:.1}s"),
                                );
                            }
                            if unit.transform_ticks > 0 {
                                #[allow(clippy::cast_precision_loss)]
                                let rem_s = f32::from(unit.transform_ticks) / SIM_TICK_HZ as f32;
                                let frac = CastTimes::progress(unit.transform_ticks, totals.transform);
                                let mode_lbl = if unit.transform_target_air {
                                    "Transforming (Air)"
                                } else {
                                    "Transforming (Land)"
                                };
                                rw_slim_bar(
                                    ui,
                                    frac,
                                    accent_cyan,
                                    11.0,
                                    &format!("{mode_lbl}  {rem_s:.1}s"),
                                );
                            }
                            if unit.bee_explode_ticks > 0 {
                                #[allow(clippy::cast_precision_loss)]
                                let rem_s = f32::from(unit.bee_explode_ticks) / SIM_TICK_HZ as f32;
                                let frac = CastTimes::progress(
                                    unit.bee_explode_ticks,
                                    totals.bee_explode.max(61),
                                );
                                rw_slim_bar(
                                    ui,
                                    frac,
                                    accent_magenta,
                                    11.0,
                                    &format!("Detonating  {rem_s:.1}s"),
                                );
                            }
                            if unit.scout_bot_cast_ticks > 0 {
                                #[allow(clippy::cast_precision_loss)]
                                let rem_s =
                                    f32::from(unit.scout_bot_cast_ticks) / SIM_TICK_HZ as f32;
                                let frac = CastTimes::progress(
                                    unit.scout_bot_cast_ticks,
                                    totals.scout_bot.max(unit.scout_bot_cast_ticks),
                                );
                                rw_slim_bar(
                                    ui,
                                    frac,
                                    accent_cyan,
                                    11.0,
                                    &format!("Launching Scout Pod  {rem_s:.1}s"),
                                );
                            }

                            // Unit Info Readout: Armour, Live Speed, Live Weapons/Range/DPS & Kills
                            {
                                let reg = runner.world.registry();
                                let unit_proto = reg.unit(unit.unit_type);
                                let armour = profile
                                    .armour
                                    .max(unit_proto.map_or(0, |p| p.traits.armour));
                                let live_attack = format_live_unit_attack_info(
                                    reg,
                                    &unit,
                                    profile.max_module_slots,
                                );
                                let scale_pct = f32::from(profile.speed_scale_pct.max(1));
                                let live_speed = unit.move_speed.to_f32() * 100.0 / scale_pct;

                                let mut stat_row1 = Vec::new();
                                if armour > 0 {
                                    stat_row1.push(format!("Armour: {armour}"));
                                }
                                if !unit.is_structure {
                                    if unit.is_deployed || unit.deploy_transition_ticks > 0 {
                                        stat_row1.push(String::from("Speed: 0.0 (Rooted)"));
                                    } else if unit.afterburner_ticks > 0 {
                                        stat_row1.push(format!("Speed: {live_speed:.1} (Boost)"));
                                    } else if live_speed > 0.01 {
                                        stat_row1.push(format!("Speed: {live_speed:.1}"));
                                    }
                                }
                                if let Some((_, max_range, _, _)) = &live_attack
                                    && *max_range > 0.0
                                {
                                    stat_row1.push(format!("Range: {max_range:.1}t"));
                                }
                                if unit.kills > 0
                                    || live_attack.is_some()
                                    || profile.max_module_slots > 0
                                {
                                    stat_row1.push(format!("Kills: {}", unit.kills));
                                }
                                if !stat_row1.is_empty() {
                                    ui.label(
                                        RichText::new(stat_row1.join(" · "))
                                            .monospace()
                                            .size(9.5)
                                            .color(text_muted),
                                    );
                                }
                                if let Some((cadence, _, dps, w_count)) = live_attack {
                                    let atk_lbl = if profile.max_module_slots > 0 {
                                        format!("Weapons ({w_count}): {cadence} ({dps:.0} DPS)")
                                    } else {
                                        format!("Attack: {cadence}")
                                    };
                                    ui.label(
                                        RichText::new(atk_lbl)
                                            .monospace()
                                            .size(9.5)
                                            .color(accent_amber),
                                    );
                                }
                            }

                            // ── Part 1b: Modular Spider Independent Slots Selector & Reclaim UI ──
                            if profile.max_module_slots > 0 {
                                let max_slots = usize::from(profile.max_module_slots.clamp(1, 6));
                                let max_slot_u8 = u8::try_from(max_slots - 1).unwrap_or(0);
                                if runner.input.selected_modular_slot > max_slot_u8 {
                                    runner.input.selected_modular_slot = max_slot_u8;
                                }
                                ui.separator();
                                ui.label(
                                    RichText::new(format!(
                                        "Modular Slots ({}/{max_slots}) — Select Slot to Configure",
                                        unit.modular_slots_used
                                    ))
                                    .strong()
                                    .size(10.5)
                                    .color(accent_cyan),
                                );
                                let slot_w = ((inner_w - 4.0) * 0.5).floor();
                                for row_start in (0..max_slots).step_by(2) {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                                        for col_idx in 0..2 {
                                            let slot_idx = row_start + col_idx;
                                            if slot_idx >= max_slots {
                                                break;
                                            }
                                            let slot_u8 = u8::try_from(slot_idx).unwrap_or(0);
                                            let st = unit.modular_slots[slot_idx];
                                            let (short_lbl, desc, _) =
                                                modular_slot_display_meta(st.kind);
                                            let is_sel =
                                                runner.input.selected_modular_slot == slot_u8;
                                            let occupied = st.is_occupied();
                                            let col = if is_sel {
                                                accent_cyan
                                            } else if occupied {
                                                accent_acid
                                            } else {
                                                text_muted
                                            };
                                            let (srect, sresp) = ui.allocate_exact_size(
                                                Vec2::new(slot_w, 28.0),
                                                Sense::click(),
                                            );
                                            let sp = ui.painter().with_clip_rect(srect);
                                            sp.rect_filled(
                                                srect,
                                                CornerRadius::same(2),
                                                if is_sel {
                                                    Color32::from_rgba_unmultiplied(18, 42, 60, 240)
                                                } else {
                                                    Color32::from_rgba_unmultiplied(15, 22, 33, 232)
                                                },
                                            );
                                            sp.rect_stroke(
                                                srect,
                                                CornerRadius::same(2),
                                                Stroke::new(if is_sel { 1.4 } else { 1.0 }, col),
                                                StrokeKind::Inside,
                                            );
                                            let is_an_offline = st.kind
                                                == ModularSlotKind::AntiNuke
                                                && unit.modular_slot_children[slot_idx]
                                                    .anti_nuke_disabled;
                                            let slot_short = if is_an_offline {
                                                "Offline"
                                            } else {
                                                short_lbl
                                            };
                                            sp.text(
                                                Pos2::new(srect.min.x + 5.0, srect.min.y + 4.0),
                                                Align2::LEFT_TOP,
                                                format!("S{}: {slot_short}", slot_idx + 1),
                                                FontId::monospace(9.2),
                                                if occupied || is_sel {
                                                    text_primary
                                                } else {
                                                    text_muted
                                                },
                                            );
                                            #[allow(clippy::cast_precision_loss)]
                                            let shp_frac = if st.max_hp > 0 {
                                                (st.hp.max(0) as f32 / st.max_hp as f32)
                                                    .clamp(0.0, 1.0)
                                            } else {
                                                1.0
                                            };
                                            let bar_r = Rect::from_min_max(
                                                Pos2::new(srect.min.x + 4.0, srect.max.y - 6.0),
                                                Pos2::new(srect.max.x - 4.0, srect.max.y - 2.5),
                                            );
                                            sp.rect_filled(
                                                bar_r,
                                                CornerRadius::ZERO,
                                                Color32::from_rgb(0x09, 0x0E, 0x15),
                                            );
                                            sp.rect_filled(
                                                Rect::from_min_size(
                                                    bar_r.min,
                                                    Vec2::new(
                                                        bar_r.width() * shp_frac,
                                                        bar_r.height(),
                                                    ),
                                                ),
                                                CornerRadius::ZERO,
                                                if occupied {
                                                    health_bar_color(shp_frac)
                                                } else {
                                                    RW_BORDER_SLATE
                                                },
                                            );
                                            let slot_tip = format!(
                                                "Slot {}: {desc}\nSlot HP: {} / {}\nClick to configure slot",
                                                slot_idx + 1,
                                                st.hp,
                                                st.max_hp
                                            );
                                            if sresp.on_hover_text(slot_tip).clicked() {
                                                runner.input.selected_modular_slot = slot_u8;
                                                runner.input.build_grid_tab =
                                                    BuildGridTab::Abilities;
                                                runner.input.build_grid_page = 0;
                                                audio.trigger(SfxCue::UiClick);
                                            }
                                        }
                                    });
                                }
                                // Inline Cancel (100% when unfinished) or Reclaim (50% when built) button (`[M-6]`)
                                let sel_idx =
                                    usize::from(runner.input.selected_modular_slot).min(max_slots - 1);
                                let sel_u8 = u8::try_from(sel_idx).unwrap_or(0);
                                let sel_slot = unit.modular_slots[sel_idx];
                                let sel_work = unit.modular_slot_work[sel_idx];
                                if !is_read_only && sel_slot.is_occupied() {
                                    if sel_work.completed {
                                        let refund = runner
                                            .world
                                            .modular_slot_action_quote(
                                                unit.id,
                                                sel_u8,
                                                ModularSlotAction::Reclaim,
                                            )
                                            .map_or_else(
                                                || modular_slot_reclaim_refund(sel_slot),
                                                |q| q.refund,
                                            );
                                        let reclaim_lbl =
                                            if sel_slot.kind == ModularSlotKind::AaTurret {
                                                format!("Reclaim Slot {} (+${refund})", sel_idx + 1)
                                            } else {
                                                format!(
                                                    "Reclaim Slot {} (50%: +${refund})",
                                                    sel_idx + 1
                                                )
                                            };
                                        if rw_micro_button(
                                            ui,
                                            &reclaim_lbl,
                                            accent_amber,
                                            false,
                                            Vec2::new(inner_w, 20.0),
                                        )
                                        .clicked()
                                        {
                                            let _ = execute_build_tile_action(
                                                runner,
                                                BuildTileKind::ModularReclaim(unit.id, sel_u8),
                                                false,
                                                false,
                                                audio,
                                            );
                                        }
                                    } else {
                                        let refund = runner
                                            .world
                                            .modular_slot_action_quote(
                                                unit.id,
                                                sel_u8,
                                                ModularSlotAction::Cancel,
                                            )
                                            .map_or_else(
                                                || {
                                                    sel_slot
                                                        .kind
                                                        .cancel_refund_for_paid(sel_slot.paid_cost)
                                                },
                                                |q| q.refund,
                                            );
                                        let cancel_lbl = format!(
                                            "Cancel Slot {} (100%: +${refund})",
                                            sel_idx + 1
                                        );
                                        if rw_micro_button(
                                            ui,
                                            &cancel_lbl,
                                            accent_amber,
                                            false,
                                            Vec2::new(inner_w, 20.0),
                                        )
                                        .clicked()
                                        {
                                            let _ = execute_build_tile_action(
                                                runner,
                                                BuildTileKind::ModularCancel(unit.id, sel_u8),
                                                false,
                                                false,
                                                audio,
                                            );
                                        }
                                    }
                                }
                            }

                            // ── Part 2: Classic RW 3-Column Build / Units / Abilities Icon Grid ──
                            if !page_tiles.is_empty() {
                                ui.separator();

                                // Plain-English Tab Bar (`Build | Units | Abilities`) sized cleanly inside 250px
                                let tab_count = usize::from(grid_ctx.build_count > 0)
                                    + usize::from(grid_ctx.produce_count > 0)
                                    + usize::from(grid_ctx.ability_count > 0);
                                if tab_count > 1 {
                                    #[allow(clippy::cast_precision_loss)]
                                    let tab_w = ((inner_w - 3.0 * (tab_count - 1) as f32)
                                        / tab_count as f32)
                                        .floor()
                                        .clamp(52.0, 120.0);
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
                                        if grid_ctx.build_count > 0
                                            && rw_micro_button(
                                                ui,
                                                &format!("Build ({})", grid_ctx.build_count),
                                                accent_amber,
                                                grid_ctx.active_tab == BuildGridTab::Build,
                                                Vec2::new(tab_w, 18.0),
                                            )
                                            .clicked()
                                        {
                                            runner.input.build_grid_tab = BuildGridTab::Build;
                                            runner.input.build_grid_page = 0;
                                            audio.trigger(SfxCue::UiClick);
                                        }
                                        if grid_ctx.produce_count > 0
                                            && rw_micro_button(
                                                ui,
                                                &format!("Units ({})", grid_ctx.produce_count),
                                                accent_cyan,
                                                grid_ctx.active_tab == BuildGridTab::Produce,
                                                Vec2::new(tab_w, 18.0),
                                            )
                                            .clicked()
                                        {
                                            runner.input.build_grid_tab = BuildGridTab::Produce;
                                            runner.input.build_grid_page = 0;
                                            audio.trigger(SfxCue::UiClick);
                                        }
                                        if grid_ctx.ability_count > 0 {
                                            let ab_lbl = if tab_count >= 3 {
                                                format!("Abil ({})", grid_ctx.ability_count)
                                            } else {
                                                format!("Abilities ({})", grid_ctx.ability_count)
                                            };
                                            if rw_micro_button(
                                                ui,
                                                &ab_lbl,
                                                accent_acid,
                                                grid_ctx.active_tab == BuildGridTab::Abilities,
                                                Vec2::new(tab_w, 18.0),
                                            )
                                            .clicked()
                                            {
                                                runner.input.build_grid_tab =
                                                    BuildGridTab::Abilities;
                                                runner.input.build_grid_page = 0;
                                                audio.trigger(SfxCue::UiClick);
                                            }
                                        }
                                    });
                                }
                                // Dedicated compact pager row so `< 1/N >` NEVER overlaps 3-tab bars or widens sidebar!
                                if total_pages > 1 {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                                        ui.label(
                                            RichText::new(format!(
                                                "Page {} of {total_pages}",
                                                page + 1
                                            ))
                                            .monospace()
                                            .size(9.5)
                                            .color(text_muted),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if rw_micro_button(
                                                    ui,
                                                    ">",
                                                    accent_cyan,
                                                    false,
                                                    Vec2::new(24.0, 17.0),
                                                )
                                                .on_hover_text("Next page")
                                                .clicked()
                                                {
                                                    runner.input.build_grid_page =
                                                        (page + 1) % total_pages;
                                                    audio.trigger(SfxCue::UiClick);
                                                }
                                                if rw_micro_button(
                                                    ui,
                                                    "<",
                                                    accent_cyan,
                                                    false,
                                                    Vec2::new(24.0, 17.0),
                                                )
                                                .on_hover_text("Previous page")
                                                .clicked()
                                                {
                                                    runner.input.build_grid_page =
                                                        (page + total_pages - 1) % total_pages;
                                                    audio.trigger(SfxCue::UiClick);
                                                }
                                            },
                                        );
                                    });
                                }

                    let (shift_held, ctrl_held) = ui.input(|i| (i.modifiers.shift, i.modifiers.ctrl));
                    let batch_qty: u16 = if ctrl_held {
                        10
                    } else if shift_held {
                        5
                    } else {
                        1
                    };
                    for (row_idx, row) in page_tiles.chunks(3).enumerate() {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                            for (col_idx, raw_tile) in row.iter().enumerate() {
                                let slot_in_page = row_idx * 3 + col_idx;
                                let mut tile = raw_tile.clone();
                                let dedicated_hk = tile.hotkey.clone();
                                let slot_key = kb.command_slot_badge(slot_in_page);
                                if !slot_key.is_empty() {
                                    tile.hotkey = slot_key;
                                }
                                let accent = match tile.kind {
                                    BuildTileKind::BuildStructure(_)
                                    | BuildTileKind::ModularReclaim(_, _)
                                    | BuildTileKind::ModularCancel(_, _) => accent_amber,
                                    BuildTileKind::UpgradeTo(_)
                                    | BuildTileKind::UseAbility(_)
                                    | BuildTileKind::ModularInstall(_, _, _)
                                    | BuildTileKind::ModularUpgrade(_, _, _) => accent_acid,
                                    BuildTileKind::BuildNuke(_) | BuildTileKind::LaunchNuke => {
                                        accent_magenta
                                    }
                                    BuildTileKind::BuildAntiNuke(_)
                                    | BuildTileKind::ModularBuildInterceptor(_, _)
                                    | BuildTileKind::ModularToggleAntiNuke(_, _)
                                    | BuildTileKind::ProduceUnit(_) => accent_cyan,
                                };
                                let projected_credits = credits.saturating_add(
                                    credit_owner.map_or(0, |owner| {
                                        runner.projected_credit_delta(owner)
                                    }),
                                );
                                let affordable = match tile.kind {
                                    BuildTileKind::ProduceUnit(ty) => !runner
                                        .input
                                        .queue_factory_production_with_credit_delta(
                                            &runner.world,
                                            ty,
                                            false,
                                            false,
                                            |owner| runner.projected_credit_delta(owner),
                                        )
                                        .is_empty(),
                                    BuildTileKind::UpgradeTo(ty) => {
                                        !eligible_upgrade_commands(runner, ty).is_empty()
                                    }
                                    BuildTileKind::BuildNuke(silo) => {
                                        ordnance_queue_capacity(runner, silo, false, 1) > 0
                                    }
                                    BuildTileKind::BuildAntiNuke(launcher) => {
                                        ordnance_queue_capacity(runner, launcher, true, 1) > 0
                                    }
                                    BuildTileKind::ModularInstall(spider, slot_idx, kind) => {
                                        modular_slot_action_capacity(
                                            runner,
                                            spider,
                                            slot_idx,
                                            ModularSlotAction::Install(kind),
                                            1,
                                        ) > 0
                                    }
                                    BuildTileKind::ModularUpgrade(spider, slot_idx, kind) => {
                                        modular_slot_action_capacity(
                                            runner,
                                            spider,
                                            slot_idx,
                                            ModularSlotAction::Upgrade(kind),
                                            1,
                                        ) > 0
                                    }
                                    BuildTileKind::ModularReclaim(spider, slot_idx) => {
                                        modular_slot_action_capacity(
                                            runner,
                                            spider,
                                            slot_idx,
                                            ModularSlotAction::Reclaim,
                                            1,
                                        ) > 0
                                    }
                                    BuildTileKind::ModularCancel(spider, slot_idx) => {
                                        modular_slot_action_capacity(
                                            runner,
                                            spider,
                                            slot_idx,
                                            ModularSlotAction::Cancel,
                                            1,
                                        ) > 0
                                    }
                                    BuildTileKind::ModularBuildInterceptor(spider, slot_idx) => {
                                        modular_slot_action_capacity(
                                            runner,
                                            spider,
                                            slot_idx,
                                            ModularSlotAction::BuildInterceptor,
                                            1,
                                        ) > 0
                                    }
                                    BuildTileKind::ModularToggleAntiNuke(spider, slot_idx) => {
                                        modular_slot_action_capacity(
                                            runner,
                                            spider,
                                            slot_idx,
                                            ModularSlotAction::ToggleAntiNuke,
                                            1,
                                        ) > 0
                                    }
                                    BuildTileKind::UseAbility(aid) => {
                                        projected_credits >= tile.cost
                                            && runner.world.ability(aid).is_some_and(|ab| {
                                                let selected=runner.input.selected_modular_slot;
                                                let slot=(ab.effect_kind()==rw_types::AbilityEffect::Blink && unit.modular_slots.get(usize::from(selected)).is_some_and(|s|s.kind==ModularSlotKind::Blink)).then_some(selected);
                                                runner.world.action_availability(unit.id,aid,None,slot).available()
                                            })
                                    }
                                    _ => projected_credits >= tile.cost,
                                };
                                let hk_hint = match (
                                    !dedicated_hk.is_empty() && dedicated_hk != tile.hotkey,
                                    !tile.hotkey.is_empty(),
                                ) {
                                    (true, true) => format!(" [{dedicated_hk} / Slot {}]", tile.hotkey),
                                    (true, false) => format!(" [{dedicated_hk}]"),
                                    (false, true) => format!(" [{}]", tile.hotkey),
                                    (false, false) => String::new(),
                                };
                                let tile_w = ((inner_w - 8.0) / 3.0).floor().clamp(58.0, 78.0);
                                let tip = match tile.kind {
                                    BuildTileKind::ProduceUnit(utype) => format_unit_stat_tooltip(
                                        runner,
                                        utype,
                                        None,
                                        Some(&format!(
                                            "Slot Hotkey{hk_hint} | Left-click: +1 | Shift: +5 | Ctrl+Click: +10 | Right-click: Cancel"
                                        )),
                                    ),
                                    BuildTileKind::BuildStructure(stype) => {
                                        format_unit_stat_tooltip(
                                            runner,
                                            stype,
                                            None,
                                            Some(&format!(
                                                "Slot Hotkey{hk_hint} | Click then place on map (hold Shift to queue)"
                                            )),
                                        )
                                    }
                                    BuildTileKind::UpgradeTo(utype) => {
                                        format_unit_stat_tooltip_with_cost(
                                            runner,
                                            utype,
                                            Some(&tile.full_name),
                                            Some(&format!(
                                                "Slot Hotkey{hk_hint} | Click to upgrade selected structures"
                                            )),
                                            Some(tile.cost),
                                        )
                                    }
                                    BuildTileKind::BuildNuke(_) => format!(
                                        "{}{hk_hint} (${})\nLeft-click: +1 | Shift: +5 | Ctrl+Click: +10 | Right-click: Cancel",
                                        tile.full_name, tile.cost
                                    ),
                                    BuildTileKind::BuildAntiNuke(_) => format!(
                                        "{}{hk_hint} (${})\nIntercepts incoming nuclear missiles\nLeft-click: +1 | Shift: +5 | Ctrl+Click: +10 | Right-click: Cancel",
                                        tile.full_name, tile.cost
                                    ),
                                    BuildTileKind::LaunchNuke => {
                                        kb.tooltip_for(KeyAction::LaunchNuke)
                                    }
                                    BuildTileKind::UseAbility(aid) => {
                                        let mut desc = format!("{}{hk_hint}", tile.full_name);
                                        if let Some(ab) = runner.world.ability(aid) {
                                            #[allow(clippy::cast_precision_loss)]
                                            let cd_s = ab.cooldown_ticks as f32 / SIM_TICK_HZ as f32;
                                            if ab.energy_cost > 0 {
                                                let _ = write!(desc, "\nCost: ${}", ab.energy_cost);
                                            }
                                            if cd_s > 0.0 {
                                                let _ = write!(desc, "  |  Cooldown: {cd_s:.1}s");
                                            }
                                            if ab.range > Fixed::ZERO {
                                                let _ = write!(
                                                    desc,
                                                    "  |  Range: {:.1}t",
                                                    ab.range.to_f32()
                                                );
                                            }
                                        }
                                        if let Some(rem) = tile.cooldown_secs {
                                            let _ = write!(desc, "\nRecharging: {rem:.1}s remaining");
                                        }
                                        desc
                                    }
                                    BuildTileKind::ModularInstall(_, _, _)
                                    | BuildTileKind::ModularUpgrade(_, _, _)
                                    | BuildTileKind::ModularReclaim(_, _)
                                    | BuildTileKind::ModularCancel(_, _)
                                    | BuildTileKind::ModularBuildInterceptor(_, _)
                                    | BuildTileKind::ModularToggleAntiNuke(_, _) => {
                                        if tile.cost > 0 {
                                            format!("{}{hk_hint}\nCost: ${}", tile.full_name, tile.cost)
                                        } else {
                                            format!("{}{hk_hint}", tile.full_name)
                                        }
                                    }
                                };
                                let resp = draw_build_grid_tile(
                                    ctx,
                                    ui,
                                    &tile,
                                    viewer_color_idx,
                                    affordable,
                                    accent,
                                    tile_w,
                                )
                                .on_hover_text(tip);
                                if first_tile_rect.is_none() {
                                    first_tile_rect = Some(resp.rect);
                                }

                                if !is_read_only && resp.clicked() {
                                    let _ = execute_build_tile_action(
                                        runner,
                                        tile.kind,
                                        shift_held,
                                        ctrl_held,
                                        audio,
                                    );
                                } else if !is_read_only && resp.secondary_clicked() {
                                    match tile.kind {
                                        BuildTileKind::ProduceUnit(utype) => {
                                            let cancel_cmds = runner.input.cancel_factory_production(
                                                &runner.world,
                                                utype,
                                                shift_held,
                                                ctrl_held,
                                            );
                                            if !cancel_cmds.is_empty() {
                                                runner.enqueue_commands(cancel_cmds);
                                                audio.trigger(SfxCue::UiClick);
                                            }
                                        }
                                        BuildTileKind::UpgradeTo(target_type) => {
                                            let mut cancelled = false;
                                            for &sid in &selected {
                                                if runner.world.unit(sid).is_some_and(|u| {
                                                    runner.input.can_control_unit(&runner.world, u)
                                                        && u.upgrade.is_some_and(|upg| {
                                                            upg.target_type == target_type
                                                        })
                                                }) {
                                                    runner.enqueue_command(SimCommand::Player {
                                                        player: runner.input.local_player,
                                                        command: PlayerCommand::CancelWorkAction {
                                                            factory: sid,
                                                            action: CancelWorkTarget::Upgrade(
                                                                target_type,
                                                            ),
                                                        },
                                                    });
                                                    cancelled = true;
                                                }
                                            }
                                            if cancelled {
                                                audio.trigger(SfxCue::UiClick);
                                            }
                                        }
                                        BuildTileKind::BuildNuke(silo) => {
                                            if cancel_pending_ordnance_or_notify(
                                                runner, silo, false, batch_qty,
                                            ) {
                                                audio.trigger(SfxCue::UiClick);
                                            }
                                        }
                                        BuildTileKind::BuildAntiNuke(launcher) => {
                                            if cancel_pending_ordnance_or_notify(
                                                runner, launcher, true, batch_qty,
                                            ) {
                                                audio.trigger(SfxCue::UiClick);
                                            }
                                        }
                                        BuildTileKind::ModularBuildInterceptor(spider, slot_idx) => {
                                            let cancelable = runner
                                                .world
                                                .unit(spider)
                                                .filter(|u| {
                                                    runner.input.can_control_unit(&runner.world, u)
                                                        && usize::from(slot_idx)
                                                            < u.modular_slot_children.len()
                                                })
                                                .map_or(0_u16, |u| {
                                                    let s_idx = usize::from(slot_idx);
                                                    let world_q = i32::try_from(
                                                        u.modular_slot_children[s_idx]
                                                            .work_queue
                                                            .iter()
                                                            .filter(|i| {
                                                                i.kind
                                                                    == rw_sim::ModularSlotQueueKind::BuildInterceptor
                                                            })
                                                            .count(),
                                                    )
                                                    .unwrap_or(0);
                                                    let pending = pending_modular_slot_ops(
                                                        runner,
                                                        spider,
                                                        slot_idx,
                                                        u.modular_slot_work[s_idx].completed,
                                                    );
                                                    u16::try_from(
                                                        world_q
                                                            .saturating_add(
                                                                pending.pending_interceptors_delta,
                                                            )
                                                            .max(0),
                                                    )
                                                    .unwrap_or(0)
                                                })
                                                .min(batch_qty);
                                            if cancelable > 0 {
                                                for _ in 0..cancelable {
                                                    runner.queue_modular_slot_action(
                                                        spider,
                                                        slot_idx,
                                                        ModularSlotAction::CancelKind(
                                                            rw_types::ModularSlotCancelKind::BuildInterceptor,
                                                        ),
                                                    );
                                                }
                                                audio.trigger(SfxCue::UiClick);
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        });
                    }
                }

                // ── Part 2b: Dynamic Production Queue, Build/Upgrade, Modules, Ordnance & Cargo ──
                // Placed BELOW the 3-column icon grid so rapid-clicking queue tiles NEVER shifts them under the cursor!
                if unit.under_construction && unit.build_time_ticks > 0 {
                    #[allow(clippy::cast_precision_loss)]
                    let frac =
                        (unit.build_progress as f32 / unit.build_time_ticks as f32).clamp(0.0, 1.0);
                    rw_slim_bar(
                        ui,
                        frac,
                        accent_amber,
                        11.0,
                        &format!("Building  {:.0}%", frac * 100.0),
                    );
                }
                if let Some(upgr) = unit.upgrade {
                    #[allow(clippy::cast_precision_loss)]
                    let frac = if upgr.total_ticks > 0 {
                        (upgr.progress_ticks as f32 / upgr.total_ticks as f32).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let is_reverting = profile
                        .revert_to
                        .is_some_and(|(base_ty, _)| base_ty == upgr.target_type);
                    let (bar_color, bar_label) = if unit.under_construction {
                        (accent_acid, String::from("Upgrade Queued"))
                    } else if is_reverting {
                        (accent_amber, format!("Reverting  {:.0}%", frac * 100.0))
                    } else {
                        (accent_acid, format!("Upgrading  {:.0}%", frac * 100.0))
                    };
                    rw_slim_bar(ui, frac, bar_color, 11.0, &bar_label);
                }

                if profile.max_module_slots > 0 {
                    let used = unit.modular_slots_used;
                    let max_s = profile.max_module_slots;
                    let frac = (f32::from(used) / f32::from(max_s.max(1))).clamp(0.0, 1.0);
                    rw_slim_bar(
                        ui,
                        frac,
                        accent_cyan,
                        11.0,
                        &format!("Modules  {used} / {max_s}"),
                    );
                    let mut bonuses = Vec::new();
                    if unit.modular_bonus_income != 0 {
                        let eff_mod_income = effective_unit_income_per_sec(
                            Some(&runner.world),
                            runner.active_viewer_player(),
                            runner.active_viewer_team(),
                            unit.modular_bonus_income,
                            0,
                        );
                        if eff_mod_income > 0 {
                            bonuses.push(format!("+${eff_mod_income}/s"));
                        } else if eff_mod_income < 0 {
                            bonuses.push(format!("-${}/s", eff_mod_income.unsigned_abs()));
                        }
                    }
                    if unit.modular_damage_bonus_pct > 0 {
                        bonuses.push(format!("+{}% Damage", unit.modular_damage_bonus_pct));
                    }
                    if unit.modular_turret_count > 0 {
                        bonuses.push(format!("Turret ×{}", unit.modular_turret_count));
                    }
                    if unit.modular_aa_count > 0 {
                        bonuses.push(format!("Anti-Air ×{}", unit.modular_aa_count));
                    }
                    let max_s_idx = usize::from(profile.max_module_slots).min(6);
                    let shield_gen_cnt = (0..max_s_idx)
                        .filter(|&i| {
                            unit.modular_slots[i].kind == ModularSlotKind::ShieldGen
                                && unit.modular_slot_work[i].completed
                        })
                        .count();
                    if shield_gen_cnt > 0 {
                        let regen: f32 = (0..max_s_idx)
                            .filter(|&i| unit.modular_slot_work[i].completed)
                            .map(|i| {
                                unit.modular_slots[i]
                                    .kind
                                    .effective_shield_regen_per_sec()
                                    .to_f32()
                            })
                            .sum();
                        bonuses.push(format!("Shield Gen ×{shield_gen_cnt} (+{regen:.0}/s)"));
                    }
                    if unit.modular_has_laser {
                        bonuses.push(String::from("Laser Def"));
                    }
                    if unit.modular_has_anti_nuke {
                        bonuses.push(String::from("Anti-Nuke"));
                    }
                    if unit.modular_has_blink {
                        bonuses.push(String::from("Blink"));
                    }
                    if unit.modular_speed_modules > 0 {
                        bonuses.push(format!("Speed ×{}", unit.modular_speed_modules));
                    }
                    if !bonuses.is_empty() {
                        ui.label(
                            RichText::new(bonuses.join(" · "))
                                .size(9.5)
                                .color(accent_acid),
                        );
                    }
                }

                let active_anti_nuke_spec = profile
                    .anti_nuke_spec
                    .or_else(|| unit.modular_has_anti_nuke.then_some(MODULAR_SPIDER_ANTI_NUKE_SPEC));
                if let Some(an_spec) = active_anti_nuke_spec {
                    let stored = unit.stored_anti_nukes;
                    // P2CU-038: Scale Anti-Nuke denominator and `[Offline]` strictly across completed slots!
                    let completed_an_slots = if profile.max_module_slots > 0
                        && profile.anti_nuke_spec.is_none()
                    {
                        let max_s = usize::from(profile.max_module_slots).min(6);
                        let cnt = (0..max_s)
                            .filter(|&i| {
                                unit.modular_slots[i].kind == ModularSlotKind::AntiNuke
                                    && unit.modular_slot_work[i].completed
                            })
                            .count();
                        u8::try_from(cnt).unwrap_or(1).max(1)
                    } else {
                        1
                    };
                    let max_stored = an_spec
                        .max_stored
                        .max(1)
                        .saturating_mul(u16::from(completed_an_slots));
                    let any_an_offline = profile.max_module_slots > 0 && {
                        let max_s = usize::from(profile.max_module_slots).min(6);
                        let sel_i = usize::from(runner.input.selected_modular_slot)
                            .min(max_s.saturating_sub(1));
                        let sel_offline = unit.modular_slots[sel_i].kind == ModularSlotKind::AntiNuke
                            && unit.modular_slot_work[sel_i].completed
                            && unit.modular_slot_children[sel_i].anti_nuke_disabled;
                        let mut completed_an_iter = (0..max_s)
                            .filter(|&i| {
                                unit.modular_slots[i].kind == ModularSlotKind::AntiNuke
                                    && unit.modular_slot_work[i].completed
                            })
                            .peekable();
                        let all_completed_offline = completed_an_iter.peek().is_some()
                            && completed_an_iter
                                .all(|i| unit.modular_slot_children[i].anti_nuke_disabled);
                        sel_offline || all_completed_offline
                    };
                    let offline_suffix = if any_an_offline { "  [Offline]" } else { "" };
                    ui.label(
                        RichText::new(format!(
                            "Anti-Nuke: {stored}/{max_stored}  (Queued: {}){offline_suffix}",
                            unit.anti_nuke_build_queue
                        ))
                        .size(10.5)
                        .color(if any_an_offline {
                            accent_amber
                        } else {
                            accent_cyan
                        }),
                    );
                    if unit.anti_nuke_build_queue > 0 && an_spec.build_ticks > 0 {
                        #[allow(clippy::cast_precision_loss)]
                        let frac = (unit.anti_nuke_build_progress as f32
                            / an_spec.build_ticks as f32)
                            .clamp(0.0, 1.0);
                        rw_slim_bar(
                            ui,
                            frac,
                            accent_cyan,
                            10.0,
                            &format!("Building Interceptor  {:.0}%", frac * 100.0),
                        );
                    }
                }

                if let Some(nuke_spec) = profile.nuke_spec {
                    let max_stored = nuke_spec.max_stored.max(1);
                    ui.label(
                        RichText::new(format!(
                            "Nukes: {}/{max_stored}  (Queued: {})",
                            unit.stored_nukes, unit.nuke_build_queue
                        ))
                        .size(10.5)
                        .color(accent_magenta),
                    );
                    if unit.nuke_build_queue > 0 && nuke_spec.build_ticks > 0 {
                        #[allow(clippy::cast_precision_loss)]
                        let frac = (unit.nuke_build_progress as f32 / nuke_spec.build_ticks as f32)
                            .clamp(0.0, 1.0);
                        rw_slim_bar(
                            ui,
                            frac,
                            accent_magenta,
                            10.0,
                            &format!("Arming Nuke  {:.0}%", frac * 100.0),
                        );
                    }
                }

                if profile.transport_capacity > 0 {
                    let used_slots = crate::snapshot_bridge::occupied_slots(&runner.world, &unit);
                    ui.label(
                        RichText::new(format!(
                            "Cargo: {used_slots}/{} slots ({} units)",
                            profile.transport_capacity,
                            unit.passengers.len()
                        ))
                        .size(10.0)
                        .color(text_muted),
                    );
                    if !unit.passengers.is_empty() {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                            for &pid in unit.passengers.iter().take(6) {
                                let Some(pu) = runner.world.unit(pid) else {
                                    continue;
                                };
                                let p_code = runner
                                    .world
                                    .registry()
                                    .unit(pu.unit_type)
                                    .map_or("tank", |pr| pr.code_name.as_str());
                                let p_tip = format_unit_stat_tooltip(
                                    runner,
                                    pu.unit_type,
                                    None,
                                    Some(&format!("Passenger HP: {}/{}", pu.hp, pu.max_hp)),
                                );
                                let p_col_idx =
                                    team_color_index_in_config(runner.world.config(), pu.team);
                                let _ = draw_selection_mini_tile(
                                    ctx,
                                    ui,
                                    pu,
                                    p_code,
                                    p_col_idx,
                                    false,
                                    false,
                                )
                                .on_hover_text(p_tip);
                            }
                            if unit.passengers.len() > 6 {
                                ui.label(
                                    RichText::new(format!("+{}", unit.passengers.len() - 6))
                                        .monospace()
                                        .size(10.0)
                                        .color(accent_amber),
                                );
                            }
                        });
                    }
                }

                if !unit.production_queue.is_empty() {
                    let front = unit.production_queue[0];
                    // P2CU-140: Avoid rendering a duplicate "Producing ..." progress bar when
                    // the front queue item is an upgrade already shown by the "Upgrading" bar!
                    if !(front.is_upgrade && unit.upgrade.is_some()) {
                        #[allow(clippy::cast_precision_loss)]
                        let pfrac = if front.total_ticks > 0 {
                            (front.progress_ticks as f32 / front.total_ticks as f32).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let front_name = runner.world.registry().unit(front.unit_type).map_or_else(
                            || String::from("Unit"),
                            |p| primary_unit_name(&p.display_name).to_string(),
                        );
                        rw_slim_bar(
                            ui,
                            pfrac,
                            accent_cyan,
                            11.0,
                            &format!("Producing {front_name}  {:.0}%", pfrac * 100.0),
                        );
                    }

                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
                        for (slot_idx, item) in unit.production_queue.iter().take(6).enumerate() {
                            let item_code = runner
                                .world
                                .registry()
                                .unit(item.unit_type)
                                .map_or("tank", |p| p.code_name.as_str());
                            let q_tip = if item.is_upgrade {
                                format_unit_stat_tooltip_with_cost(
                                    runner,
                                    item.unit_type,
                                    None,
                                    Some("Right-click to cancel queued upgrade (100% refund)"),
                                    Some(item.paid_credits),
                                )
                            } else {
                                format_unit_stat_tooltip(
                                    runner,
                                    item.unit_type,
                                    None,
                                    Some("Right-click to cancel queued unit (100% refund)"),
                                )
                            };
                            let (qrect, qresp) =
                                ui.allocate_exact_size(Vec2::new(28.0, 26.0), Sense::click());
                            let qp = ui.painter();
                            qp.rect_filled(
                                qrect,
                                CornerRadius::same(2),
                                Color32::from_rgba_unmultiplied(16, 24, 36, 232),
                            );
                            paint_unit_thumbnail(
                                ctx,
                                qp,
                                qrect.shrink(2.0),
                                item_code,
                                unit_color_idx,
                                Color32::WHITE,
                            );
                            qp.rect_stroke(
                                qrect,
                                CornerRadius::same(2),
                                Stroke::new(
                                    1.0,
                                    if slot_idx == 0 {
                                        accent_cyan
                                    } else {
                                        accent_amber.gamma_multiply(0.75)
                                    },
                                ),
                                StrokeKind::Inside,
                            );
                            let chip = qresp.on_hover_text(q_tip);
                            if !is_read_only && chip.secondary_clicked() {
                                let action = if item.is_upgrade {
                                    rw_types::CancelWorkTarget::Upgrade(item.unit_type)
                                } else {
                                    rw_types::CancelWorkTarget::ProduceUnit(item.unit_type)
                                };
                                runner.enqueue_command(SimCommand::Player {
                                    player: runner.input.local_player,
                                    command: PlayerCommand::CancelWorkAction {
                                        factory: unit.id,
                                        action,
                                    },
                                });
                                audio.trigger(SfxCue::UiClick);
                            }
                        }
                        if unit.production_queue.len() > 6 {
                            ui.label(
                                RichText::new(format!("+{}", unit.production_queue.len() - 6))
                                    .monospace()
                                    .size(10.0)
                                    .color(accent_amber),
                            );
                        }
                    });
                }

                // ── Part 3: Clean Plain-English Unit Orders (hidden in Replay & Observer mode) ──
                if !is_read_only {
                    let has_any_orders = has_mobile
                        || has_armed_structure
                        || has_builder
                        || has_upgradeable
                        || has_transport
                        || has_loadable_cargo
                        || has_surfaceable_sub
                        || has_producer
                        || has_sellable_structure
                        || has_revertible_structure
                        || has_cancellable_action
                        || (effective_nukes_enabled(runner) && has_nuke_silo);

                    if has_any_orders {
                        ui.separator();
                        let half_w = ((inner_w - 4.0) * 0.5).floor();
                        let order_sz = Vec2::new(half_w, 22.0);
                        let full_sz = Vec2::new(inner_w, 22.0);

                        // Mobile movement & combat orders (plain English)
                        if has_mobile {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                                if has_attacker
                                    && rw_order_button(
                                        ui,
                                        "Attack Move",
                                        &kb.badge_text(KeyAction::AttackMove),
                                        accent_magenta,
                                        runner.input.mode == CommandMode::AttackMove,
                                        order_sz,
                                    )
                                    .on_hover_text(kb.tooltip_for(KeyAction::AttackMove))
                                    .clicked()
                                {
                                    runner.input.mode = CommandMode::AttackMove;
                                    runner.input.patrol_points_placed = 0;
                                    audio.trigger(SfxCue::UiClick);
                                }
                                if rw_order_button(
                                    ui,
                                    "Stop",
                                    &kb.badge_text(KeyAction::Stop),
                                    accent_amber,
                                    false,
                                    order_sz,
                                )
                                .on_hover_text(kb.tooltip_for(KeyAction::Stop))
                                .clicked()
                                {
                                    if let Some(cmd) = runner.input.issue_stop() {
                                        runner.enqueue_command(cmd);
                                    }
                                    audio.trigger(SfxCue::UiClick);
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                                if rw_order_button(
                                    ui,
                                    "Patrol",
                                    &kb.badge_text(KeyAction::Patrol),
                                    accent_cyan,
                                    runner.input.mode == CommandMode::Patrol,
                                    order_sz,
                                )
                                .on_hover_text(kb.tooltip_for(KeyAction::Patrol))
                                .clicked()
                                {
                                    runner.input.mode = CommandMode::Patrol;
                                    runner.input.patrol_points_placed = 0;
                                    audio.trigger(SfxCue::UiClick);
                                }
                                if rw_order_button(
                                    ui,
                                    "Guard",
                                    &kb.badge_text(KeyAction::Guard),
                                    accent_cyan,
                                    runner.input.mode == CommandMode::Guard,
                                    order_sz,
                                )
                                .on_hover_text(kb.tooltip_for(KeyAction::Guard))
                                .clicked()
                                {
                                    runner.input.mode = CommandMode::Guard;
                                    audio.trigger(SfxCue::UiClick);
                                }
                            });
                        } else if has_armed_structure
                            && rw_order_button(
                                ui,
                                "Stop Firing",
                                &kb.badge_text(KeyAction::Stop),
                                accent_amber,
                                false,
                                full_sz,
                            )
                            .on_hover_text(kb.tooltip_for(KeyAction::Stop))
                            .clicked()
                        {
                            if let Some(cmd) = runner.input.issue_stop() {
                                runner.enqueue_command(cmd);
                            }
                            audio.trigger(SfxCue::UiClick);
                        }

                        // Contextual capability orders in crisp 2-column plain-English layout
                        let has_contextual = has_builder
                            || has_upgradeable
                            || has_transport
                            || has_loadable_cargo
                            || has_surfaceable_sub
                            || has_producer
                            || has_sellable_structure
                            || has_revertible_structure
                            || has_cancellable_action
                            || (effective_nukes_enabled(runner) && has_nuke_silo);
                        if has_contextual {
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                                ui.set_max_width(inner_w + 1.0);
                                if has_builder {
                                    if rw_order_button(
                                        ui,
                                        "Repair",
                                        &kb.badge_text(KeyAction::Repair),
                                        accent_acid,
                                        runner.input.mode == CommandMode::Repair,
                                        order_sz,
                                    )
                                    .on_hover_text(kb.tooltip_for(KeyAction::Repair))
                                    .clicked()
                                    {
                                        runner.input.mode = CommandMode::Repair;
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                    if rw_order_button(
                                        ui,
                                        "Reclaim",
                                        &kb.badge_text(KeyAction::Reclaim),
                                        accent_amber,
                                        runner.input.mode == CommandMode::Reclaim,
                                        order_sz,
                                    )
                                    .on_hover_text(kb.tooltip_for(KeyAction::Reclaim))
                                    .clicked()
                                    {
                                        runner.input.mode = CommandMode::Reclaim;
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                }
                                if has_loadable_cargo
                                    && rw_order_button(
                                        ui,
                                        "Load",
                                        &kb.badge_text(KeyAction::LoadTransport),
                                        accent_cyan,
                                        runner.input.mode == CommandMode::LoadTransport,
                                        order_sz,
                                    )
                                    .on_hover_text(kb.tooltip_for(KeyAction::LoadTransport))
                                    .clicked()
                                {
                                    runner.input.mode = CommandMode::LoadTransport;
                                    audio.trigger(SfxCue::UiClick);
                                }
                                if has_transport
                                    && rw_order_button(
                                        ui,
                                        "Unload",
                                        &kb.badge_text(KeyAction::UnloadTransport),
                                        accent_cyan,
                                        runner.input.mode == CommandMode::UnloadTransport,
                                        order_sz,
                                    )
                                    .on_hover_text(kb.tooltip_for(KeyAction::UnloadTransport))
                                    .clicked()
                                {
                                    runner.input.mode = CommandMode::UnloadTransport;
                                    audio.trigger(SfxCue::UiClick);
                                }
                                if has_active_unload
                                    && rw_order_button(
                                        ui,
                                        "Cancel Unload",
                                        "",
                                        accent_amber,
                                        true,
                                        order_sz,
                                    )
                                    .on_hover_text(
                                        "Cancel active disembark without clearing movement route",
                                    )
                                    .clicked()
                                {
                                    let cmds = runner
                                        .input
                                        .issue_cancel_unload_transport(&runner.world);
                                    if !cmds.is_empty() {
                                        runner.enqueue_commands(cmds);
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                } else if has_loaded_transport
                                    && rw_order_button(
                                        ui,
                                        "Unload Now",
                                        "",
                                        accent_acid,
                                        false,
                                        order_sz,
                                    )
                                    .on_hover_text(
                                        "Disembark passengers immediately or while moving (preserves waypoints; double-tap Unload hotkey)",
                                    )
                                    .clicked()
                                {
                                    let cmds =
                                        runner.input.issue_unload_transport_now(&runner.world);
                                    if !cmds.is_empty() {
                                        runner.enqueue_commands(cmds);
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                }
                                if has_surfaceable_sub {
                                    let sub_lbl = if any_sub_submerged {
                                        "Surface"
                                    } else {
                                        "Submerge"
                                    };
                                    if rw_order_button(
                                        ui,
                                        sub_lbl,
                                        &kb.badge_text(KeyAction::ToggleSubmerge),
                                        accent_cyan,
                                        any_sub_submerged,
                                        order_sz,
                                    )
                                    .on_hover_text(kb.tooltip_for(KeyAction::ToggleSubmerge))
                                    .clicked()
                                    {
                                        let cmds = runner.input.issue_toggle_submerge(&runner.world);
                                        if !cmds.is_empty() {
                                            runner.enqueue_commands(cmds);
                                            audio.trigger(SfxCue::UiClick);
                                        }
                                    }
                                }
                                if has_producer {
                                    if rw_order_button(
                                        ui,
                                        "Set Rally",
                                        &kb.badge_text(KeyAction::SetRally),
                                        accent_cyan,
                                        runner.input.mode == CommandMode::SetRally,
                                        order_sz,
                                    )
                                    .on_hover_text(kb.tooltip_for(KeyAction::SetRally))
                                    .clicked()
                                    {
                                        runner.input.mode = CommandMode::SetRally;
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                    let (mode_lbl, mode_col) = match runner.input.active_rally_mode {
                                        RallyMode::Move => ("Rally: Move", accent_cyan),
                                        RallyMode::AttackMove => ("Rally: Attack", accent_magenta),
                                        RallyMode::Patrol => ("Rally: Patrol", accent_amber),
                                    };
                                    if rw_order_button(
                                        ui,
                                        mode_lbl,
                                        "",
                                        mode_col,
                                        runner.input.active_rally_mode != RallyMode::Move,
                                        order_sz,
                                    )
                                    .on_hover_text(
                                        "Cycle Factory Rally Order: Move / Attack-Move / Patrol",
                                    )
                                    .clicked()
                                    {
                                        let _ = runner.input.cycle_rally_mode();
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                }
                                if has_upgradeable
                                    && rw_order_button(
                                        ui,
                                        "Upgrade",
                                        &kb.badge_text(KeyAction::Upgrade),
                                        accent_acid,
                                        false,
                                        order_sz,
                                    )
                                    .on_hover_text(kb.tooltip_for(KeyAction::Upgrade))
                                    .clicked()
                                {
                                    // P2CU-035: Route Part 3 "Upgrade" through `eligible_upgrade_commands`
                                    // so tech caps, active upgrades, queue caps, and projected credits are enforced!
                                    let mut cmds = Vec::new();
                                    let mut seen_targets = Vec::new();
                                    for &uid in &selected {
                                        if let Some(u) = runner.world.unit(uid)
                                            && let Some(&target) = runner
                                                .world
                                                .unit_profile(u.unit_type)
                                                .upgrade_to
                                                .first()
                                            && !seen_targets.contains(&target)
                                        {
                                            seen_targets.push(target);
                                            cmds.extend(eligible_upgrade_commands(runner, target));
                                        }
                                    }
                                    if cmds.is_empty() {
                                        audio.trigger(SfxCue::ErrorAlert);
                                    } else {
                                        runner.enqueue_commands(cmds);
                                        audio.trigger(SfxCue::BuildConfirm);
                                    }
                                }
                                if has_sellable_structure
                                    && rw_order_button(
                                        ui,
                                        "Sell",
                                        &kb.badge_text(KeyAction::SellStructure),
                                        accent_magenta,
                                        false,
                                        order_sz,
                                    )
                                    .on_hover_text(kb.tooltip_for(KeyAction::SellStructure))
                                    .clicked()
                                {
                                    let cmds = runner
                                        .input
                                        .issue_sell_or_revert_selected(&runner.world, false);
                                    if !cmds.is_empty() {
                                        runner.enqueue_commands(cmds);
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                }
                                if has_revertible_structure {
                                    let revert_shortcut = kb.revert_shortcut_label();
                                    if rw_order_button(
                                        ui,
                                        "Revert",
                                        &revert_shortcut,
                                        accent_amber,
                                        false,
                                        order_sz,
                                    )
                                    .on_hover_text(format!(
                                        "Revert specialized structure to base tier [{revert_shortcut}]"
                                    ))
                                    .clicked()
                                    {
                                        let cmds = runner
                                            .input
                                            .issue_sell_or_revert_selected(&runner.world, true);
                                        if !cmds.is_empty() {
                                            runner.enqueue_commands(cmds);
                                            audio.trigger(SfxCue::UiClick);
                                        }
                                    }
                                }
                                if has_cancellable_action
                                    && rw_order_button(
                                        ui,
                                        "Cancel",
                                        &kb.badge_text(KeyAction::CancelAction),
                                        accent_amber,
                                        false,
                                        order_sz,
                                    )
                                    .on_hover_text(kb.tooltip_for(KeyAction::CancelAction))
                                    .clicked()
                                {
                                    let cmds =
                                        runner.input.issue_cancel_action_selected(&runner.world);
                                    if !cmds.is_empty() {
                                        runner.enqueue_commands(cmds);
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                }
                                if effective_nukes_enabled(runner)
                                    && has_nuke_silo
                                    && rw_order_button(
                                        ui,
                                        "Launch Nuke",
                                        &kb.badge_text(KeyAction::LaunchNuke),
                                        accent_magenta,
                                        runner.input.mode == CommandMode::NukeTarget,
                                        order_sz,
                                    )
                                    .on_hover_text(kb.tooltip_for(KeyAction::LaunchNuke))
                                    .clicked()
                                {
                                    runner.input.mode = CommandMode::NukeTarget;
                                    audio.trigger(SfxCue::NukeWarning);
                                }
                            });
                        }
                    }
                }
                        });
                });
            });
        });

    paint_cyber_corner_hints(ctx, area_resp.response.rect, accent_cyan);
    (Some(area_resp.response.rect), first_tile_rect)
}

/// Computed non-overlapping top-center banner anchor & max width.
#[derive(Copy, Clone, Debug)]
struct TopCenterBannerSlot {
    pos: Pos2,
    max_width: f32,
}

/// Computes a strictly non-overlapping top-center slot clearing top-left (`micro`/`fps`/minimap),
/// top-right (`resources`), Replay bar, Sandbox panel, and Right Sidebar across `640x400..1920x1080`.
#[allow(clippy::too_many_arguments)]
fn compute_top_center_banner_slot(
    _screen_rect: Rect,
    top_left_edge: f32,
    top_right_edge: f32,
    minimap_rect: Rect,
    right_cluster_min_x: f32,
    below_top_y: f32,
    has_replay_bar: bool,
    force_below_top: bool,
    stacked_min_y: Option<f32>,
) -> TopCenterBannerSlot {
    let top_gap_left = top_left_edge + 6.0;
    let top_gap_right = top_right_edge - 6.0;
    let top_gap_w = top_gap_right - top_gap_left;

    // Prefer top-center slot between top bars when unobstructed and wide enough.
    if !force_below_top && !has_replay_bar && stacked_min_y.is_none() && top_gap_w >= 210.0 {
        let max_w = (top_gap_w - 8.0).clamp(180.0, 460.0);
        let center_x = f32::midpoint(top_gap_left, top_gap_right);
        let x =
            (center_x - max_w * 0.5).clamp(top_gap_left, (top_gap_right - max_w).max(top_gap_left));
        return TopCenterBannerSlot {
            pos: Pos2::new(x, HUD_MARGIN + 2.0),
            max_width: max_w,
        };
    }

    // Drop cleanly below the top-bar row (and below any stacked pill), clearing minimap and right sidebars.
    let mut y = below_top_y.max(stacked_min_y.unwrap_or(0.0));
    let mut left_bound = if y < minimap_rect.max.y + 6.0 {
        minimap_rect.max.x + 6.0
    } else {
        HUD_MARGIN
    };
    let mut avail_w = right_cluster_min_x - 6.0 - left_bound;
    if avail_w < 176.0 && y < minimap_rect.max.y + 6.0 {
        // On ultra-compact widths with both Minimap and Sandbox+Sidebar open, drop cleanly below minimap!
        y = (minimap_rect.max.y + 6.0).max(stacked_min_y.unwrap_or(0.0));
        left_bound = HUD_MARGIN;
        avail_w = right_cluster_min_x - 6.0 - left_bound;
    }
    let right_bound = (right_cluster_min_x - 6.0).max(left_bound + 120.0);
    let max_w = avail_w.clamp(120.0, 480.0);
    let center_x = f32::midpoint(left_bound, right_bound);
    let x = (center_x - max_w * 0.5).clamp(left_bound, (right_bound - max_w).max(left_bound));
    TopCenterBannerSlot {
        pos: Pos2::new(x, y),
        max_width: max_w,
    }
}

/// Top-center Survival Wave countdown, arrival announcement, and next-wave preview pill.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_survival_wave_banner(
    ctx: &Context,
    surv: &rw_sim::SurvivalState,
    sim_clock_ms: i32,
    next_preview: Option<&str>,
    accent_cyan: Color32,
    accent_amber: Color32,
    pos: Pos2,
    max_width: f32,
) -> Rect {
    let danger = rgba8_to_color32(CYBERPUNK_HUD.alert_danger);
    let inner_max_w = (max_width - 14.0).max(106.0);
    let (headline, subtitle, border_col) = if surv.defeated {
        (
            format!("Survival Defeat — Reached Wave {}", surv.wave_number),
            None,
            danger,
        )
    } else if surv.banner_ticks > 0.0
        && let Some(summary) = surv.last_wave_summary.as_deref()
    {
        (
            format!("- Wave {} -", surv.wave_number),
            Some(summary.to_owned()),
            accent_amber,
        )
    } else if surv.custom_mode {
        // P2CU-040: In custom `survivalWaves` mode, compute authoritative countdown from
        // `sim_clock_ms` against `next_custom_wave().activate_sec` and honor `no_timer` / completion!
        match surv.next_custom_wave() {
            None => (
                format!("Wave {} · All Waves Spawned", surv.wave_number),
                None,
                accent_cyan,
            ),
            Some(cw) if cw.no_timer => (
                if surv.wave_number > 0 {
                    format!("Survival · Wave {}", surv.wave_number)
                } else {
                    String::from("Survival Mode")
                },
                next_preview.map(|p| format!("Incoming: {p}")),
                accent_cyan,
            ),
            Some(cw) => {
                let target_ms = cw.activate_sec.saturating_mul(1_000);
                let rem_ms = target_ms.saturating_sub(sim_clock_ms).max(0);
                let secs = u32::try_from((rem_ms + 999) / 1_000).unwrap_or(0);
                let mins = secs / 60;
                let rem = secs % 60;
                let next_wave = surv.wave_number.saturating_add(1);
                let head = if surv.wave_number > 0 {
                    format!(
                        "Wave {} · Next Wave {} in {mins}:{rem:02}",
                        surv.wave_number, next_wave
                    )
                } else {
                    format!("Survival · Wave 1 in {mins}:{rem:02}")
                };
                (
                    head,
                    next_preview.map(|p| format!("Incoming: {p}")),
                    accent_cyan,
                )
            }
        }
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped non-negative countdown seconds fit comfortably in u32"
        )]
        let secs = (surv.timer_ticks.max(0.0) / 60.0).ceil() as u32;
        let mins = secs / 60;
        let rem = secs % 60;
        let next_wave = surv.wave_number.saturating_add(1);
        let head = if surv.wave_number > 0 {
            format!(
                "Wave {} · Next Wave {} in {mins}:{rem:02}",
                surv.wave_number, next_wave
            )
        } else {
            format!("Survival · Wave 1 in {mins}:{rem:02}")
        };
        (
            head,
            next_preview.map(|p| format!("Incoming: {p}")),
            accent_cyan,
        )
    };
    let area_resp = egui::Area::new(egui::Id::unique("rw_survival_wave_banner"))
        .order(Order::Middle)
        .interactable(false)
        .fixed_pos(pos)
        .show(ctx, |ui| {
            rw_hud_frame(border_col.gamma_multiply(0.92), 4).show(ui, |ui| {
                ui.set_max_width(inner_max_w);
                ui.add(
                    egui::Label::new(
                        RichText::new(headline)
                            .strong()
                            .size(11.5)
                            .color(border_col),
                    )
                    .wrap(),
                );
                if let Some(sub) = subtitle {
                    ui.add(
                        egui::Label::new(
                            RichText::new(sub)
                                .size(10.0)
                                .color(rgba8_to_color32(CYBERPUNK_HUD.text_muted)),
                        )
                        .wrap(),
                    );
                }
            });
        });
    area_resp.response.rect
}

/// Persistent top-center warning pill when the local team has zero builders or factories left.
fn draw_out_of_production_banner(ctx: &Context, pos: Pos2, max_width: f32) -> Rect {
    let danger = rgba8_to_color32(CYBERPUNK_HUD.alert_danger);
    let inner_max_w = (max_width - 14.0).max(120.0);
    let area_resp = egui::Area::new(egui::Id::unique("rw_out_of_production_banner"))
        .order(Order::Middle)
        .interactable(false)
        .fixed_pos(pos)
        .show(ctx, |ui| {
            rw_hud_frame(danger.gamma_multiply(0.92), 4).show(ui, |ui| {
                ui.set_max_width(inner_max_w);
                ui.add(
                    egui::Label::new(
                        RichText::new("Out of Production — No Builders or Factories")
                            .strong()
                            .size(11.0)
                            .color(danger),
                    )
                    .wrap(),
                );
            });
        });
    area_resp.response.rect
}

/// Subtle, compact top-center command mode or Smart-Pathing flank notification pill.
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
fn draw_mp_disconnect_banner(
    ctx: &Context,
    text: &str,
    danger: Color32,
    accent_cyan: Color32,
    accent_amber: Color32,
    pos: Pos2,
    max_width: f32,
    can_reconnect: bool,
    reconnecting: bool,
    can_drop_offline: bool,
    action: &mut HudFrameAction,
    audio: &mut SynthAudioEngine,
    disabled: bool,
) -> Rect {
    let inner_max_w = (max_width - 14.0).max(120.0);
    let area_resp = egui::Area::new(egui::Id::unique("rw_mp_disconnect_banner"))
        .order(Order::Middle)
        .fixed_pos(pos)
        .show(ctx, |ui| {
            ui.add_enabled_ui(!disabled, |ui| {
                rw_hud_frame(danger.gamma_multiply(0.9), 5).show(ui, |ui| {
                    ui.set_max_width(inner_max_w);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                        ui.add(
                            egui::Label::new(RichText::new(text).strong().size(11.5).color(danger))
                                .wrap(),
                        );
                        if reconnecting {
                            neon_badge(ui, "Reconnecting...", accent_amber);
                        } else if can_reconnect
                            && rw_menu_button(
                                ui,
                                "Reconnect",
                                accent_cyan,
                                Vec2::new(88.0_f32.min(inner_max_w), 22.0),
                            )
                            .clicked()
                        {
                            action.reconnect_mp = true;
                            audio.trigger(SfxCue::UiClick);
                        }
                        if can_drop_offline
                            && rw_menu_button(
                                ui,
                                "AI Takeover & Resume",
                                accent_cyan,
                                Vec2::new(148.0_f32.min(inner_max_w), 22.0),
                            )
                            .on_hover_text(
                                "Hand offline peer slots to Medium AI and resume lockstep",
                            )
                            .clicked()
                        {
                            action.ai_takeover_offline_mp = true;
                            audio.trigger(SfxCue::UiClick);
                        }
                        if can_drop_offline
                            && rw_menu_button(
                                ui,
                                "Drop Offline & Resume",
                                accent_amber,
                                Vec2::new(152.0_f32.min(inner_max_w), 22.0),
                            )
                            .clicked()
                        {
                            action.drop_offline_mp = true;
                            audio.trigger(SfxCue::UiClick);
                        }
                    });
                });
            });
        });
    area_resp.response.rect
}

fn draw_top_center_toast(
    ctx: &Context,
    text: &str,
    accent: Color32,
    pos: Pos2,
    max_width: f32,
) -> Rect {
    let inner_max_w = (max_width - 14.0).max(120.0);
    let area_resp = egui::Area::new(egui::Id::unique("rw_tactical_toast"))
        .order(Order::Middle)
        .interactable(false)
        .fixed_pos(pos)
        .show(ctx, |ui| {
            rw_hud_frame(accent.gamma_multiply(0.8), 4).show(ui, |ui| {
                ui.set_max_width(inner_max_w);
                ui.add(
                    egui::Label::new(
                        RichText::new(text)
                            .monospace()
                            .strong()
                            .size(11.0)
                            .color(accent),
                    )
                    .wrap(),
                );
            });
        });
    area_resp.response.rect
}

/// Formats deterministic `60 Hz` ticks as `MM:SS` timecode (`UI-017`).
fn format_ticks_mmss(ticks: u64) -> String {
    let total_secs = ticks / u64::from(SIM_TICK_HZ);
    let mins = total_secs / 60;
    let secs = total_secs % 60;
    format!("{mins:02}:{secs:02}")
}

/// Compact 2-row floating Replay controls bar (only visible in Replay mode):
/// - Row 1: Play/Pause/Restart-at-end, speed (`0.25x..64x`) with live shortcut hints, readable Board selector (`UI-027`).
/// - Row 2: Wide timeline scrubber with current, drag-target preview, and total duration timecodes + coalesced seek (`UI-017`).
/// - Row 3: Fog perspective switcher (`All` / `T1`..`T#`).
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn draw_replay_bar(
    ctx: &Context,
    runner: &mut MatchRunner,
    audio: &mut SynthAudioEngine,
    quality: rw_render::RenderQuality,
    max_width: f32,
    pos_override: Option<Pos2>,
    disabled: bool,
) -> Rect {
    let accent_cyan = rgba8_to_color32(CYBERPUNK_HUD.accent_cyan);
    let accent_amber = rgba8_to_color32(CYBERPUNK_HUD.accent_amber);
    let accent_acid = rgba8_to_color32(CYBERPUNK_HUD.accent_acid);
    let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
    let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

    let participating = runner.participating_teams();
    let kb = runner.input.keybinds.clone();
    let slow_hk = kb.active_hint_label(KeyAction::SpeedDown);
    let fast_hk = kb.active_hint_label(KeyAction::SpeedUp);
    let inner_max_w = (max_width - 16.0).max(240.0);
    let mut area = egui::Area::new(egui::Id::unique("rw_replay_controls")).order(Order::Middle);
    area = if let Some(pos) = pos_override {
        area.fixed_pos(pos)
    } else {
        area.anchor(Align2::CENTER_TOP, Vec2::new(0.0, HUD_MARGIN))
    };
    let area_resp = area.show(ctx, |ui| {
        ui.add_enabled_ui(!disabled, |ui| {
            rw_hud_frame(accent_amber.gamma_multiply(0.8), 4).show(ui, |ui| {
                ui.set_max_width(inner_max_w);
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                    // Row 1: Transport + Speed + Readable Board Metric selector (`UI-017`, `UI-027`, `UI-028`)
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                        ui.label(
                            RichText::new("Replay")
                                .strong()
                                .size(11.5)
                                .color(accent_amber),
                        );
                        let at_end = runner.replay_at_end();
                        let play_label = if at_end {
                            "Restart"
                        } else if runner.replay.paused {
                            "Play"
                        } else {
                            "Pause"
                        };
                        if rw_micro_button(
                            ui,
                            play_label,
                            if at_end { accent_amber } else { accent_cyan },
                            runner.replay.paused || at_end,
                            Vec2::new(52.0, 20.0),
                        )
                        .on_hover_text(if at_end {
                            "Replay reached end — click to restart from 00:00"
                        } else {
                            "Play / Pause replay"
                        })
                        .clicked()
                        {
                            runner.toggle_replay_play_or_restart(quality);
                            audio.trigger(SfxCue::UiClick);
                        }
                        if rw_micro_button(ui, "Reset", accent_amber, false, Vec2::new(42.0, 20.0))
                            .on_hover_text("Restart replay from 00:00 (tick 0)")
                            .clicked()
                        {
                            runner.restart_replay(quality);
                            audio.trigger(SfxCue::UiClick);
                        }
                        if rw_micro_button(ui, "-", accent_acid, false, Vec2::new(18.0, 20.0))
                            .on_hover_text(format!("Slower Replay Speed [{slow_hk}]"))
                            .clicked()
                        {
                            let _ = runner.step_game_speed_slower();
                            audio.trigger(SfxCue::UiClick);
                        }
                        let cur_spd = runner.current_game_speed();
                        let spd_txt = if (cur_spd - cur_spd.round()).abs() < 0.02 {
                            format!("{:.0}x", cur_spd.round())
                        } else {
                            format!("{cur_spd:.2}x")
                        };
                        if rw_micro_button(
                            ui,
                            &spd_txt,
                            accent_acid,
                            (cur_spd - 1.0).abs() > 0.05,
                            Vec2::new(38.0, 20.0),
                        )
                        .on_hover_text("Click to reset replay speed to 1x (0.25x..64x)")
                        .clicked()
                        {
                            let _ = runner.set_game_speed(1.0);
                            audio.trigger(SfxCue::UiClick);
                        }
                        if rw_micro_button(ui, "+", accent_acid, false, Vec2::new(18.0, 20.0))
                            .on_hover_text(format!("Faster Replay Speed [{fast_hk}] (up to 64x)"))
                            .clicked()
                        {
                            let _ = runner.step_game_speed_faster();
                            audio.trigger(SfxCue::UiClick);
                        }

                        // UI-027: Full readable non-truncating Board metric button
                        let lb_short = match runner.leaderboard_metric {
                            LeaderboardMetric::None => "Board: Off",
                            LeaderboardMetric::Income => "Board: Income",
                            LeaderboardMetric::ArmyValue => "Board: Army",
                            LeaderboardMetric::BuildingValue => "Board: Bldgs",
                            LeaderboardMetric::TotalValue => "Board: Total",
                            LeaderboardMetric::Credits => "Board: Credits",
                        };
                        if rw_micro_button(
                            ui,
                            lb_short,
                            accent_cyan,
                            runner.leaderboard_metric != LeaderboardMetric::None,
                            Vec2::new(98.0, 20.0),
                        )
                        .on_hover_text(format!(
                            "Live Replay Leaderboard: {} (click to cycle)",
                            runner.leaderboard_metric.label()
                        ))
                        .clicked()
                        {
                            runner.leaderboard_metric = runner.leaderboard_metric.cycle_next();
                            audio.trigger(SfxCue::UiClick);
                        }
                    });

                    // Row 2: Wide Timeline Scrubber with explicit current / target / total timecodes (`UI-017`)
                    ui.horizontal(|ui| {
                        let total = runner.replay_total_ticks().max(1);
                        let live_tick = runner.world.tick().0.min(total);
                        let mut slider_val = runner
                            .replay
                            .scrub_preview_tick
                            .unwrap_or(live_tick)
                            .min(total);
                        let cur_tc = format_ticks_mmss(live_tick);
                        let dur_tc = format_ticks_mmss(total);
                        let left_tc = if let Some(target_t) = runner.replay.scrub_preview_tick {
                            format!("{cur_tc} -> {}", format_ticks_mmss(target_t))
                        } else {
                            cur_tc
                        };
                        ui.label(RichText::new(&left_tc).monospace().size(10.0).color(
                            if runner.replay.scrub_preview_tick.is_some() {
                                accent_amber
                            } else {
                                text_primary
                            },
                        ));
                        let timecode_reserve = if runner.replay.scrub_preview_tick.is_some() {
                            132.0
                        } else {
                            86.0
                        };
                        ui.spacing_mut().slider_width =
                            (inner_max_w - timecode_reserve).clamp(110.0, 310.0);
                        let slider = ui.add(
                            egui::Slider::new(&mut slider_val, 0..=total)
                                .show_value(false)
                                .clamping(egui::SliderClamping::Always),
                        );
                        if slider.dragged() {
                            runner.replay.scrub_preview_tick = Some(slider_val);
                        } else if slider.drag_stopped() {
                            let target = runner
                                .replay
                                .scrub_preview_tick
                                .take()
                                .unwrap_or(slider_val);
                            if target != runner.world.tick().0 {
                                runner.queue_replay_seek(target);
                            }
                        } else if slider.changed() {
                            runner.replay.scrub_preview_tick = None;
                            runner.queue_replay_seek(slider_val);
                        }
                        ui.label(
                            RichText::new(dur_tc)
                                .monospace()
                                .size(10.0)
                                .color(text_muted),
                        );
                    });

                    draw_replay_perspective_row(
                        ui,
                        runner,
                        &participating,
                        accent_cyan,
                        audio,
                        quality,
                        inner_max_w,
                    );
                });
            });
        });
    });

    area_resp.response.rect
}

fn draw_replay_perspective_row(
    ui: &mut Ui,
    runner: &mut MatchRunner,
    participating: &[TeamId],
    accent_cyan: Color32,
    audio: &mut SynthAudioEngine,
    quality: rw_render::RenderQuality,
    max_width: f32,
) {
    ui.horizontal_wrapped(|ui| {
        ui.set_max_width(max_width);
        ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
        ui.label(RichText::new("Fog View:").size(10.5).color(accent_cyan));
        if rw_micro_button(
            ui,
            "All",
            accent_cyan,
            runner.replay.observer_reveal_fog,
            Vec2::new(32.0, 18.0),
        )
        .on_hover_text("Reveal full battlefield (no Fog of War)")
        .clicked()
        {
            runner.set_replay_perspective(None, quality);
            audio.trigger(SfxCue::UiClick);
        }
        for team in participating {
            let col = team_color32_for_config(runner.world.config(), *team);
            let active = !runner.replay.observer_reveal_fog && runner.replay.observer_team == *team;
            let team_num = team.0 + 1;
            if rw_micro_button(
                ui,
                &format!("T{team_num}"),
                col,
                active,
                Vec2::new(28.0, 18.0),
            )
            .on_hover_text(format!(
                "Watch from Team {team_num}'s authentic Fog-of-War perspective"
            ))
            .clicked()
            {
                runner.set_replay_perspective(Some(*team), quality);
                audio.trigger(SfxCue::UiClick);
            }
        }
    });
}

// The visual editor category is independent of the casualty ledger.
fn editor_experimental(proto: &rw_types::UnitProto) -> bool {
    proto.visual.strategic_icon == rw_types::StrategicIcon::Experimental
        || proto
            .traits
            .role
            .as_deref()
            .is_some_and(|role| role.eq_ignore_ascii_case("experimental"))
}

/// Editor-visible prototypes in command-card order, after applying the active tab and search.
#[must_use]
pub fn sandbox_spawn_palette<'a>(
    world: &'a rw_sim::SimWorld,
    tab: SandboxCategoryTab,
    search: &str,
) -> Vec<&'a rw_types::UnitProto> {
    let query = search.trim().to_ascii_lowercase();
    let units: Vec<_> = world
        .registry()
        .units
        .iter()
        .filter(|p| p.traits.show_in_editor.unwrap_or(true))
        .filter(|p| {
            let profile = world.unit_profile(p.id);
            match tab {
                SandboxCategoryTab::All => true,
                SandboxCategoryTab::Land => {
                    !profile.is_structure
                        && matches!(
                            p.move_domain,
                            MoveDomain::Land | MoveDomain::Hover | MoveDomain::Amphibious
                        )
                }
                SandboxCategoryTab::Air => {
                    !profile.is_structure && p.move_domain == MoveDomain::Air
                }
                SandboxCategoryTab::Sea => {
                    !profile.is_structure && p.move_domain == MoveDomain::Naval
                }
                SandboxCategoryTab::Buildings => profile.is_structure,
                SandboxCategoryTab::Exp => editor_experimental(p),
                SandboxCategoryTab::Sandbox => profile.sandbox_only,
                SandboxCategoryTab::Actions => false,
            }
        })
        .filter(|p| {
            query.is_empty()
                || p.display_name.to_ascii_lowercase().contains(&query)
                || p.code_name.to_ascii_lowercase().contains(&query)
        })
        .collect();
    crate::stock::editor_order(world, &units)
}

/// Compact floating Sandbox panel (only visible in Sandbox mode).
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn draw_sandbox_panel(
    ctx: &Context,
    runner: &mut MatchRunner,
    mods: &ModBridge,
    audio: &mut SynthAudioEngine,
    quality: rw_render::RenderQuality,
    action: &mut HudFrameAction,
    top_y: f32,
    panel_width: f32,
    disabled: bool,
) -> Rect {
    let accent_acid = rgba8_to_color32(CYBERPUNK_HUD.accent_acid);
    let accent_cyan = rgba8_to_color32(CYBERPUNK_HUD.accent_cyan);
    let accent_amber = rgba8_to_color32(CYBERPUNK_HUD.accent_amber);
    let alert_danger = rgba8_to_color32(CYBERPUNK_HUD.alert_danger);
    let screen = ctx.content_rect();
    let kb = runner.input.keybinds.clone();
    let sb_inner_w = (panel_width - 14.0).clamp(176.0, SANDBOX_PANEL_WIDTH - 14.0);
    let half_top_w = ((sb_inner_w - 4.0) * 0.5).floor();
    let fog_w = (sb_inner_w * 0.38).floor().max(64.0);
    let reload_w = (sb_inner_w - fog_w - 4.0).max(96.0);
    let team_btn_w = ((sb_inner_w - 12.0) / 5.0).floor().clamp(32.0, 46.0);
    let sandbox_tab_w = |tab: SandboxCategoryTab| -> f32 {
        if sb_inner_w >= 238.0 {
            match tab {
                SandboxCategoryTab::All
                | SandboxCategoryTab::Land
                | SandboxCategoryTab::Air
                | SandboxCategoryTab::Sea => 58.0,
                SandboxCategoryTab::Buildings => 72.0,
                SandboxCategoryTab::Exp => 36.0,
                SandboxCategoryTab::Sandbox | SandboxCategoryTab::Actions => 62.0,
            }
        } else {
            #[allow(clippy::cast_precision_loss)]
            let min_fit = (tab.label().len() as f32 * 6.8 + 10.0).ceil();
            min_fit.max(36.0)
        }
    };

    let inner_max_h = (screen.height() - top_y - HUD_MARGIN - 14.0).max(124.0);
    let max_panel_h = (inner_max_h - 26.0).max(96.0);

    let area_resp = egui::Area::new(egui::Id::unique("rw_sandbox_panel"))
        .order(Order::Middle)
        .default_size(Vec2::new(panel_width, inner_max_h + 14.0))
        .anchor(Align2::RIGHT_TOP, Vec2::new(-HUD_MARGIN, top_y))
        .show(ctx, |ui| {
            ui.add_enabled_ui(!disabled, |ui| {
                rw_hud_frame(accent_acid.gamma_multiply(0.8), 6).show(ui, |ui| {
                    ui.set_width(sb_inner_w);
                    ui.set_max_width(sb_inner_w);
                    ui.set_max_height(inner_max_h);
                    section_header(ui, "Sandbox", accent_acid);
                    egui::ScrollArea::vertical()
                        .id_salt("rw_sandbox_panel_scroll")
                        .max_height(max_panel_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {

                    // Team switcher (1-indexed T1..T10 unified across all HUD/lobby screens)
                    let active_num = u16::from(runner.sandbox.active_team.0) + 1;
                    let active_team_col = crate::theme::team_color32_for_config(
                        runner.world.config(),
                        runner.sandbox.active_team,
                    );
                    ui.label(
                        RichText::new(format!("Active Team: T{active_num}"))
                            .strong()
                            .size(11.0)
                            .color(active_team_col),
                    );
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                        let players: Vec<_> = runner
                            .world
                            .config()
                            .players
                            .iter()
                            .filter(|p| p.control != rw_types::PlayerControl::Observer)
                            .map(|p| (p.id, p.team))
                            .collect();
                        let separate = players.iter().all(|(id, team)| id.0 == team.0);
                        for (player, team) in players {
                            let col = crate::theme::owner_color32_for_config(
                                runner.world.config(),
                                player,
                                team,
                            );
                            let active = runner.input.local_player == player;
                            if rw_micro_button(
                                ui,
                                &format!(
                                    "{}{}",
                                    if separate { "T" } else { "P" },
                                    u16::from(player.0) + 1
                                ),
                                col,
                                active,
                                Vec2::new(team_btn_w, 20.0),
                            )
                            .clicked()
                            {
                                runner.select_sandbox_player(team, player);
                                audio.trigger(SfxCue::UiClick);
                            }
                        }
                    });

                    ui.add_space(3.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                        if rw_micro_button(
                            ui,
                            "+$10,000",
                            accent_amber,
                            false,
                            Vec2::new(half_top_w, 22.0),
                        )
                        .clicked()
                        {
                            runner.enqueue_command(SimCommand::SandboxGrantCredits {
                                team: runner.sandbox.active_team,
                                delta: 10_000,
                            });
                            audio.trigger(SfxCue::BuildConfirm);
                        }
                        let ib_label = if runner.sandbox.instant_build {
                            "Instant: On"
                        } else {
                            "Instant: Off"
                        };
                        if rw_micro_button(
                            ui,
                            ib_label,
                            accent_acid,
                            runner.sandbox.instant_build,
                            Vec2::new(sb_inner_w - half_top_w - 4.0, 22.0),
                        )
                        .clicked()
                        {
                            runner.sandbox.instant_build = !runner.sandbox.instant_build;
                            audio.trigger(SfxCue::UiClick);
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                        let fog_avail = runner.sandbox_fog_toggle_available();
                        let fog_label = if !fog_avail {
                            "Fog: Off (Rules)"
                        } else if runner.sandbox.fog_disabled {
                            "Fog: Off"
                        } else {
                            "Fog: On"
                        };
                        let fog_clicked = ui
                            .add_enabled_ui(fog_avail, |ui| {
                                rw_micro_button(
                                    ui,
                                    fog_label,
                                    accent_cyan,
                                    !fog_avail || runner.sandbox.fog_disabled,
                                    Vec2::new(fog_w, 22.0),
                                )
                                .on_hover_text("Toggle Sandbox shroud visibility (works while paused)")
                                .on_disabled_hover_text(
                                    "Fog of War is disabled in match rules (FogMode::None). Launch with Regular or Line of Sight fog to test shroud.",
                                )
                                .clicked()
                            })
                            .inner;
                        if fog_clicked {
                            let next = !runner.sandbox.fog_disabled;
                            runner.set_sandbox_fog_disabled(next, quality);
                            audio.trigger(SfxCue::UiClick);
                        }
                        if rw_micro_button(
                            ui,
                            "Hot-Reload Mods",
                            accent_amber,
                            false,
                            Vec2::new(reload_w, 22.0),
                        )
                        .clicked()
                        {
                            action.trigger_hot_reload = true;
                            audio.trigger(SfxCue::UiClick);
                        }
                    });

                    if let Some(banner) = &mods.last_banner {
                        let col = if banner.ok { accent_acid } else { alert_danger };
                        rw_hud_frame(col, 4).show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&banner.message)
                                        .monospace()
                                        .size(10.0)
                                        .color(col),
                                )
                                .wrap(),
                            );
                        });
                    }

                    ui.add_space(3.0);
                    // RW Sandbox Editor Category Tabs (`All | Land | Air | Sea | Buildings | Exp | Sandbox | Actions`)
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(2.0, 2.0);
                        for tab in SandboxCategoryTab::ALL {
                            let active = runner.input.sandbox_tab == tab;
                            let col = if tab == SandboxCategoryTab::Actions {
                                accent_amber
                            } else {
                                accent_cyan
                            };
                            if rw_micro_button(
                                ui,
                                tab.label(),
                                col,
                                active,
                                Vec2::new(sandbox_tab_w(tab), 18.0),
                            )
                                .clicked()
                            {
                                runner.input.sandbox_tab = tab;
                                audio.trigger(SfxCue::UiClick);
                            }
                        }
                    });

                    let remaining_h = (ui.available_height() - 4.0).clamp(80.0, 340.0);

                    if runner.input.sandbox_tab == SandboxCategoryTab::Actions {
                        egui::ScrollArea::vertical()
                            .id_salt("rw_sandbox_actions_scroll")
                            .max_height(remaining_h)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                                let full_w = sb_inner_w - 6.0;
                                let half_w = ((full_w - 4.0) * 0.5).floor();

                                let player = runner.input.local_player;
                                let alliance = runner.input.local_team.0;
                                let next_alliance = if alliance >= 4 { 0 } else { alliance + 1 };
                                if rw_micro_button(
                                    ui,
                                    &format!(
                                        "P{} Alliance T{} → T{}",
                                        u16::from(player.0) + 1,
                                        u16::from(alliance) + 1,
                                        u16::from(next_alliance) + 1,
                                    ),
                                    accent_cyan,
                                    false,
                                    Vec2::new(full_w, 22.0),
                                )
                                .clicked()
                                {
                                    runner.enqueue_command(SimCommand::SandboxCycleAlliance {
                                        player,
                                    });
                                    audio.trigger(SfxCue::UiClick);
                                }
                                let tools: &[(SandboxCursorTool, &str, Color32)] = &[
                                    (SandboxCursorTool::Clone50, "Clone x50", accent_cyan),
                                    (SandboxCursorTool::Delete, "Delete Cursor", accent_amber),
                                    (SandboxCursorTool::Kill, "Kill Cursor", alert_danger),
                                    (
                                        SandboxCursorTool::FinishQueue,
                                        "Finish Queue",
                                        accent_acid,
                                    ),
                                    (SandboxCursorTool::DropNuke, "Drop Nuke", alert_danger),
                                    (
                                        SandboxCursorTool::ChangeTeam,
                                        "Set Team",
                                        crate::theme::team_color32_for_config(
                                            runner.world.config(),
                                            runner.sandbox.active_team,
                                        ),
                                    ),
                                ];
                                for pair in tools.chunks(2) {
                                    ui.horizontal(|ui| {
                                        for &(tool, lbl, col) in pair {
                                            let active =
                                                runner.input.mode == CommandMode::SandboxTool(tool);
                                            if rw_micro_button(
                                                ui,
                                                lbl,
                                                col,
                                                active,
                                                Vec2::new(half_w, 22.0),
                                            )
                                            .on_hover_text(tool.banner_label())
                                            .clicked()
                                            {
                                                runner.input.mode = if active {
                                                    CommandMode::Normal
                                                } else {
                                                    CommandMode::SandboxTool(tool)
                                                };
                                                audio.trigger(SfxCue::UiClick);
                                            }
                                        }
                                    });
                                }

                                ui.separator();
                                let ai_frozen = (0_u8..16)
                                    .any(|t| runner.world.is_ai_frozen(TeamId(t)));
                                ui.horizontal(|ui| {
                                    if rw_micro_button(
                                        ui,
                                        "Freeze AI 120s",
                                        accent_cyan,
                                        false,
                                        Vec2::new(half_w, 22.0),
                                    )
                                    .clicked()
                                    {
                                        runner.sandbox_set_freeze_ai(None, 120 * SIM_TICK_HZ);
                                        runner.input.toast = Some(TacticalToast {
                                            text: String::from("Sandbox: AI frozen for 120s"),
                                            is_smart_flank: true,
                                            ttl_secs: 2.5,
                                        });
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                    if rw_micro_button(
                                        ui,
                                        if ai_frozen {
                                            "Unfreeze AI"
                                        } else {
                                            "Freeze All AI"
                                        },
                                        accent_amber,
                                        ai_frozen,
                                        Vec2::new(half_w, 22.0),
                                    )
                                    .clicked()
                                    {
                                        let ticks = if ai_frozen { 0 } else { u32::MAX };
                                        runner.sandbox_set_freeze_ai(None, ticks);
                                        runner.input.toast = Some(TacticalToast {
                                            text: String::from(if ai_frozen {
                                                "Sandbox: AI unfrozen"
                                            } else {
                                                "Sandbox: All AI frozen"
                                            }),
                                            is_smart_flank: true,
                                            ttl_secs: 2.5,
                                        });
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                });

                                ui.horizontal(|ui| {
                                    let inv = runner.input.sandbox_invincible
                                        || (0_u8..16)
                                            .any(|t| runner.world.is_team_invincible(TeamId(t)));
                                    let inv_hk = kb
                                        .active_hint_label(KeyAction::SandboxToggleInvincible);
                                    let inv_tip = if inv_hk.is_empty() || inv_hk == "Unbound" {
                                        String::from("Toggle Sandbox invincible units")
                                    } else {
                                        format!("Toggle Sandbox invincible units [{inv_hk}]")
                                    };
                                    if rw_micro_button(
                                        ui,
                                        if inv {
                                            "Invincible: On"
                                        } else {
                                            "Invincible: Off"
                                        },
                                        accent_acid,
                                        inv,
                                        Vec2::new(half_w, 22.0),
                                    )
                                    .on_hover_text(inv_tip)
                                    .clicked()
                                    {
                                        let next = !inv;
                                        runner.input.sandbox_invincible = next;
                                        runner.sandbox_set_invincible(None, next);
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                    let slow_mo = runner.current_game_speed() <= 0.15;
                                    if rw_micro_button(
                                        ui,
                                        if slow_mo { "1.0x Normal" } else { "0.1x Slow-Mo" },
                                        accent_amber,
                                        slow_mo,
                                        Vec2::new(half_w, 22.0),
                                    )
                                    .clicked()
                                    {
                                        let _ = runner.set_game_speed(if slow_mo { 1.0 } else { 0.1 });
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                });

                                ui.horizontal(|ui| {
                                    if rw_micro_button(
                                        ui,
                                        "Set Health 50%",
                                        accent_amber,
                                        false,
                                        Vec2::new(half_w, 22.0),
                                    )
                                    .on_hover_text(
                                        "Set selected units' HP (and shields) to 50%",
                                    )
                                    .clicked()
                                    {
                                        for cmd in runner
                                            .input
                                            .issue_sandbox_set_health_selected(&runner.world, 50)
                                        {
                                            runner.enqueue_command(cmd);
                                        }
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                    if rw_micro_button(
                                        ui,
                                        "Restore Health 100%",
                                        accent_acid,
                                        false,
                                        Vec2::new(half_w, 22.0),
                                    )
                                    .on_hover_text(
                                        "Restore selected units' HP (and shields) to 100%",
                                    )
                                    .clicked()
                                    {
                                        for cmd in runner
                                            .input
                                            .issue_sandbox_set_health_selected(&runner.world, 100)
                                        {
                                            runner.enqueue_command(cmd);
                                        }
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                });

                                if rw_micro_button(
                                    ui,
                                    "Stockpile Ordnance (+1)",
                                    accent_cyan,
                                    false,
                                    Vec2::new(full_w, 22.0),
                                )
                                .on_hover_text(
                                    "Add +1 warhead/interceptor to selected Nuke Silos, Anti-Nukes, or Modular Spider Anti-Nuke (or active team's launchers if none selected)",
                                )
                                .clicked()
                                {
                                    let active_team = runner.sandbox.active_team;
                                    for cmd in runner.input.issue_sandbox_stockpile_ordnance(
                                        &runner.world,
                                        active_team,
                                        1,
                                    ) {
                                        runner.enqueue_command(cmd);
                                    }
                                    audio.trigger(SfxCue::UiClick);
                                }

                                let hide_hk = kb
                                    .active_primary(KeyAction::ToggleHideUi)
                                    .map(crate::input::KeyChord::display_label)
                                    .unwrap_or_default();
                                let hide_lbl = if hide_hk.is_empty() {
                                    String::from("Hide Interface")
                                } else {
                                    format!("Hide Interface ({hide_hk})")
                                };
                                if rw_micro_button(
                                    ui,
                                    &hide_lbl,
                                    accent_cyan,
                                    runner.input.is_ui_hidden(),
                                    Vec2::new(full_w, 22.0),
                                )
                                .clicked()
                                {
                                    runner.input.hide_ui = !runner.input.hide_ui;
                                    runner.input.hide_ui_temp = false;
                                    runner.input.hide_ui_temp_remaining_secs = 0.0;
                                    audio.trigger(SfxCue::UiClick);
                                }
                                ui.separator();
                                // UI-041: Separated Advanced Editor tools (alliance editing, reload,
                                // recording/export, and scenario/AI diagnostics)
                                ui.collapsing(
                                    RichText::new("Advanced Editor & Diagnostics")
                                        .strong()
                                        .size(10.5)
                                        .color(accent_amber),
                                    |ui| {
                                        ui.horizontal_wrapped(|ui| {
                                            if rw_micro_button(
                                                ui,
                                                "Export Replay",
                                                accent_amber,
                                                false,
                                                Vec2::new(half_w, 20.0),
                                            )
                                            .clicked()
                                            {
                                                action.save_replay = true;
                                                audio.trigger(SfxCue::BuildConfirm);
                                            }
                                            if rw_micro_button(
                                                ui,
                                                "Save State...",
                                                accent_cyan,
                                                false,
                                                Vec2::new(half_w, 20.0),
                                            )
                                            .clicked()
                                            {
                                                action.open_named_save = true;
                                                audio.trigger(SfxCue::UiClick);
                                            }
                                        });
                                        let (done, tot) = scenario_objective_progress(&runner.world);
                                        let trig_summary = if runner.world.scenario_runtime().is_some() {
                                            format!("Objectives: {done}/{tot}")
                                        } else {
                                            String::from("Scenario triggers: none")
                                        };
                                        ui.label(
                                            RichText::new(format!(
                                                "AI slots: {} · {trig_summary}",
                                                runner.ai_commanders.len()
                                            ))
                                            .monospace()
                                            .size(9.5)
                                            .color(rgba8_to_color32(CYBERPUNK_HUD.text_muted)),
                                        );
                                    },
                                );
                            });
                    } else {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(3.0, 2.0);
                            ui.label(RichText::new("Qty:").size(10.0));
                            for q in [1_u16, 3, 5] {
                                let active = runner.sandbox.spawn_count == q;
                                if rw_micro_button(
                                    ui,
                                    &format!("x{q}"),
                                    accent_cyan,
                                    active,
                                    Vec2::new(28.0, 19.0),
                                )
                                .clicked()
                                {
                                    runner.sandbox.spawn_count = q;
                                }
                            }
                            if rw_micro_button(
                                ui,
                                "+Cam",
                                accent_acid,
                                false,
                                Vec2::new(44.0, 19.0),
                            )
                            .on_hover_text("Spawn selected unit immediately at camera center")
                            .clicked()
                            {
                                runner.enqueue_command(SimCommand::SandboxSpawnUnit {
                                    team: runner.sandbox.active_team,
                                    owner: Some(runner.input.local_player),
                                    unit_type: runner.sandbox.selected_unit_type,
                                    pos: vec2_from_f32(runner.input.camera.center),
                                    count: runner.sandbox.spawn_count,
                                });
                                audio.trigger(SfxCue::BuildConfirm);
                            }
                        });

                        let unit_total = runner.world.registry().units.iter().filter(|p| p.traits.show_in_editor.unwrap_or(true)).count();
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Find:").size(10.0));
                            ui.add(
                                egui::TextEdit::singleline(&mut runner.sandbox.unit_filter)
                                    .hint_text(format!("Search {unit_total} units..."))
                                    .desired_width((sb_inner_w - 42.0).max(110.0)),
                            );
                        });
                        let units_list = sandbox_spawn_palette(&runner.world, runner.input.sandbox_tab, &runner.sandbox.unit_filter);
                        let list_h = (ui.available_height() - 4.0).clamp(68.0, 340.0);
                        egui::ScrollArea::vertical()
                            .id_salt("rw_sandbox_unit_spawner_scroll")
                            .max_height(list_h)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                for proto in units_list {
                                    let uid = proto.id;
                                    let name = primary_unit_name(&proto.display_name);
                                    let cost = runner.world.unit_profile(uid).declared_price();
                                    let armed =
                                        runner.input.mode == CommandMode::SandboxPlaceUnit(uid);
                                    let selected = runner.sandbox.selected_unit_type == uid;
                                    if rw_micro_button(
                                        ui,
                                        &format!("{name} (${cost})"),
                                        if armed || selected {
                                            accent_acid
                                        } else {
                                            accent_cyan
                                        },
                                        armed,
                                        Vec2::new(sb_inner_w - 14.0, 20.0),
                                    )
                                    .on_hover_text(
                                        "Click to arm Click-to-Place at cursor (RMB cancels; use +Cam to spawn at camera)",
                                    )
                                    .clicked()
                                    {
                                        runner.sandbox.selected_unit_type = uid;
                                        runner.input.mode = if armed {
                                            CommandMode::Normal
                                        } else {
                                            CommandMode::SandboxPlaceUnit(uid)
                                        };
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                }
                            });
                    }
                        });
                });
            });
        });

    area_resp.response.rect
}

/// F3 Mod & Perf Profiler Floating Overlay (anchored cleanly below top-left minimap, tracked in
/// `HudLayoutMetrics::profiler_rect` (`UI-026`) with live rebound title hint (`UI-028`)).
fn draw_profiler_overlay(
    ctx: &Context,
    runner: &MatchRunner,
    mods: &ModBridge,
    y_offset: f32,
    bottom_limit: f32,
) -> Option<Rect> {
    let accent_cyan = rgba8_to_color32(CYBERPUNK_HUD.accent_cyan);
    let accent_acid = rgba8_to_color32(CYBERPUNK_HUD.accent_acid);
    let accent_amber = rgba8_to_color32(CYBERPUNK_HUD.accent_amber);
    let avail_h = (bottom_limit - y_offset).max(80.0);
    let mods_scroll_h = (avail_h - 134.0).clamp(0.0, 160.0);
    let prof_suffix = runner
        .input
        .keybinds
        .active_hint_suffix(KeyAction::ToggleProfilerOverlay);
    let win_title = format!("Performance & Mod Profiler{prof_suffix}");

    let win_resp = egui::Window::new(win_title)
        .id(egui::Id::unique(Some("Performance & Mod Profiler (F3)")))
        .order(Order::Middle)
        .anchor(Align2::LEFT_TOP, Vec2::new(HUD_MARGIN, y_offset))
        .collapsible(false)
        .resizable(false)
        .max_height(avail_h)
        .frame(rw_hud_frame(accent_cyan, 8))
        .show(ctx, |ui| {
            #[allow(clippy::cast_precision_loss)]
            let vram_mb = runner.perf.frame_stats.vram_estimate_bytes as f32 / (1024.0 * 1024.0);
            let ram_label = runner.perf.ram_mb_opt.map_or_else(
                || String::from("n/a"),
                |mb| format!("{mb:.1} / {} MB", PERF_BUDGETS.max_game_ram_mb),
            );
            ui.label(
                RichText::new(format!(
                    "FPS: {:.0}   |   Sim Tick: {:.2} ms (budget < {} ms)",
                    runner.perf.fps, runner.perf.sim_tick_ms, PERF_BUDGETS.p99_sim_tick_ms
                ))
                .monospace()
                .size(11.0)
                .color(accent_acid),
            );
            ui.label(
                RichText::new(format!(
                    "Draw Calls: {} / {}   |   Instances: {}",
                    runner.perf.frame_stats.draw_calls,
                    PERF_BUDGETS.max_draw_calls_per_frame,
                    runner.perf.frame_stats.instance_count
                ))
                .monospace()
                .size(11.0)
                .color(accent_cyan),
            );
            ui.label(
                RichText::new(format!(
                    "VRAM: {:.1} / {} MB   |   RAM: {ram_label}",
                    vram_mb, PERF_BUDGETS.max_vram_mb,
                ))
                .monospace()
                .size(11.0)
                .color(accent_amber),
            );

            if mods_scroll_h >= 20.0 {
                ui.separator();
                ui.label(
                    RichText::new("Mod Luau Hooks (us/tick):")
                        .strong()
                        .size(11.0)
                        .color(accent_cyan),
                );
                let stats = if runner.perf.mod_profiler.is_empty() {
                    mods.profiler_stats()
                } else {
                    runner.perf.mod_profiler.clone()
                };
                egui::ScrollArea::vertical()
                    .id_salt("rw_f3_mod_hooks_scroll")
                    .max_height(mods_scroll_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        if stats.is_empty() {
                            ui.label(
                                RichText::new("  core-builtin: 0.0 us/tick (native Rust)")
                                    .monospace()
                                    .size(10.5)
                                    .color(rgba8_to_color32(CYBERPUNK_HUD.text_muted)),
                            );
                        } else {
                            for (mod_id, st) in stats {
                                let avg_us = st.total_us.checked_div(st.hook_calls).unwrap_or(0);
                                ui.label(
                                    RichText::new(format!(
                                        "  {mod_id}: {avg_us} us/call (peak {} us, {} calls)",
                                        st.peak_us, st.hook_calls
                                    ))
                                    .monospace()
                                    .size(10.5),
                                );
                            }
                        }
                    });
            }
        });
    win_resp.map(|r| r.response.rect)
}

#[allow(clippy::too_many_lines)]
fn draw_keybinds_overlay(
    ctx: &Context,
    runner: &mut MatchRunner,
    audio: &mut SynthAudioEngine,
    action: &mut HudFrameAction,
    rebind_captured_this_frame: bool,
) {
    let accent_cyan = RW_ACCENT_CYAN;
    let accent_amber = RW_ACCENT_AMBER;
    let accent_emerald = RW_ACCENT_EMERALD;
    let accent_red = RW_ACCENT_RED;
    let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
    let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

    let screen = ctx.content_rect();
    let win_w = (screen.width() - 48.0).clamp(240.0, 840.0);
    let win_h = (screen.height() - 48.0).clamp(200.0, 520.0);
    let kb_hk = runner
        .input
        .keybinds
        .active_primary(KeyAction::ToggleKeybindsOverlay)
        .map(crate::input::KeyChord::display_label)
        .unwrap_or_default();
    let close_label = if kb_hk.is_empty() {
        String::from("Close")
    } else {
        format!("Close ({kb_hk})")
    };
    let win_title = if kb_hk.is_empty() {
        String::from("Controls & Keybinds")
    } else {
        format!("Controls & Keybinds ({kb_hk})")
    };

    let win_resp = egui::Window::new(win_title)
        .id(egui::Id::unique(Some("Controls & Keybinds (F1)")))
        .order(Order::Foreground)
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .collapsible(false)
        .resizable(false)
        .fixed_size(Vec2::new(win_w, win_h))
        .frame(rw_menu_panel_frame(accent_cyan))
        .show(ctx, |ui| {
            let single_col = win_w < 780.0;
            let mut close_clicked = false;
            let mut reset_clicked = false;
            egui::Sides::new().show(
                ui,
                |ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                    ui.spacing_mut().button_padding = Vec2::new(4.0, 2.0);
                    ui.label(
                        RichText::new("Preset:")
                            .strong()
                            .size(11.0)
                            .color(accent_cyan),
                    );
                    let preset_w = if single_col { 104.0 } else { 122.0 };
                    for preset in [ControlsPreset::RwArrows, ControlsPreset::WasdCamera] {
                        let selected = runner.input.keybinds.camera_preset == preset;
                        if rw_micro_button(
                            ui,
                            preset.label(),
                            if selected {
                                accent_emerald
                            } else {
                                accent_amber
                            },
                            selected,
                            Vec2::new(preset_w, 22.0),
                        )
                        .clicked()
                        {
                            runner.input.keybinds.apply_camera_preset(preset);
                            runner.input.pending_rebind = None;
                            runner.input.rebind_status_msg = None;
                            action.settings_dirty = true;
                            audio.trigger(SfxCue::UiClick);
                        }
                    }
                },
                |ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                    ui.spacing_mut().button_padding = Vec2::new(4.0, 2.0);
                    if rw_menu_button(
                        ui,
                        if single_col {
                            "Reset"
                        } else {
                            "Reset Defaults"
                        },
                        accent_amber,
                        Vec2::new(if single_col { 54.0 } else { 104.0 }, 22.0),
                    )
                    .clicked()
                    {
                        reset_clicked = true;
                    }
                    if rw_menu_button(
                        ui,
                        if single_col { "Close" } else { &close_label },
                        accent_red,
                        Vec2::new(if single_col { 56.0 } else { 92.0 }, 22.0),
                    )
                    .clicked()
                    {
                        close_clicked = true;
                    }
                },
            );
            if reset_clicked {
                runner.input.keybinds.reset_defaults();
                runner.input.pending_rebind = None;
                runner.input.rebind_status_msg = Some(String::from("Restored default keybinds."));
                action.settings_dirty = true;
                audio.trigger(SfxCue::UiClick);
            }
            if close_clicked {
                runner.input.show_keybinds_overlay = false;
                runner.input.pending_rebind = None;
                runner.input.rebind_status_msg = None;
                if runner.input.return_to_pause_after_keybinds {
                    runner.input.return_to_pause_after_keybinds = false;
                    runner.input.show_pause_menu = true;
                } else if matches!(runner.mode, GameModeKind::Skirmish | GameModeKind::Sandbox)
                    && !runner.input.show_pause_menu
                    && !runner.input.show_in_game_settings
                {
                    runner.paused = runner.input.pause_before_keybinds.take().unwrap_or(false);
                }
                audio.trigger(SfxCue::UiClick);
            }

            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 2.0);
                if ui
                    .checkbox(
                        &mut runner.input.keybinds.space_toggles_pause,
                        "Space = Pause",
                    )
                    .changed()
                {
                    action.settings_dirty = true;
                }
                if let Some((rebind_act, is_sec)) = runner.input.pending_rebind {
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!(
                                "Press any key chord for '{}' ({}) — Esc cancels (0-9 reserved)",
                                rebind_act.display_name(),
                                if is_sec { "Alt Slot" } else { "Primary" }
                            ))
                            .strong()
                            .size(11.0)
                            .color(accent_amber),
                        )
                        .wrap(),
                    );
                } else if let Some(msg) = &runner.input.rebind_status_msg {
                    ui.add(
                        egui::Label::new(RichText::new(msg).size(11.0).color(accent_amber)).wrap(),
                    );
                } else {
                    ui.add(
                        egui::Label::new(
                            RichText::new("Click any slot to rebind live; right-click to clear.")
                                .size(10.5)
                                .color(text_muted),
                        )
                        .wrap(),
                    );
                }
            });
            let overlaps = runner.input.keybinds.overlapping_bindings();
            if !overlaps.is_empty() {
                let summary: Vec<String> = overlaps
                    .iter()
                    .take(3)
                    .map(|(chord, acts)| {
                        let names: Vec<&str> = acts.iter().map(|a| a.display_name()).collect();
                        format!("[{}]: {}", chord.display_label(), names.join(" / "))
                    })
                    .collect();
                elevated_card_frame(accent_red).show(ui, |ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!(
                                "Overlapping Keybind Warning: {}",
                                summary.join("  |  ")
                            ))
                            .strong()
                            .size(10.5)
                            .color(accent_red),
                        )
                        .wrap(),
                    );
                });
            }
            ui.separator();

            let rows = runner.input.keybinds.all_doc_rows();
            let scroll_h = (ui.available_height() - 6.0).max(80.0);
            let mut render_keyboard_rows = |ui: &mut Ui| {
                ui.spacing_mut().button_padding = Vec2::new(4.0, 2.0);
                let col_w = ui.available_width();
                let pri_w = if col_w < 360.0 { 58.0 } else { 66.0 };
                let sec_w = if col_w < 360.0 { 48.0 } else { 56.0 };
                let act_w = 26.0;
                for cat in KeybindCategory::ALL {
                    section_header(ui, cat.title(), accent_cyan);
                    for row in rows.iter().filter(|r| r.category == cat) {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                            ui.spacing_mut().button_padding = Vec2::new(4.0, 2.0);
                            let capturing_pri =
                                runner.input.pending_rebind == Some((row.action, false));
                            let capturing_sec =
                                runner.input.pending_rebind == Some((row.action, true));
                            let pri_txt = if capturing_pri {
                                String::from("Press key...")
                            } else {
                                row.primary_label.clone()
                            };
                            let pri_resp = rw_micro_button(
                                ui,
                                &pri_txt,
                                if capturing_pri {
                                    accent_red
                                } else {
                                    accent_amber
                                },
                                capturing_pri,
                                Vec2::new(pri_w, 19.0),
                            )
                            .on_hover_text("Left-click: Rebind primary | Right-click: Clear");
                            if !rebind_captured_this_frame && pri_resp.clicked() {
                                runner.input.pending_rebind = Some((row.action, false));
                                runner.input.rebind_status_msg = None;
                                audio.trigger(SfxCue::UiClick);
                            } else if pri_resp.secondary_clicked() {
                                runner.input.keybinds.clear_primary(row.action);
                                runner.input.pending_rebind = None;
                                action.settings_dirty = true;
                                audio.trigger(SfxCue::UiClick);
                            }

                            let sec_txt = if capturing_sec {
                                String::from("Press key...")
                            } else {
                                row.secondary_label
                                    .clone()
                                    .unwrap_or_else(|| String::from("—"))
                            };
                            let sec_resp = rw_micro_button(
                                ui,
                                &sec_txt,
                                if capturing_sec {
                                    accent_red
                                } else {
                                    accent_cyan
                                },
                                capturing_sec,
                                Vec2::new(sec_w, 19.0),
                            )
                            .on_hover_text("Left-click: Rebind alt | Right-click: Clear");
                            if !rebind_captured_this_frame && sec_resp.clicked() {
                                runner.input.pending_rebind = Some((row.action, true));
                                runner.input.rebind_status_msg = None;
                                audio.trigger(SfxCue::UiClick);
                            } else if sec_resp.secondary_clicked() {
                                runner.input.keybinds.clear_secondary(row.action);
                                runner.input.pending_rebind = None;
                                action.settings_dirty = true;
                                audio.trigger(SfxCue::UiClick);
                            }

                            if rw_micro_button(ui, "Clr", accent_red, false, Vec2::new(act_w, 19.0))
                                .on_hover_text("Clear binding to Unbound")
                                .clicked()
                            {
                                runner.input.keybinds.clear_action(row.action);
                                runner.input.pending_rebind = None;
                                action.settings_dirty = true;
                                audio.trigger(SfxCue::UiClick);
                            }

                            if rw_micro_button(
                                ui,
                                "Rst",
                                accent_cyan,
                                false,
                                Vec2::new(act_w, 19.0),
                            )
                            .on_hover_text("Reset this action to default")
                            .clicked()
                            {
                                runner.input.keybinds.reset_action(row.action);
                                runner.input.pending_rebind = None;
                                action.settings_dirty = true;
                                audio.trigger(SfxCue::UiClick);
                            }

                            ui.add(
                                egui::Label::new(
                                    RichText::new(row.name).size(11.0).color(text_primary),
                                )
                                .truncate(),
                            )
                            .on_hover_text(row.description);
                        });
                    }
                    ui.add_space(4.0);
                }
            };

            let render_mouse_rows = |ui: &mut Ui| {
                section_header(ui, "Mouse & Context Controls", accent_amber);
                for mb in KeybindConfig::mouse_bindings() {
                    ui.horizontal_wrapped(|ui| {
                        neon_badge(ui, mb.input, accent_cyan);
                        ui.label(
                            RichText::new(mb.action)
                                .strong()
                                .size(11.5)
                                .color(accent_emerald),
                        );
                    });
                    ui.add(
                        egui::Label::new(RichText::new(mb.details).size(10.5).color(text_muted))
                            .wrap(),
                    );
                    ui.add_space(3.0);
                }
            };

            if single_col {
                egui::ScrollArea::vertical()
                    .id_salt("f1_single_col_bindings")
                    .max_height(scroll_h)
                    .show(ui, |ui| {
                        render_keyboard_rows(ui);
                        ui.add_space(6.0);
                        render_mouse_rows(ui);
                    });
            } else {
                ui.columns(2, |cols| {
                    egui::ScrollArea::vertical()
                        .id_salt("f1_keyboard_bindings")
                        .max_height(scroll_h)
                        .show(&mut cols[0], |ui| {
                            render_keyboard_rows(ui);
                        });

                    egui::ScrollArea::vertical()
                        .id_salt("f1_mouse_bindings")
                        .max_height(scroll_h)
                        .show(&mut cols[1], |ui| {
                            render_mouse_rows(ui);
                        });
                });
            }
        });
    if let Some(resp) = win_resp {
        ctx.move_to_top(resp.response.layer_id);
    }
}

/// Desktop PC Pause Menu dialog with Players List, Leaderboard selector,
/// Hide Interface, Unit Reference, and subtle cyberpunk slate accents.
#[allow(clippy::too_many_lines)]
fn draw_pause_menu_overlay(
    ctx: &Context,
    runner: &mut MatchRunner,
    audio: &mut SynthAudioEngine,
    action: &mut HudFrameAction,
) {
    let accent_cyan = RW_ACCENT_CYAN;
    let accent_amber = RW_ACCENT_AMBER;
    let accent_emerald = RW_ACCENT_EMERALD;
    let accent_red = RW_ACCENT_RED;
    let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
    let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);
    let screen = ctx.content_rect();
    let card_w = (screen.width() - 48.0).clamp(220.0, 316.0);
    let max_body_h = (screen.height() - 128.0).clamp(130.0, 500.0);
    let inner_max_h = (screen.height() - 48.0).clamp(180.0, 568.0);
    let kb = runner.input.keybinds.clone();
    let is_mp_host = runner.mode == GameModeKind::Multiplayer
        && runner.input.local_player == rw_types::PlayerId(0);
    let can_save_game = matches!(runner.mode, GameModeKind::Skirmish | GameModeKind::Sandbox);

    let area_resp = egui::Area::new(egui::Id::unique("rw_in_game_pause_menu"))
        .order(Order::Foreground)
        .default_size(Vec2::new(card_w + 22.0, inner_max_h + 22.0))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .show(ctx, |ui| {
            let card = rw_menu_panel_frame(accent_cyan).show(ui, |ui| {
                ui.set_width(card_w);
                ui.set_max_width(card_w);
                ui.set_max_height(inner_max_h);
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);

                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new(runner.menu_title())
                            .strong()
                            .size(18.0)
                            .color(text_primary),
                    );
                    ui.label(
                        RichText::new(format!(
                            "{}  ·  {}",
                            runner.map_name,
                            runner.formatted_match_timer()
                        ))
                        .size(11.5)
                        .color(text_muted),
                    );
                });
                ui.separator();

                egui::ScrollArea::vertical()
                    .id_salt("rw_pause_menu_scroll")
                    .max_height(max_body_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        let btn_w = (card_w - 16.0).max(180.0);
                        let half_w = ((btn_w - 6.0) * 0.5).floor();
                        let btn_sz = Vec2::new(btn_w, 27.0);
                        let half_sz = Vec2::new(half_w, 26.0);
                        let close_label = if runner.mode == GameModeKind::Multiplayer {
                            "Close Menu"
                        } else {
                            "Resume"
                        };
                        if is_mp_host {
                            let label = if runner.clock_paused() { "Resume Match" } else { "Pause Match" };
                            if rw_menu_button(ui, label, accent_amber, btn_sz).clicked() {
                                runner.toggle_pause();
                            }
                        }
                        if rw_menu_button(ui, close_label, accent_emerald, btn_sz).clicked() {
                            runner.input.confirm_surrender_modal = false;
                            runner.input.show_pause_menu = false;
                            runner.input.pause_before_menu = None;
                            if matches!(runner.mode, GameModeKind::Skirmish | GameModeKind::Sandbox)
                            {
                                runner.paused = false;
                            }
                            audio.trigger(SfxCue::UiClick);
                        }
                        if runner.mode != GameModeKind::Replay {
                            ui.horizontal(|ui| {
                                let save_clicked = ui
                                    .add_enabled_ui(can_save_game, |ui| {
                                        rw_menu_button(ui, "Save Game...", accent_cyan, half_sz)
                                            .on_hover_text("Save match with a custom name")
                                            .on_disabled_hover_text(
                                                "Saving mid-match is only available in Single-Player and Sandbox.",
                                            )
                                            .clicked()
                                    })
                                    .inner;
                                if save_clicked {
                                    action.open_named_save = true;
                                    audio.trigger(SfxCue::UiClick);
                                }
                                let load_clicked = ui
                                    .add_enabled_ui(can_save_game, |ui| {
                                        rw_menu_button(ui, "Load Game...", accent_amber, half_sz)
                                            .on_hover_text("Browse and load a saved game (.rws)")
                                            .on_disabled_hover_text(
                                                "In-match Load is only available in Single-Player and Sandbox.",
                                            )
                                            .clicked()
                                    })
                                    .inner;
                                if load_clicked {
                                    action.open_in_match_load = true;
                                    audio.trigger(SfxCue::UiClick);
                                }
                            });
                            if rw_menu_button(ui, "Export Replay (.rwr)", accent_amber, btn_sz)
                                .clicked()
                            {
                                action.save_replay = true;
                                audio.trigger(SfxCue::BuildConfirm);
                            }
                        }
                        // UI-019: Display active scenario mission briefing & objectives in Pause Menu!
                        if let Some(scen) = runner.world.map().scenario.as_ref()
                            && (scen.intro_text.is_some()
                                || runner.world.scenario_runtime().is_some())
                        {
                            ui.add_space(4.0);
                            elevated_card_frame(accent_cyan).show(ui, |ui| {
                                ui.label(
                                    RichText::new("Mission Briefing & Objectives")
                                        .strong()
                                        .size(11.0)
                                        .color(accent_cyan),
                                );
                                if let Some(intro) = &scen.intro_text {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(intro)
                                                .size(10.5)
                                                .color(text_primary),
                                        )
                                        .wrap(),
                                    );
                                }
                                let (done, total) = scenario_objective_progress(&runner.world);
                                if total > 0 {
                                    ui.label(
                                        RichText::new(format!(
                                            "Objectives: {done}/{total} complete"
                                        ))
                                        .monospace()
                                        .size(10.5)
                                        .color(accent_emerald),
                                    );
                                }
                            });
                        }
                        let controls_hk = kb.active_hint_label(KeyAction::ToggleKeybindsOverlay);
                        let controls_lbl = if controls_hk.is_empty() || controls_hk == "Unbound" {
                            String::from("Controls")
                        } else {
                            format!("Controls ({controls_hk})")
                        };
                        ui.horizontal(|ui| {
                            if rw_menu_button(ui, "Settings", accent_cyan, half_sz).clicked() {
                                runner.input.show_in_game_settings = true;
                                audio.trigger(SfxCue::UiClick);
                            }
                            if rw_menu_button(ui, &controls_lbl, accent_cyan, half_sz).clicked() {
                                runner.input.return_to_pause_after_keybinds = true;
                                runner.input.show_pause_menu = false;
                                runner.input.show_in_game_settings = false;
                                runner.input.show_keybinds_overlay = true;
                                audio.trigger(SfxCue::UiClick);
                            }
                        });
                        ui.horizontal(|ui| {
                            if rw_menu_button(ui, "Players List", accent_cyan, half_sz).clicked() {
                                runner.input.show_players_panel = true;
                                audio.trigger(SfxCue::UiClick);
                            }
                            if rw_menu_button(ui, "Unit Reference", accent_emerald, half_sz)
                                .clicked()
                            {
                                runner.input.show_help_modal = true;
                                audio.trigger(SfxCue::UiClick);
                            }
                        });
                        let hide_temp_hk = kb
                            .active_primary(KeyAction::HideUiTemp)
                            .map(crate::input::KeyChord::display_label)
                            .unwrap_or_default();
                        let hide_perm_hk = kb
                            .active_primary(KeyAction::ToggleHideUi)
                            .map(crate::input::KeyChord::display_label)
                            .unwrap_or_default();
                        let hide_tip = match (hide_temp_hk.is_empty(), hide_perm_hk.is_empty()) {
                            (false, false) => format!(
                                "Hide HUD [{hide_temp_hk} (3s) / {hide_perm_hk}]; press Esc to restore"
                            ),
                            (false, true) => {
                                format!("Hide HUD [{hide_temp_hk} (3s)]; press Esc to restore")
                            }
                            (true, false) => {
                                format!("Hide HUD [{hide_perm_hk}]; press Esc to restore")
                            }
                            (true, true) => String::from("Hide HUD; press Esc to restore"),
                        };
                        let prof_hk = kb
                            .active_primary(KeyAction::ToggleProfilerOverlay)
                            .map(crate::input::KeyChord::display_label)
                            .unwrap_or_default();
                        let prof_lbl = if runner.input.show_profiler_overlay {
                            String::from("Hide Profiler")
                        } else if prof_hk.is_empty() {
                            String::from("Profiler")
                        } else {
                            format!("Profiler ({prof_hk})")
                        };
                        ui.horizontal(|ui| {
                            if rw_menu_button(ui, "Hide Interface", accent_amber, half_sz)
                                .on_hover_text(hide_tip)
                                .clicked()
                            {
                                runner.input.hide_ui = true;
                                runner.input.hide_ui_temp = false;
                                runner.input.hide_ui_temp_remaining_secs = 0.0;
                                runner.input.confirm_surrender_modal = false;
                                runner.input.show_pause_menu = false;
                                if matches!(
                                    runner.mode,
                                    GameModeKind::Skirmish | GameModeKind::Sandbox
                                ) {
                                    runner.paused =
                                        runner.input.pause_before_menu.take().unwrap_or(false);
                                }
                                audio.trigger(SfxCue::UiClick);
                            }
                            if rw_menu_button(ui, &prof_lbl, accent_cyan, half_sz).clicked() {
                                runner.input.show_profiler_overlay =
                                    !runner.input.show_profiler_overlay;
                                audio.trigger(SfxCue::UiClick);
                            }
                        });

                        // Inline Live Leaderboard selector (`Off / Income / Army / Bldgs / Total / Credits` + `Players / Teams`)
                        ui.separator();
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Leaderboard:")
                                    .strong()
                                    .size(11.0)
                                    .color(accent_cyan),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let grp_lbl = if runner.leaderboard_group_by_team {
                                        "Teams"
                                    } else {
                                        "Players"
                                    };
                                    if rw_micro_button(
                                        ui,
                                        grp_lbl,
                                        accent_amber,
                                        runner.leaderboard_group_by_team,
                                        Vec2::new(52.0, 18.0),
                                    )
                                    .clicked()
                                    {
                                        runner.leaderboard_group_by_team =
                                            !runner.leaderboard_group_by_team;
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                },
                            );
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                            for metric in LeaderboardMetric::ALL {
                                let active = runner.leaderboard_metric == metric;
                                if rw_micro_button(
                                    ui,
                                    metric.label(),
                                    if active { accent_emerald } else { accent_cyan },
                                    active,
                                    Vec2::new(96.0, 19.0),
                                )
                                .clicked()
                                {
                                    runner.leaderboard_metric = metric;
                                    audio.trigger(SfxCue::UiClick);
                                }
                            }
                        });

                        ui.add_space(4.0);
                        if is_mp_host
                            && rw_menu_button(ui, "Return to Battleroom", accent_emerald, btn_sz)
                                .on_hover_text(
                                    "Return all connected players to the Multiplayer Battleroom",
                                )
                                .clicked()
                        {
                            runner.input.confirm_surrender_modal = false;
                            runner.input.show_pause_menu = false;
                            action.return_to_battleroom = true;
                            audio.trigger(SfxCue::UiClick);
                        }
                        if matches!(
                            runner.mode,
                            GameModeKind::Skirmish | GameModeKind::Multiplayer
                        ) && !runner.is_local_observer()
                            && runner.match_outcome.is_none()
                        {
                            if let Some((votes, total)) = runner.surrender_prompt {
                                ui.label(format!("Votes to surrender {votes}/{total}"));
                            }
                            if runner.input.confirm_surrender_modal {
                                elevated_card_frame(accent_red).show(ui, |ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new("Are you sure you want to surrender?")
                                                .strong()
                                                .size(11.5)
                                                .color(accent_red),
                                        )
                                        .wrap(),
                                    );
                                    if runner.mode == GameModeKind::Multiplayer {
                                        ui.small("Idle teammates who haven’t voted are excluded after 60 seconds, or 160 seconds if their last order came after three minutes. Sharing stays unchanged.");
                                    }
                                    ui.add_space(4.0);
                                    ui.horizontal(|ui| {
                                        let c_w = ((btn_w - 22.0) * 0.5).floor().max(80.0);
                                        if rw_menu_button(
                                            ui,
                                            "Confirm Surrender",
                                            accent_red,
                                            Vec2::new(c_w, 24.0),
                                        )
                                        .clicked()
                                        {
                                            runner.input.confirm_surrender_modal = false;
                                            runner.input.show_pause_menu = false;
                                            runner.trigger_surrender();
                                            audio.trigger(SfxCue::ErrorAlert);
                                        }
                                        if rw_menu_button(
                                            ui,
                                            "Cancel",
                                            RW_BORDER_SLATE,
                                            Vec2::new(c_w, 24.0),
                                        )
                                        .clicked()
                                        {
                                            runner.input.confirm_surrender_modal = false;
                                            audio.trigger(SfxCue::UiClick);
                                        }
                                    });
                                });
                            } else if rw_menu_button(ui, "Surrender", accent_amber, btn_sz)
                                .clicked()
                            {
                                runner.input.confirm_surrender_modal = true;
                                audio.trigger(SfxCue::UiClick);
                            }
                        }
                        if rw_menu_button(ui, "Main Menu", accent_red, btn_sz).clicked() {
                            runner.input.confirm_surrender_modal = false;
                            runner.input.return_to_pause_after_keybinds = false;
                            runner.input.show_pause_menu = false;
                            runner.input.pause_before_menu = None;
                            action.return_to_menu = true;
                            audio.trigger(SfxCue::UiClick);
                        }
                    });
            });
            let r = card.response.rect;
            ui.painter().line_segment(
                [
                    Pos2::new(r.left() + 1.0, r.top() + 1.0),
                    Pos2::new(r.right() - 1.0, r.top() + 1.0),
                ],
                Stroke::new(2.0, accent_cyan),
            );
        });
    ctx.move_to_top(area_resp.response.layer_id);
}

/// Pause Menu Players List sub-panel displaying every commander, team, controller, and status.
#[allow(clippy::too_many_lines)]
fn draw_players_list_overlay(
    ctx: &Context,
    runner: &mut MatchRunner,
    audio: &mut SynthAudioEngine,
) {
    let accent_cyan = RW_ACCENT_CYAN;
    let accent_emerald = RW_ACCENT_EMERALD;
    let accent_amber = RW_ACCENT_AMBER;
    let accent_red = RW_ACCENT_RED;
    let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
    let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

    let screen = ctx.content_rect();
    let card_w = (screen.width() - 48.0).clamp(240.0, 520.0);
    let scroll_h = (screen.height() - 172.0).clamp(90.0, 320.0);
    let inner_max_h = (screen.height() - 48.0).clamp(160.0, 410.0);
    let players = runner.world.config().players.clone();
    let viewer = runner.active_viewer_team();
    let can_see_all = !runner.is_leaderboard_fow_redacted();

    let area_resp = egui::Area::new(egui::Id::unique("rw_in_game_players_list"))
        .order(Order::Foreground)
        .default_size(Vec2::new(card_w + 22.0, inner_max_h + 22.0))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .show(ctx, |ui| {
            let card = rw_menu_panel_frame(accent_cyan).show(ui, |ui| {
                ui.set_width(card_w);
                ui.set_max_width(card_w);
                ui.set_max_height(inner_max_h);
                section_header(ui, "Match Players", accent_cyan);
                egui::ScrollArea::both()
                    .id_salt("rw_players_list_scroll")
                    .max_height(scroll_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        egui::Grid::new("rw_players_list_grid")
                            .striped(true)
                            .spacing(Vec2::new(10.0, 5.0))
                            .show(ui, |ui| {
                                for hdr in ["Team", "Commander", "Control", "Status", "Income"] {
                                    ui.label(
                                        RichText::new(hdr).strong().size(11.0).color(text_muted),
                                    );
                                }
                                ui.end_row();
                                for slot in &players {
                                    let tcol = crate::theme::owner_color32_for_config(
                                        runner.world.config(),
                                        slot.id,
                                        slot.team,
                                    );
                                    neon_badge(
                                        ui,
                                        &format!(
                                            "{} {}",
                                            crate::theme::team_shape_glyph(slot.team),
                                            crate::theme::team_short_label(slot.team)
                                        ),
                                        tcol,
                                    );
                                    ui.label(
                                        RichText::new(truncate_display_name(&slot.name, 20))
                                            .strong()
                                            .size(11.5)
                                            .color(text_primary),
                                    );
                                    let ctrl_lbl = match slot.control {
                                        PlayerControl::Human => "Human",
                                        PlayerControl::Ai => "Computer",
                                        PlayerControl::Observer => "Spectator",
                                        PlayerControl::DeterministicAi => "AI",
                                    };
                                    ui.label(RichText::new(ctrl_lbl).size(11.0).color(accent_cyan));
                                    // UI-034: Per-seat live status from observer, concession, disconnect & elimination
                                    let status = runner.seat_live_status(slot);
                                    let status_col = match status {
                                        crate::match_runner::SeatLiveStatus::Observing => accent_cyan,
                                        crate::match_runner::SeatLiveStatus::Conceded
                                        | crate::match_runner::SeatLiveStatus::DisconnectedAiTakeover
                                        | crate::match_runner::SeatLiveStatus::Disconnected => {
                                            accent_amber
                                        }
                                        crate::match_runner::SeatLiveStatus::Defeated => accent_red,
                                        crate::match_runner::SeatLiveStatus::Active => accent_emerald,
                                    };
                                    neon_badge(ui, status.label(), status_col);
                                    let inc_str = if slot.control == PlayerControl::Observer {
                                        String::from("—")
                                    } else if can_see_all || slot.team == viewer {
                                        format!("+${}/s", runner.player_income_per_sec(slot.id))
                                    } else {
                                        String::from("—")
                                    };
                                    ui.label(
                                        RichText::new(inc_str)
                                            .monospace()
                                            .size(11.0)
                                            .color(accent_amber),
                                    );
                                    ui.end_row();
                                }
                            });
                    });
                // UI-022: Personal "Allow allies to control my units" toggle with explicit disabled reasons
                ui.add_space(6.0);
                let share_disabled_reason = runner.share_control_disabled_reason();
                let mut share_allowed = runner.is_local_share_control_allowed();
                ui.horizontal_wrapped(|ui| {
                    let cb = ui
                        .add_enabled(
                            share_disabled_reason.is_none(),
                            egui::Checkbox::new(
                                &mut share_allowed,
                                "Allow allies to control my units",
                            ),
                        )
                        .on_hover_text(
                            "Opt in or out of allied shared unit control for your own units (-share on / -share off).",
                        );
                    if let Some(reason) = share_disabled_reason {
                        let _ = cb.on_disabled_hover_text(reason);
                        ui.label(RichText::new(format!("({reason})")).size(10.5).color(text_muted));
                    } else if cb.changed() {
                        let _ = runner.set_local_share_control_allowed(share_allowed);
                        audio.trigger(SfxCue::UiClick);
                    }
                });
                ui.add_space(6.0);
                if rw_menu_button(ui, "Back", accent_cyan, Vec2::new(120.0, 26.0)).clicked() {
                    runner.input.show_players_panel = false;
                    audio.trigger(SfxCue::UiClick);
                }
            });
            let r = card.response.rect;
            ui.painter().line_segment(
                [
                    Pos2::new(r.left() + 1.0, r.top() + 1.0),
                    Pos2::new(r.right() - 1.0, r.top() + 1.0),
                ],
                Stroke::new(2.0, accent_cyan),
            );
        });
    ctx.move_to_top(area_resp.response.layer_id);
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
enum UnitEncyclopediaSort {
    #[default]
    Default,
    Name,
    Cost,
    Hp,
    Tier,
    Dps,
}

impl UnitEncyclopediaSort {
    const ALL: [Self; 6] = [
        Self::Default,
        Self::Name,
        Self::Cost,
        Self::Hp,
        Self::Tier,
        Self::Dps,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Name => "Name",
            Self::Cost => "Cost",
            Self::Hp => "HP",
            Self::Tier => "Tier",
            Self::Dps => "DPS",
        }
    }
}

/// Computes `(completed_objectives, total_objectives)` for the active scenario map (`UI-019`).
#[must_use]
pub fn scenario_objective_progress(world: &rw_sim::SimWorld) -> (usize, usize) {
    let Some(scen) = world.map().scenario.as_ref() else {
        return (0, 0);
    };
    // P2CU-101: Delegate directly to `ScenarioRuntime::objective_progress` so resettable
    // `deactivatedBy` objectives reflect live `st.active` state rather than `activated_once`!
    if let Some(rt) = world.scenario_runtime() {
        return rt.objective_progress(scen);
    }
    let total = scen
        .triggers
        .iter()
        .filter(|t| matches!(t.kind, rw_sim::map::ScenarioTriggerKind::Objective { .. }))
        .count();
    (0, total)
}

/// Computes peak sustained single-target weapon DPS for `uid` using the canonical
/// mode/target/cooldown-aware [`describe_unit_weapons`] readout (`CN-024`, `UI-018`).
#[must_use]
pub fn estimate_unit_dps(registry: &BakedRegistry, uid: UnitTypeId) -> f32 {
    let Some(proto) = registry.unit(uid) else {
        return 0.0;
    };
    let readout = describe_unit_weapons(None, registry, proto, None);
    readout
        .peak_ground_dps
        .max(readout.peak_air_dps)
        .max(readout.peak_sub_dps)
}

/// Searchable Help & Unit Stats Encyclopedia modal covering all 121 registered units & structures.
/// Accessible from both the Main Menu (`Unit Reference`) and In-Game Pause Menu (`Unit Reference`).
pub fn draw_unit_encyclopedia_modal(
    ctx: &Context,
    registry: &BakedRegistry,
    search_query: &mut String,
    category: &mut UnitEncyclopediaCategory,
    selected_unit: &mut Option<UnitTypeId>,
    open: &mut bool,
    audio: &mut SynthAudioEngine,
) {
    draw_unit_encyclopedia_modal_with_world(
        ctx,
        registry,
        None,
        search_query,
        category,
        selected_unit,
        open,
        audio,
    );
}

/// Variant of [`draw_unit_encyclopedia_modal`] that also consults live [`rw_sim::SimWorld`]
/// `work.toml` build-rate rules for exact structure and unit build times (`CN-025`).
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub fn draw_unit_encyclopedia_modal_with_world(
    ctx: &Context,
    registry: &BakedRegistry,
    world: Option<&rw_sim::SimWorld>,
    search_query: &mut String,
    category: &mut UnitEncyclopediaCategory,
    selected_unit: &mut Option<UnitTypeId>,
    open: &mut bool,
    audio: &mut SynthAudioEngine,
) {
    draw_unit_encyclopedia_modal_with_inset(
        ctx,
        registry,
        world,
        0.0,
        search_query,
        category,
        selected_unit,
        open,
        audio,
    );
}

/// Variant of [`draw_unit_encyclopedia_modal_with_world`] with an optional `top_inset` so the
/// Main Menu Help Hub top tab bar is never occluded on compact viewports (`P2CU-105`).
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub fn draw_unit_encyclopedia_modal_with_inset(
    ctx: &Context,
    registry: &BakedRegistry,
    world: Option<&rw_sim::SimWorld>,
    top_inset: f32,
    search_query: &mut String,
    category: &mut UnitEncyclopediaCategory,
    selected_unit: &mut Option<UnitTypeId>,
    open: &mut bool,
    audio: &mut SynthAudioEngine,
) {
    draw_unit_encyclopedia_modal_inner(
        ctx,
        registry,
        world,
        None,
        TeamId(0),
        top_inset,
        search_query,
        category,
        selected_unit,
        open,
        audio,
    );
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn draw_unit_encyclopedia_modal_inner(
    ctx: &Context,
    registry: &BakedRegistry,
    world: Option<&rw_sim::SimWorld>,
    viewer_player: Option<rw_types::PlayerId>,
    viewer_team: TeamId,
    top_inset: f32,
    search_query: &mut String,
    category: &mut UnitEncyclopediaCategory,
    selected_unit: &mut Option<UnitTypeId>,
    open: &mut bool,
    audio: &mut SynthAudioEngine,
) {
    let accent_cyan = RW_ACCENT_CYAN;
    let accent_amber = RW_ACCENT_AMBER;
    let accent_emerald = RW_ACCENT_EMERALD;
    let accent_red = RW_ACCENT_RED;
    let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
    let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

    let screen = ctx.content_rect();
    let win_w = (screen.width() - 48.0).clamp(240.0, 860.0);
    let win_h = (screen.height() - 48.0 - top_inset).clamp(180.0, 540.0);
    let anchor_offset = Vec2::new(0.0, top_inset * 0.5);

    let area_resp = egui::Area::new(egui::Id::unique("rw_unit_encyclopedia_modal"))
        .order(Order::Foreground)
        .default_size(Vec2::new(win_w + 22.0, win_h + 22.0))
        .anchor(Align2::CENTER_CENTER, anchor_offset)
        .show(ctx, |ui| {
            let card = rw_menu_panel_frame(accent_cyan).show(ui, |ui| {
                ui.set_width(win_w);
                ui.set_max_width(win_w);
                ui.set_max_height(win_h);

                // Header row
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "Unit Reference & Help ({} units)",
                            registry.units.len()
                        ))
                        .strong()
                        .size(16.0)
                        .color(text_primary),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if rw_menu_button(ui, "Close", accent_red, Vec2::new(76.0, 24.0)).clicked()
                        {
                            *open = false;
                            audio.trigger(SfxCue::UiClick);
                        }
                    });
                });

                // Search & Category filter row
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                    ui.label(RichText::new("Search:").size(11.5).color(text_muted));
                    ui.add(
                        egui::TextEdit::singleline(search_query)
                            .hint_text("Filter by name or code...")
                            .desired_width(165.0),
                    );
                    for cat in UnitEncyclopediaCategory::ALL {
                        let active = *category == cat;
                        if rw_micro_button(
                            ui,
                            cat.label(),
                            if active { accent_emerald } else { accent_cyan },
                            active,
                            Vec2::new(0.0, 20.0),
                        )
                        .clicked()
                        {
                            *category = cat;
                            audio.trigger(SfxCue::UiClick);
                        }
                    }
                });
                let sort_id = egui::Id::unique("rw_unit_encyclopedia_sort");
                let mut sort_mode =
                    ctx.data_mut(|d| d.get_temp::<UnitEncyclopediaSort>(sort_id).unwrap_or_default());
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                    ui.label(RichText::new("Sort:").size(11.0).color(text_muted));
                    for mode in UnitEncyclopediaSort::ALL {
                        let active = sort_mode == mode;
                        if rw_micro_button(
                            ui,
                            mode.label(),
                            if active { accent_amber } else { accent_cyan },
                            active,
                            Vec2::new(0.0, 18.0),
                        )
                        .clicked()
                        {
                            sort_mode = mode;
                            ctx.data_mut(|d| d.insert_temp(sort_id, sort_mode));
                            audio.trigger(SfxCue::UiClick);
                        }
                    }
                });
                ui.separator();

                let q = search_query.trim().to_ascii_lowercase();
                // P2CU-042: Precompute row metadata ONCE per unit (using live `world.unit_profile`
                // when available) for a single O(N) pass and Schwartzian sorting!
                let mut rows_meta: Vec<(UnitTypeId, i32, u8, i32, f32)> = registry
                    .units
                    .iter()
                    .filter_map(|p| {
                        let derived;
                        let sim_p = if let Some(w) = world {
                            w.unit_profile(p.id)
                        } else {
                            derived = rw_sim::UnitSimProfile::derive_from_proto_in_registry(
                                p, registry,
                            );
                            &derived
                        };
                        let is_struct = sim_p.is_structure;
                        let is_exp = editor_experimental(p);
                        let is_sandbox = sim_p.sandbox_only;
                        let cat_ok = match *category {
                            UnitEncyclopediaCategory::All => true,
                            UnitEncyclopediaCategory::Land => {
                                !is_struct
                                    && matches!(
                                        p.move_domain,
                                        MoveDomain::Land
                                            | MoveDomain::Hover
                                            | MoveDomain::Amphibious
                                    )
                            }
                            UnitEncyclopediaCategory::Air => {
                                !is_struct && p.move_domain == MoveDomain::Air
                            }
                            UnitEncyclopediaCategory::Sea => {
                                !is_struct && p.move_domain == MoveDomain::Naval
                            }
                            UnitEncyclopediaCategory::Buildings => is_struct,
                            UnitEncyclopediaCategory::Exp => is_exp,
                            UnitEncyclopediaCategory::Sandbox => is_sandbox,
                        };
                        if !cat_ok
                            || (!q.is_empty()
                                && !p.display_name.to_ascii_lowercase().contains(&q)
                                && !p.code_name.to_ascii_lowercase().contains(&q))
                        {
                            return None;
                        }
                        let cost = effective_unit_display_cost(p, sim_p);
                        let hp_total = p.max_hp.saturating_add(p.max_shield);
                        let dps = if sort_mode == UnitEncyclopediaSort::Dps {
                            let ro = describe_unit_weapons(world, registry, p, None);
                            ro.peak_ground_dps
                                .max(ro.peak_air_dps)
                                .max(ro.peak_sub_dps)
                        } else {
                            0.0
                        };
                        Some((p.id, cost, sim_p.tech_tier, hp_total, dps))
                    })
                    .collect();

                match sort_mode {
                    UnitEncyclopediaSort::Default => {}
                    UnitEncyclopediaSort::Name => {
                        rows_meta.sort_by(|a, b| {
                            let na = registry.unit(a.0).map_or("", |u| u.display_name.as_str());
                            let nb = registry.unit(b.0).map_or("", |u| u.display_name.as_str());
                            na.to_ascii_lowercase().cmp(&nb.to_ascii_lowercase())
                        });
                    }
                    UnitEncyclopediaSort::Cost => {
                        rows_meta.sort_by_key(|r| r.1);
                    }
                    UnitEncyclopediaSort::Hp => {
                        rows_meta.sort_by_key(|r| std::cmp::Reverse(r.3));
                    }
                    UnitEncyclopediaSort::Tier => {
                        rows_meta.sort_by_key(|r| r.2);
                    }
                    UnitEncyclopediaSort::Dps => {
                        rows_meta.sort_by(|a, b| b.4.total_cmp(&a.4));
                    }
                }
                let filtered: Vec<(UnitTypeId, i32)> =
                    rows_meta.iter().map(|&(id, cost, ..)| (id, cost)).collect();

                if selected_unit.is_none_or(|id| !filtered.iter().any(|&(fid, _)| fid == id)) {
                    *selected_unit = filtered.first().map(|&(id, _)| id);
                }

                let body_h = (ui.available_height() - 4.0).max(80.0);
                ui.columns(2, |cols| {
                    // Left: Scrollable list of units with sprite thumbnail + cost
                    egui::ScrollArea::vertical()
                        .id_salt("rw_unit_encyclopedia_list")
                        .max_height(body_h)
                        .show(&mut cols[0], |ui| {
                            if filtered.is_empty() {
                                ui.label(
                                    RichText::new("No matching units found.")
                                        .size(11.5)
                                        .color(text_muted),
                                );
                            }
                            for &(uid, row_cost) in &filtered {
                                let Some(proto) = registry.unit(uid) else {
                                    continue;
                                };
                                let is_sel = *selected_unit == Some(uid);
                                let row_w = (ui.available_width() - 8.0).max(100.0);
                                let (rect, resp) =
                                    ui.allocate_exact_size(Vec2::new(row_w, 28.0), Sense::click());
                                let p = ui.painter();
                                p.rect_filled(
                                    rect,
                                    CornerRadius::same(2),
                                    if is_sel {
                                        Color32::from_rgba_unmultiplied(18, 44, 62, 240)
                                    } else if resp.hovered() {
                                        Color32::from_rgba_unmultiplied(22, 34, 48, 232)
                                    } else {
                                        Color32::from_rgba_unmultiplied(14, 20, 30, 224)
                                    },
                                );
                                p.rect_stroke(
                                    rect,
                                    CornerRadius::same(2),
                                    Stroke::new(
                                        1.0,
                                        if is_sel { accent_cyan } else { RW_BORDER_SLATE },
                                    ),
                                    StrokeKind::Inside,
                                );
                                let thumb_r = Rect::from_min_size(
                                    Pos2::new(rect.min.x + 3.0, rect.min.y + 3.0),
                                    Vec2::splat(22.0),
                                );
                                paint_unit_thumbnail(
                                    ctx,
                                    p,
                                    thumb_r,
                                    &proto.code_name,
                                    0,
                                    Color32::WHITE,
                                );
                                let cost_txt = format!("${row_cost}");
                                #[allow(clippy::cast_precision_loss)]
                                let cost_budget = (cost_txt.len() as f32 * 6.8 + 10.0).max(46.0);
                                let name_max_x = (rect.max.x - cost_budget - 4.0).max(rect.min.x + 34.0);
                                let name_clip = Rect::from_min_max(
                                    Pos2::new(rect.min.x + 28.0, rect.min.y),
                                    Pos2::new(name_max_x, rect.max.y),
                                );
                                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                                let max_name_chars = ((name_clip.width() / 6.6).floor() as usize).clamp(6, 28);
                                let clipped_p = p.with_clip_rect(name_clip);
                                clipped_p.text(
                                    Pos2::new(rect.min.x + 30.0, rect.center().y),
                                    Align2::LEFT_CENTER,
                                    truncate_display_name(
                                        primary_unit_name(&proto.display_name),
                                        max_name_chars,
                                    ),
                                    FontId::proportional(11.5),
                                    if is_sel { Color32::WHITE } else { text_primary },
                                );
                                p.text(
                                    Pos2::new(rect.max.x - 6.0, rect.center().y),
                                    Align2::RIGHT_CENTER,
                                    cost_txt,
                                    FontId::monospace(10.5),
                                    accent_amber,
                                );
                                if resp.clicked() {
                                    *selected_unit = Some(uid);
                                    audio.trigger(SfxCue::UiClick);
                                }
                                ui.add_space(2.0);
                            }
                        });

                    // Right: Full Unit Stats & Weapons Detail Card
                    egui::ScrollArea::both()
                        .id_salt("rw_unit_encyclopedia_detail")
                        .max_height(body_h)
                        .show(&mut cols[1], |ui| {
                            if let Some(uid) = *selected_unit
                                && let Some(proto) = registry.unit(uid)
                            {
                                let derived_sel_prof;
                                let sim_prof = if let Some(w) = world {
                                    w.unit_profile(uid)
                                } else {
                                    derived_sel_prof =
                                        rw_sim::UnitSimProfile::derive_from_proto_in_registry(
                                            proto, registry,
                                        );
                                    &derived_sel_prof
                                };
                                ui.horizontal(|ui| {
                                    let (tr, _) =
                                        ui.allocate_exact_size(Vec2::splat(48.0), Sense::hover());
                                    ui.painter().rect_filled(
                                        tr,
                                        CornerRadius::same(3),
                                        Color32::from_rgb(10, 15, 24),
                                    );
                                    paint_unit_thumbnail(
                                        ctx,
                                        ui.painter(),
                                        tr.shrink(2.0),
                                        &proto.code_name,
                                        0,
                                        Color32::WHITE,
                                    );
                                    ui.painter().rect_stroke(
                                        tr,
                                        CornerRadius::same(3),
                                        Stroke::new(1.2, accent_cyan),
                                        StrokeKind::Inside,
                                    );
                                    ui.vertical(|ui| {
                                        ui.label(
                                            RichText::new(primary_unit_name(&proto.display_name))
                                                .strong()
                                                .size(15.0)
                                                .color(text_primary),
                                        );
                                        ui.horizontal_wrapped(|ui| {
                                            let tier = sim_prof.tech_tier;
                                            neon_badge(ui, &format!("Tier {tier}"), accent_cyan);
                                            neon_badge(
                                                ui,
                                                &format!("{:?}", proto.move_domain),
                                                accent_emerald,
                                            );
                                            if sim_prof.sandbox_only
                                                || proto.traits.sandbox_only == Some(true)
                                            {
                                                neon_badge(ui, "Sandbox", accent_amber);
                                            }
                                        });
                                    });
                                });
                                ui.add_space(6.0);

                                let build_s =
                                    effective_unit_build_time_secs(world, proto, sim_prof);
                                let display_cost = effective_unit_display_cost(proto, sim_prof);
                                let attack_info = format_unit_attack_cadence(registry, uid);
                                let role_str = proto.traits.role.as_deref().unwrap_or(
                                    if sim_prof.is_structure {
                                        "Structure"
                                    } else {
                                        "Combat"
                                    },
                                );

                                egui::Grid::new("rw_encyclopedia_stats_grid")
                                    .num_columns(2)
                                    .striped(true)
                                    .spacing(Vec2::new(14.0, 4.0))
                                    .show(ui, |ui| {
                                        ui.label(RichText::new("Role:").color(text_muted));
                                        ui.label(RichText::new(role_str).strong());
                                        ui.end_row();
                                        ui.label(
                                            RichText::new("Cost / Build Time:").color(text_muted),
                                        );
                                        ui.label(
                                            RichText::new(format!(
                                                "{}  ({build_s:.1}s)",
                                                format_credits(display_cost)
                                            ))
                                            .monospace()
                                            .color(accent_amber),
                                        );
                                        ui.end_row();
                                        let armour = sim_prof.armour.max(proto.traits.armour);
                                        ui.label(
                                            RichText::new("HP / Shield / Armour:")
                                                .color(text_muted),
                                        );
                                        ui.label(
                                            RichText::new(format!(
                                                "{} HP  |  {} Shield  |  {armour} Armour",
                                                proto.max_hp, proto.max_shield
                                            ))
                                            .monospace(),
                                        );
                                        ui.end_row();
                                        ui.label(RichText::new("Speed / Sight:").color(text_muted));
                                        let sight_tiles = proto.sight_range.to_f32();
                                        ui.label(
                                            RichText::new(format!(
                                                "{:.2}  |  {sight_tiles:.1} tiles",
                                                proto.move_speed.to_f32(),
                                            ))
                                            .monospace(),
                                        );
                                        ui.end_row();
                                        if sim_prof.is_structure {
                                            let layout = rw_sim::StructureLayout::for_unit(
                                                proto,
                                                sim_prof.requires_resource_node,
                                            );
                                            let fp_txt = if layout.padding == [0; 4] {
                                                format!("{}×{} tiles", layout.size[0], layout.size[1])
                                            } else {
                                                let cw = i32::from(layout.size[0])
                                                    + i32::from(layout.padding[0])
                                                    + i32::from(layout.padding[2]);
                                                let ch = i32::from(layout.size[1])
                                                    + i32::from(layout.padding[1])
                                                    + i32::from(layout.padding[3]);
                                                format!(
                                                    "{}×{} tiles ({cw}×{ch} clearance)",
                                                    layout.size[0], layout.size[1]
                                                )
                                            };
                                            ui.label(
                                                RichText::new("Footprint:").color(text_muted),
                                            );
                                            ui.label(
                                                RichText::new(fp_txt)
                                                    .monospace()
                                                    .color(text_primary),
                                            );
                                            ui.end_row();
                                        }
                                        if sim_prof.build_range > Fixed::ZERO
                                            || sim_prof.deployed_build_range.is_some()
                                        {
                                            let base_br =
                                                sim_prof.build_range.to_f32();
                                            let br_txt = if let Some(dep) =
                                                sim_prof.deployed_build_range
                                            {
                                                let dep_br = dep.to_f32();
                                                if (dep_br - base_br).abs() > 0.05 {
                                                    format!(
                                                        "{base_br:.1}t ({dep_br:.1}t deployed)"
                                                    )
                                                } else {
                                                    format!("{base_br:.1} tiles")
                                                }
                                            } else {
                                                format!("{base_br:.1} tiles")
                                            };
                                            ui.label(
                                                RichText::new("Build Range:").color(text_muted),
                                            );
                                            ui.label(
                                                RichText::new(br_txt)
                                                    .monospace()
                                                    .color(accent_cyan),
                                            );
                                            ui.end_row();
                                        }
                                        if sim_prof.radar_range > Fixed::ZERO {
                                            let radar_t = sim_prof.radar_range.to_f32();
                                            ui.label(
                                                RichText::new("Radar Range:").color(text_muted),
                                            );
                                            ui.label(
                                                RichText::new(format!("{radar_t:.1} tiles"))
                                                    .monospace()
                                                    .color(accent_cyan),
                                            );
                                            ui.end_row();
                                        }
                                        if let Some(ld) = sim_prof.laser_defense {
                                            ui.label(
                                                RichText::new("Laser Defense:").color(text_muted),
                                            );
                                            ui.label(
                                                RichText::new(format!(
                                                    "{:.1} tiles  |  {} charges",
                                                    ld.range.to_f32(),
                                                    ld.max_charges
                                                ))
                                                .monospace()
                                                .color(accent_emerald),
                                            );
                                            ui.end_row();
                                        }
                                        if let Some(an) = sim_prof.anti_nuke_spec {
                                            ui.label(
                                                RichText::new("Anti-Nuke Range:")
                                                    .color(text_muted),
                                            );
                                            ui.label(
                                                RichText::new(format!(
                                                    "{:.1}t detect / {:.1}t cover  |  max {}",
                                                    an.intercept_radius.to_f32(),
                                                    an.target_intercept_radius.to_f32(),
                                                    an.max_stored
                                                ))
                                                .monospace()
                                                .color(accent_cyan),
                                            );
                                            ui.end_row();
                                        }
                                        if let Some((cadence, range)) = attack_info {
                                            ui.label(
                                                RichText::new("Attack / Range:").color(text_muted),
                                            );
                                            ui.label(
                                                RichText::new(format!(
                                                    "{cadence}  |  {range:.1} tiles"
                                                ))
                                                .monospace()
                                                .color(accent_amber),
                                            );
                                            ui.end_row();
                                        }
                                        let base_income = if sim_prof.income_per_sec != 0 {
                                            sim_prof.income_per_sec
                                        } else {
                                            proto.traits.income_per_sec.unwrap_or(0)
                                        };
                                        let eff_income = effective_unit_income_per_sec(
                                            world,
                                            viewer_player,
                                            viewer_team,
                                            base_income,
                                            sim_prof.generation_delay_ticks,
                                        );
                                        if eff_income > 0 {
                                            ui.label(
                                                RichText::new("Passive Income:").color(text_muted),
                                            );
                                            ui.label(
                                                RichText::new(format!("+${eff_income}/s"))
                                                    .monospace()
                                                    .color(accent_emerald),
                                            );
                                            ui.end_row();
                                        } else if eff_income < 0 {
                                            ui.label(
                                                RichText::new("Passive Upkeep:").color(text_muted),
                                            );
                                            ui.label(
                                                RichText::new(format!(
                                                    "-${}/s",
                                                    eff_income.unsigned_abs()
                                                ))
                                                .monospace()
                                                .color(accent_amber),
                                            );
                                            ui.end_row();
                                        }
                                        if sim_prof.repair_per_sec > Fixed::ZERO {
                                            ui.label(
                                                RichText::new("Repair Rate:").color(text_muted),
                                            );
                                            ui.label(
                                                RichText::new(format!(
                                                    "+{:.1} HP/s",
                                                    sim_prof.repair_per_sec.to_f32()
                                                ))
                                                .monospace()
                                                .color(accent_emerald),
                                            );
                                            ui.end_row();
                                        }
                                        if sim_prof.build_power > 0 {
                                            ui.label(
                                                RichText::new("Build / Reclaim:").color(text_muted),
                                            );
                                            let recl = if sim_prof.can_reclaim {
                                                "Can reclaim"
                                            } else {
                                                "No reclaim"
                                            };
                                            ui.label(
                                                RichText::new(format!(
                                                    "Power {}  |  {recl}",
                                                    sim_prof.build_power
                                                ))
                                                .monospace()
                                                .color(accent_cyan),
                                            );
                                            ui.end_row();
                                        }
                                        if sim_prof.shield_regen_per_sec > Fixed::ZERO {
                                            ui.label(
                                                RichText::new("Shield Regen:").color(text_muted),
                                            );
                                            ui.label(
                                                RichText::new(format!(
                                                    "+{:.1}/s",
                                                    sim_prof.shield_regen_per_sec.to_f32()
                                                ))
                                                .monospace()
                                                .color(accent_cyan),
                                            );
                                            ui.end_row();
                                        }
                                        if sim_prof.max_energy > Fixed::ZERO {
                                            ui.label(
                                                RichText::new("Weapon Energy:").color(text_muted),
                                            );
                                            ui.label(
                                                RichText::new(format!(
                                                    "{:.0}  (+{:.1}/s)",
                                                    sim_prof.max_energy.to_f32(),
                                                    sim_prof.energy_regen_per_sec.to_f32()
                                                ))
                                                .monospace()
                                                .color(accent_cyan),
                                            );
                                            ui.end_row();
                                        }
                                        if let Some(ns) = sim_prof.nuke_spec {
                                            ui.label(
                                                RichText::new("Nuclear Silo:").color(text_muted),
                                            );
                                            ui.label(
                                                RichText::new(format!(
                                                    "Missile {}  |  Max {} stored",
                                                    format_credits(ns.missile_cost),
                                                    ns.max_stored
                                                ))
                                                .monospace()
                                                .color(accent_red),
                                            );
                                            ui.end_row();
                                        }
                                        if sim_prof.self_repair_per_sec > Fixed::ZERO {
                                            ui.label(
                                                RichText::new("Self-Repair:").color(text_muted),
                                            );
                                            ui.label(
                                                RichText::new(format!(
                                                    "+{:.1} HP/s",
                                                    sim_prof.self_repair_per_sec.to_f32()
                                                ))
                                                .monospace()
                                                .color(accent_emerald),
                                            );
                                            ui.end_row();
                                        }
                                        if sim_prof.transport_capacity > 0 {
                                            ui.label(RichText::new("Transport:").color(text_muted));
                                            ui.label(
                                                RichText::new(format!(
                                                    "{} passenger slots",
                                                    sim_prof.transport_capacity
                                                ))
                                                .monospace()
                                                .color(accent_cyan),
                                            );
                                            ui.end_row();
                                        }
                                        if sim_prof.max_module_slots > 0 {
                                            ui.label(
                                                RichText::new("Module Hardpoints:")
                                                    .color(text_muted),
                                            );
                                            ui.label(
                                                RichText::new(format!(
                                                    "{} customizable slots",
                                                    sim_prof.max_module_slots
                                                ))
                                                .monospace()
                                                .color(accent_cyan),
                                            );
                                            ui.end_row();
                                        }
                                        let mut special_traits: Vec<String> = Vec::new();
                                        if sim_prof.is_stealth {
                                            special_traits.push(String::from("Stealth"));
                                        }
                                        if sim_prof.detects_stealth_range > Fixed::ZERO {
                                            special_traits.push(format!(
                                                "Detector ({:.1}t)",
                                                sim_prof.detects_stealth_range.to_f32()
                                            ));
                                        }
                                        if sim_prof.can_submerge {
                                            special_traits.push(String::from(
                                                if sim_prof.submerged_only {
                                                    "Submerged"
                                                } else {
                                                    "Submersible"
                                                },
                                            ));
                                        }
                                        if sim_prof.nuke_on_death {
                                            special_traits
                                                .push(String::from("Nuclear Death Detonation"));
                                        }
                                        if !special_traits.is_empty() {
                                            ui.label(RichText::new("Special:").color(text_muted));
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(special_traits.join("  |  "))
                                                        .size(10.5)
                                                        .color(if sim_prof.nuke_on_death {
                                                            accent_red
                                                        } else {
                                                            accent_cyan
                                                        }),
                                                )
                                                .wrap(),
                                            );
                                            ui.end_row();
                                        }
                                    });

                                let sim_prof_details = sim_prof;
                                let resolve_names = |ids: &[UnitTypeId]| -> String {
                                    ids.iter()
                                        .filter_map(|id| {
                                            registry
                                                .unit(*id)
                                                .map(|p| primary_unit_name(&p.display_name))
                                        })
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                };
                                if !sim_prof_details.upgrade_to.is_empty() {
                                    ui.add_space(4.0);
                                    section_header(ui, "Upgrades", accent_emerald);
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(resolve_names(
                                                &sim_prof_details.upgrade_to,
                                            ))
                                            .size(10.5)
                                            .color(text_primary),
                                        )
                                        .wrap(),
                                    );
                                }
                                if !sim_prof_details.can_build.is_empty() {
                                    ui.add_space(4.0);
                                    section_header(
                                        ui,
                                        &format!(
                                            "Can Build ({})",
                                            sim_prof_details.can_build.len()
                                        ),
                                        accent_cyan,
                                    );
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(resolve_names(
                                                &sim_prof_details.can_build,
                                            ))
                                            .size(10.5)
                                            .color(text_primary),
                                        )
                                        .wrap(),
                                    );
                                }
                                if !sim_prof_details.can_produce.is_empty() {
                                    ui.add_space(4.0);
                                    section_header(
                                        ui,
                                        &format!(
                                            "Can Produce ({})",
                                            sim_prof_details.can_produce.len()
                                        ),
                                        accent_cyan,
                                    );
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(resolve_names(
                                                &sim_prof_details.can_produce,
                                            ))
                                            .size(10.5)
                                            .color(text_primary),
                                        )
                                        .wrap(),
                                    );
                                }
                                if !proto.abilities.is_empty() {
                                    ui.add_space(4.0);
                                    section_header(ui, "Abilities", accent_cyan);
                                    for &aid in &proto.abilities {
                                        if let Some(ab) = registry.ability(aid) {
                                            let (_, full_name, _) =
                                                ability_display_meta(ab);
                                            #[allow(clippy::cast_precision_loss)]
                                            let cd_s = ab.cooldown_ticks as f32 / SIM_TICK_HZ as f32;
                                            let mut desc = format!("• {full_name}");
                                            if ab.energy_cost > 0 {
                                                let _ = write!(desc, " — ${}", ab.energy_cost);
                                            }
                                            if ab.cooldown_ticks > 0 {
                                                let _ = write!(desc, " | CD {cd_s:.1}s");
                                            }
                                            if ab.range > Fixed::ZERO {
                                                let _ = write!(
                                                    desc,
                                                    " | Range {:.1}t",
                                                    ab.range.to_f32()
                                                );
                                            }
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(desc)
                                                        .size(10.5)
                                                        .color(text_primary),
                                                )
                                                .wrap(),
                                            );
                                        }
                                    }
                                }

                                // UI-018 & UI-039: Mode/target/cooldown-aware weapon readout +
                                // unit metadata tags (Sandbox-Only, Editor-Hidden, Mass, Turn Speed)
                                let weapon_readout =
                                    describe_unit_weapons(world, registry, proto, None);
                                ui.add_space(4.0);
                                ui.horizontal_wrapped(|ui| {
                                    if sim_prof_details.sandbox_only {
                                        neon_badge(ui, "Sandbox-Only", accent_amber);
                                    }
                                    if proto.traits.show_in_editor == Some(false) {
                                        neon_badge(ui, "Editor-Hidden", RW_BORDER_SLATE);
                                    }
                                    if let Some(mass) = sim_prof_details.contact_mass {
                                        neon_badge(ui, &format!("Mass: {mass}"), accent_cyan);
                                    }
                                    if proto.turn_rate_per_tick > 0 {
                                        neon_badge(
                                            ui,
                                            &format!("Turn: {}/t", proto.turn_rate_per_tick),
                                            accent_cyan,
                                        );
                                    }
                                });
                                if !weapon_readout.channels.is_empty() {
                                    ui.add_space(6.0);
                                    section_header(ui, "Weapons & Theoretical DPS", accent_amber);
                                    let mut dps_parts = Vec::new();
                                    if weapon_readout.peak_ground_dps > 0.1 {
                                        dps_parts.push(format!(
                                            "Ground {:.1}/s",
                                            weapon_readout.peak_ground_dps
                                        ));
                                    }
                                    if weapon_readout.peak_air_dps > 0.1 {
                                        dps_parts.push(format!(
                                            "Air {:.1}/s",
                                            weapon_readout.peak_air_dps
                                        ));
                                    }
                                    if weapon_readout.peak_sub_dps > 0.1 {
                                        dps_parts.push(format!(
                                            "Sub {:.1}/s",
                                            weapon_readout.peak_sub_dps
                                        ));
                                    }
                                    if !dps_parts.is_empty() {
                                        ui.label(
                                            RichText::new(format!(
                                                "Peak Theoretical DPS: {}",
                                                dps_parts.join(" · ")
                                            ))
                                            .strong()
                                            .size(10.5)
                                            .color(accent_amber),
                                        );
                                    }
                                    for ch in &weapon_readout.channels {
                                        let mode_prefix = ch
                                            .mode_tag
                                            .map_or(String::new(), |m| format!("[{m}] "));
                                        let linked_note = if ch.linked_group.is_some() {
                                            " [Linked CD]"
                                        } else {
                                            ""
                                        };
                                        let range_txt = if ch.is_global {
                                            String::from("Global")
                                        } else {
                                            format!("{:.1}t", ch.range_tiles)
                                        };
                                        let splash_txt = ch.splash_damage.map_or_else(
                                            String::new,
                                            |sd| format!(" (+{sd} splash)"),
                                        );
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(format!(
                                                    "• {mode_prefix}{} — {}×{}{splash_txt} / {:.1}s ({:.1} DPS) | Range {range_txt} | [{}]{linked_note}",
                                                    ch.name,
                                                    ch.damage,
                                                    ch.salvo,
                                                    ch.reload_secs,
                                                    ch.dps,
                                                    ch.domains.join("/")
                                                ))
                                                .monospace()
                                                .size(10.5)
                                                .color(text_primary),
                                            )
                                            .wrap(),
                                        );
                                    }
                                    ui.label(
                                        RichText::new(
                                            "Theoretical DPS assumes 0 armor; linked-cooldown channels are mutually exclusive and never summed. 1t = 20 classic units.",
                                        )
                                        .size(9.5)
                                        .color(text_muted),
                                    );
                                }
                            } else {
                                ui.label(
                                    RichText::new(
                                        "Select a unit to inspect its stats and weapons.",
                                    )
                                    .size(11.5)
                                    .color(text_muted),
                                );
                            }
                        });
                });
            });
            let r = card.response.rect;
            ui.painter().line_segment(
                [
                    Pos2::new(r.left() + 1.0, r.top() + 1.0),
                    Pos2::new(r.right() - 1.0, r.top() + 1.0),
                ],
                Stroke::new(2.0, accent_cyan),
            );
        });
    ctx.move_to_top(area_resp.response.layer_id);
}

/// In-match Quick Settings dialog with subtle cyberpunk accent.
#[allow(clippy::too_many_lines)]
fn draw_in_game_settings_overlay(
    ctx: &Context,
    runner: &mut MatchRunner,
    path_bridge: &mut SmartPathBridge,
    audio: &mut SynthAudioEngine,
    action: &mut HudFrameAction,
) {
    let accent_amber = RW_ACCENT_AMBER;
    let accent_cyan = RW_ACCENT_CYAN;
    let accent_emerald = RW_ACCENT_EMERALD;
    let screen = ctx.content_rect();
    let card_w = (screen.width() - 48.0).clamp(240.0, 380.0);
    let scroll_max_h = (screen.height() - 138.0).clamp(100.0, 380.0);
    let inner_max_h = (screen.height() - 48.0).clamp(180.0, 464.0);
    let half_btn_w = ((card_w - 22.0) * 0.5).floor().max(110.0);
    let next_track_hk = runner
        .input
        .keybinds
        .active_primary(KeyAction::NextMusicTrack)
        .map(crate::input::KeyChord::display_label)
        .unwrap_or_default();
    let next_track_lbl = if next_track_hk.is_empty() {
        String::from("Next Track")
    } else {
        format!("Next Track ({next_track_hk})")
    };

    let area_resp = egui::Area::new(egui::Id::unique("rw_in_game_settings_modal"))
        .order(Order::Foreground)
        .default_size(Vec2::new(card_w + 22.0, inner_max_h + 22.0))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .show(ctx, |ui| {
            let card = rw_menu_panel_frame(accent_amber).show(ui, |ui| {
                ui.set_width(card_w);
                ui.set_max_width(card_w);
                ui.set_max_height(inner_max_h);
                section_header(ui, "Quick Settings", accent_amber);
                ui.add_space(4.0);

                egui::ScrollArea::vertical()
                    .id_salt("rw_in_game_settings_scroll")
                    .max_height(scroll_max_h)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        let mut smart_path = path_bridge.enable_human_smart_pathing;
                        let mut auto_micro = path_bridge.enable_offscreen_self_preservation;
                        let mut path_changed = false;
                        if ui
                            .checkbox(&mut smart_path, "Avoid known threats while moving")
                            .changed()
                        {
                            path_changed = true;
                        }
                        if runner.mode != GameModeKind::Replay
                            && ui
                                .checkbox(&mut auto_micro, "Off-screen unit retreat")
                                .changed()
                        {
                            path_changed = true;
                        }
                        if path_changed {
                            path_bridge.set_toggles(smart_path, auto_micro);
                            action.settings_dirty = true;
                        }

                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new("Camera:")
                                    .strong()
                                    .size(11.5)
                                    .color(accent_cyan),
                            );
                            for preset in [ControlsPreset::RwArrows, ControlsPreset::WasdCamera] {
                                let sel = runner.input.keybinds.camera_preset == preset;
                                if rw_micro_button(
                                    ui,
                                    preset.label(),
                                    if sel { accent_emerald } else { accent_amber },
                                    sel,
                                    Vec2::new(124.0, 22.0),
                                )
                                .clicked()
                                {
                                    runner.input.keybinds.apply_camera_preset(preset);
                                    action.settings_dirty = true;
                                    audio.trigger(SfxCue::UiClick);
                                }
                            }
                        });

                        if ui
                            .checkbox(
                                &mut runner.input.keybinds.space_toggles_pause,
                                "Spacebar toggles Pause (default: Deselect All)",
                            )
                            .changed()
                        {
                            action.settings_dirty = true;
                        }

                        ui.separator();
                        let mut audio_preview_changed = false;
                        let mut audio_commit = false;
                        if ui.checkbox(&mut audio.enabled, "Enable Audio").changed() {
                            audio_preview_changed = true;
                            audio_commit = true;
                        }
                        for (val, label) in [
                            (&mut audio.master_volume, "Master Volume"),
                            (&mut audio.sfx_volume, "SFX Volume"),
                            (&mut audio.interface_volume, "Interface Volume"),
                            (&mut audio.music_volume, "Music Volume"),
                        ] {
                            let r = ui.add(egui::Slider::new(val, 0.0..=1.0).text(label));
                            if r.changed() {
                                audio_preview_changed = true;
                            }
                            if r.drag_stopped() || (r.lost_focus() && !r.dragged()) {
                                audio_commit = true;
                            }
                        }
                        if audio_preview_changed {
                            audio.set_interface_volume(audio.interface_volume);
                            audio.sync_params();
                        }
                        if audio_commit {
                            action.settings_dirty = true;
                        }
                        ui.horizontal_wrapped(|ui| {
                            if rw_micro_button(
                                ui,
                                &next_track_lbl,
                                accent_cyan,
                                false,
                                Vec2::new(146.0, 22.0),
                            )
                            .clicked()
                            {
                                audio.next_music_track();
                                audio.trigger(SfxCue::UiClick);
                            }
                            ui.label(
                                RichText::new(audio.current_music_track_name())
                                    .size(10.5)
                                    .color(accent_amber),
                            );
                        });
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .checkbox(&mut runner.input.show_fps, "Show FPS")
                                .changed()
                            {
                                action.settings_dirty = true;
                            }
                            if ui
                                .checkbox(&mut runner.input.show_war_log, "War Log")
                                .changed()
                            {
                                action.settings_dirty = true;
                            }
                            if ui
                                .checkbox(&mut runner.input.minimap_ally_colors, "Ally Colors")
                                .changed()
                            {
                                action.settings_dirty = true;
                            }
                            if ui
                                .checkbox(
                                    &mut runner.input.show_map_pings_on_battlefield,
                                    "World Pings",
                                )
                                .changed()
                            {
                                action.settings_dirty = true;
                            }
                            if ui
                                .checkbox(
                                    &mut runner.input.show_map_pings_on_minimap,
                                    "Minimap Pings",
                                )
                                .changed()
                            {
                                action.settings_dirty = true;
                            }
                        });
                    });

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if rw_menu_button(ui, "Back", accent_cyan, Vec2::new(half_btn_w, 28.0))
                        .clicked()
                    {
                        runner.input.show_in_game_settings = false;
                        audio.trigger(SfxCue::UiClick);
                    }
                    let close_lbl = if runner.mode == GameModeKind::Multiplayer {
                        "Close Menu"
                    } else {
                        "Resume"
                    };
                    if rw_menu_button(ui, close_lbl, accent_emerald, Vec2::new(half_btn_w, 28.0))
                        .clicked()
                    {
                        runner.input.confirm_surrender_modal = false;
                        runner.input.show_in_game_settings = false;
                        runner.input.show_pause_menu = false;
                        runner.input.pause_before_menu = None;
                        if matches!(runner.mode, GameModeKind::Skirmish | GameModeKind::Sandbox) {
                            runner.paused = false;
                        }
                        audio.trigger(SfxCue::UiClick);
                    }
                });
            });
            let r = card.response.rect;
            ui.painter().line_segment(
                [
                    Pos2::new(r.left() + 1.0, r.top() + 1.0),
                    Pos2::new(r.right() - 1.0, r.top() + 1.0),
                ],
                Stroke::new(2.0, accent_amber),
            );
        });
    ctx.move_to_top(area_resp.response.layer_id);
}

fn truncate_display_name(name: &str, max_chars: usize) -> String {
    let mut chars = name.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}…")
    } else {
        collected
    }
}

/// Resolves the badge color for a post-match outcome row by authoritative [`rw_types::PlayerId`]
/// when present (falling back to team color only for aggregate team rows), so allies sharing a
/// team and display callsign never collide (`P4CU-005`).
#[must_use]
pub fn outcome_row_color32(
    config: &rw_types::MatchConfig,
    player_id: Option<rw_types::PlayerId>,
    team: rw_types::TeamId,
) -> Color32 {
    player_id.map_or_else(
        || team_color32_for_config(config, team),
        |pid| crate::theme::owner_color32_for_config(config, pid, team),
    )
}

/// Post-Match Victory / Defeat / Draw dialog with 4 interactive
/// time-series charts (`Income`, `Army Value`, `Building Value`, `Total Value`),
/// `Absolute`/`Relative` & `Players`/`Teams` toggles, and full Kill/Loss Summary breakdown.
#[allow(clippy::too_many_lines)]
fn draw_match_outcome_overlay(
    ctx: &Context,
    runner: &mut MatchRunner,
    outcome: MatchOutcome,
    audio: &mut SynthAudioEngine,
    action: &mut HudFrameAction,
) {
    let screen = ctx.content_rect();
    let accent_cyan = RW_ACCENT_CYAN;
    let accent_amber = RW_ACCENT_AMBER;
    let accent_emerald = RW_ACCENT_EMERALD;
    let accent_red = RW_ACCENT_RED;
    let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
    let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

    let is_observer = runner.is_local_observer();
    let summary = runner.result_summary.as_ref();
    let result_time = summary.map_or_else(
        || runner.formatted_match_timer(),
        crate::match_runner::MatchResultSummary::clock,
    );
    let result_tick = summary.map_or_else(|| runner.world.tick(), |s| s.tick);
    let (banner_title, banner_sub) = runner
        .outcome_banner_text()
        .unwrap_or_else(|| outcome.banner_text(is_observer));
    let frame_accent = if is_observer {
        accent_cyan
    } else {
        match outcome {
            MatchOutcome::Victory { .. } => accent_emerald,
            MatchOutcome::Defeat { .. } => accent_red,
            MatchOutcome::Draw => accent_amber,
        }
    };

    let card_w = (screen.width() - 48.0).clamp(260.0, 720.0);
    let inner_max_h = (screen.height() - 48.0).clamp(200.0, 520.0);
    let is_mp = runner.mode == GameModeKind::Multiplayer;
    let is_mp_host = is_mp && runner.input.local_player == rw_types::PlayerId(0);
    let btn_count = if is_mp { 5.0 } else { 4.0 };
    let btn_w = ((card_w - 30.0) / btn_count).floor().clamp(84.0, 144.0);
    let footer_rows = if (btn_w + 5.0) * btn_count > card_w - 10.0 {
        2.0
    } else {
        1.0
    };
    let reserved_footer_h = footer_rows * 32.0 + 12.0;

    let area_resp = egui::Area::new(egui::Id::unique("rw_match_outcome_overlay"))
        .order(Order::Foreground)
        .default_size(Vec2::new(card_w + 22.0, inner_max_h + 22.0))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .show(ctx, |ui| {
            let card = rw_menu_panel_frame(frame_accent).show(ui, |ui| {
                ui.set_width(card_w);
                ui.set_max_width(card_w);
                ui.set_max_height(inner_max_h);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new(banner_title)
                            .strong()
                            .size(20.0)
                            .color(frame_accent),
                    );
                    ui.label(RichText::new(banner_sub).size(11.5).color(text_primary));
                });
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    neon_badge(ui, &format!("Map: {}", runner.map_name), accent_cyan);
                    neon_badge(
                        ui,
                        &format!("Game Time: {result_time}"),
                        accent_amber,
                    );
                    neon_badge(
                        ui,
                        &format!("Ticks: {}", result_tick.0),
                        accent_emerald,
                    );
                    if runner.should_redact_outcome_enemies() {
                        neon_badge(ui, "Fog Active — Enemy Metrics Redacted", accent_amber);
                    }
                });
                ui.add_space(4.0);

                // View tabs: `Summary | Income | Army Value | Building Value | Total Value`
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                    for tab in OutcomeViewTab::ALL {
                        let active = runner.input.outcome_tab == tab;
                        if rw_tab_button(ui, tab.label(), active, accent_cyan, Vec2::new(0.0, 22.0))
                            .clicked()
                        {
                            runner.input.outcome_tab = tab;
                            audio.trigger(SfxCue::UiClick);
                        }
                    }
                });
                ui.separator();

                let body_max_h = (ui.available_height() - reserved_footer_h).clamp(72.0, 290.0);
                if runner.input.outcome_tab == OutcomeViewTab::Summary {
                    egui::ScrollArea::both()
                        .id_salt("rw_outcome_stats_scroll")
                        .max_height(body_max_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            egui::Grid::new("rw_outcome_stats_grid")
                                .striped(true)
                                .min_col_width(54.0)
                                .spacing(Vec2::new(8.0, 4.0))
                                .show(ui, |ui| {
                                    for hdr in [
                                        "Team",
                                        "Player",
                                        "Units K/L",
                                        "Bldgs K/L",
                                        "Exp K/L",
                                        "Built",
                                        "Credits Earned",
                                    ] {
                                        ui.label(
                                            RichText::new(hdr)
                                                .strong()
                                                .size(10.5)
                                                .color(text_muted),
                                        );
                                    }
                                    ui.end_row();

                                    // UI-001 & UI-002: Viewer-filtered rows excluding neutral (`255`)
                                    // and redacting enemy stats while live fogged play continues!
                                    // P4CU-005: Key player badge color by authoritative `PlayerId`
                                    // rather than `(team, name)` so shared callsigns never collide.
                                    let rows = runner.visible_outcome_rows_with_players();
                                    for (pid, st) in rows {
                                        let slot_color = outcome_row_color32(
                                            runner.world.config(),
                                            pid,
                                            st.team,
                                        );
                                        neon_badge(
                                            ui,
                                            &format!(
                                                "{} {}",
                                                crate::theme::team_shape_glyph(st.team),
                                                crate::theme::team_short_label(st.team)
                                            ),
                                            slot_color,
                                        );
                                        let disp = truncate_display_name(&st.name, 14);
                                        ui.label(
                                            RichText::new(disp)
                                                .strong()
                                                .size(11.0)
                                                .color(text_primary),
                                        )
                                        .on_hover_text(&st.name);
                                        ui.label(
                                            RichText::new(format!(
                                                "{} / {}",
                                                st.units_killed, st.units_lost
                                            ))
                                            .monospace()
                                            .size(10.5)
                                            .color(accent_cyan),
                                        );
                                        ui.label(
                                            RichText::new(format!(
                                                "{} / {}",
                                                st.buildings_killed, st.buildings_lost
                                            ))
                                            .monospace()
                                            .size(10.5)
                                            .color(accent_amber),
                                        );
                                        ui.label(
                                            RichText::new(format!(
                                                "{} / {}",
                                                st.experimentals_killed, st.experimentals_lost
                                            ))
                                            .monospace()
                                            .size(10.5)
                                            .color(accent_red),
                                        );
                                        ui.label(
                                            RichText::new(format!("{}", st.units_built))
                                                .monospace()
                                                .size(10.5)
                                                .color(accent_emerald),
                                        );
                                        let earned_i32 = i32::try_from(st.total_credits_earned)
                                            .unwrap_or(i32::MAX);
                                        ui.label(
                                            RichText::new(format_credits(earned_i32))
                                                .monospace()
                                                .strong()
                                                .size(10.5)
                                                .color(accent_amber),
                                        );
                                        ui.end_row();
                                    }
                                });
                        });
                } else {
                    egui::ScrollArea::vertical()
                        .id_salt("rw_outcome_chart_body_scroll")
                        .max_height(body_max_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            // Chart controls: `Absolute` / `Relative` + `Players` / `Teams`
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                                if rw_micro_button(
                                    ui,
                                    "Absolute",
                                    accent_cyan,
                                    !runner.input.outcome_relative,
                                    Vec2::new(68.0, 20.0),
                                )
                                .clicked()
                                {
                                    runner.input.outcome_relative = false;
                                    audio.trigger(SfxCue::UiClick);
                                }
                                if rw_micro_button(
                                    ui,
                                    "Relative %",
                                    accent_amber,
                                    runner.input.outcome_relative,
                                    Vec2::new(72.0, 20.0),
                                )
                                .clicked()
                                {
                                    runner.input.outcome_relative = true;
                                    audio.trigger(SfxCue::UiClick);
                                }
                                ui.add_space(6.0);
                                if rw_micro_button(
                                    ui,
                                    "Players",
                                    accent_emerald,
                                    !runner.input.outcome_group_by_team,
                                    Vec2::new(62.0, 20.0),
                                )
                                .clicked()
                                {
                                    runner.input.outcome_group_by_team = false;
                                    audio.trigger(SfxCue::UiClick);
                                }
                                if rw_micro_button(
                                    ui,
                                    "Teams",
                                    accent_emerald,
                                    runner.input.outcome_group_by_team,
                                    Vec2::new(56.0, 20.0),
                                )
                                .clicked()
                                {
                                    runner.input.outcome_group_by_team = true;
                                    audio.trigger(SfxCue::UiClick);
                                }
                            });
                            ui.add_space(4.0);
                            draw_outcome_timeline_chart(
                                ui,
                                runner,
                                runner.input.outcome_tab,
                                runner.input.outcome_relative,
                                runner.input.outcome_group_by_team,
                                card_w - 22.0,
                                (body_max_h - 30.0).clamp(112.0, 236.0),
                            );
                        });
                }

                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(5.0, 4.0);
                    if rw_menu_button(ui, "Continue", accent_cyan, Vec2::new(btn_w, 28.0))
                        .on_hover_text("Dismiss overlay and inspect the battlefield")
                        .clicked()
                    {
                        runner.outcome_dismissed = true;
                        audio.trigger(SfxCue::UiClick);
                    }
                    if rw_menu_button(ui, "Save Replay", accent_amber, Vec2::new(btn_w, 28.0))
                        .clicked()
                    {
                        action.save_replay = true;
                        audio.trigger(SfxCue::BuildConfirm);
                    }
                    if is_mp_host {
                        // UI-004: Host reuses coordinated Battleroom return preserving map/roster/rules
                        // while clearing readiness; Leave Room is an explicit separate discovery path!
                        if rw_menu_button(
                            ui,
                            "Battleroom / Rematch",
                            accent_emerald,
                            Vec2::new(btn_w, 28.0),
                        )
                        .on_hover_text(
                            "Return all connected players to the Multiplayer Battleroom (preserves map, roster & rules, clears readiness)",
                        )
                        .clicked()
                        {
                            action.return_to_battleroom = true;
                            audio.trigger(SfxCue::BuildConfirm);
                        }
                        if rw_menu_button(ui, "Leave Room", accent_amber, Vec2::new(btn_w, 28.0))
                            .on_hover_text("Close this room and return to Multiplayer Discovery")
                            .clicked()
                        {
                            action.leave_mp_room = true;
                            audio.trigger(SfxCue::UiClick);
                        }
                    } else if is_mp {
                        if rw_menu_button(
                            ui,
                            "Request Rematch",
                            accent_emerald,
                            Vec2::new(btn_w, 28.0),
                        )
                        .on_hover_text(
                            "Ask the Host to return the room to Battleroom for a rematch (stays connected)",
                        )
                        .clicked()
                        {
                            action.request_guest_rematch = true;
                            audio.trigger(SfxCue::UiClick);
                        }
                        if rw_menu_button(ui, "Leave Room", accent_amber, Vec2::new(btn_w, 28.0))
                            .on_hover_text("Disconnect from this room and return to Discovery")
                            .clicked()
                        {
                            action.leave_mp_room = true;
                            audio.trigger(SfxCue::UiClick);
                        }
                    } else if rw_menu_button(ui, "Rematch", accent_emerald, Vec2::new(btn_w, 28.0))
                        .clicked()
                    {
                        action.rematch = true;
                        audio.trigger(SfxCue::BuildConfirm);
                    }
                    if rw_menu_button(ui, "Main Menu", accent_red, Vec2::new(btn_w, 28.0)).clicked()
                    {
                        action.return_to_menu = true;
                        audio.trigger(SfxCue::UiClick);
                    }
                });
            });
            let r = card.response.rect;
            ui.painter().line_segment(
                [
                    Pos2::new(r.left() + 1.0, r.top() + 1.0),
                    Pos2::new(r.right() - 1.0, r.top() + 1.0),
                ],
                Stroke::new(2.0, frame_accent),
            );
        });
    ctx.move_to_top(area_resp.response.layer_id);
}

#[derive(Clone)]
struct OutcomeChartSeries {
    label: String,
    color: Color32,
    values: Vec<f32>,
}

/// Renders one of the 4 post-game interactive multi-team / per-player time-series charts using `egui::Painter`.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn draw_outcome_timeline_chart(
    ui: &mut Ui,
    runner: &MatchRunner,
    tab: OutcomeViewTab,
    relative: bool,
    group_by_team: bool,
    width: f32,
    height: f32,
) {
    let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);
    let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
    let use_player_series = !group_by_team && !runner.player_timeline_samples().is_empty();
    let sample_count = if use_player_series {
        runner.player_timeline_samples().len()
    } else {
        runner.timeline_samples.len()
    };
    if sample_count == 0 {
        ui.label(
            RichText::new("No telemetry samples recorded for this match yet.")
                .size(11.5)
                .color(text_muted),
        );
        return;
    }

    let extract_val = |m: crate::match_runner::TeamTimelineMetrics| -> f32 {
        #[allow(clippy::cast_precision_loss)]
        let raw = match tab {
            OutcomeViewTab::Income => m.income_per_sec,
            OutcomeViewTab::ArmyValue => m.army_value as f32,
            OutcomeViewTab::BuildingValue => m.building_value as f32,
            OutcomeViewTab::TotalValue | OutcomeViewTab::Summary => m.total_value as f32,
        };
        if raw.is_finite() { raw.max(0.0) } else { 0.0 }
    };

    let cfg = runner.world.config();
    let elapsed_times: Vec<f32> = if use_player_series {
        runner
            .player_timeline_samples()
            .iter()
            .map(|s| {
                if s.elapsed_secs.is_finite() {
                    s.elapsed_secs.max(0.0)
                } else {
                    0.0
                }
            })
            .collect()
    } else {
        runner
            .timeline_samples
            .iter()
            .map(|s| {
                if s.elapsed_secs.is_finite() {
                    s.elapsed_secs.max(0.0)
                } else {
                    0.0
                }
            })
            .collect()
    };

    let redact_enemies = runner.should_redact_outcome_enemies();
    let viewer_team = runner.active_viewer_team();
    let series_list: Vec<OutcomeChartSeries> = if use_player_series {
        let player_ids = runner.timeline_player_ids();
        player_ids
            .into_iter()
            .filter(|&pid| {
                if crate::theme::is_neutral_player(pid) {
                    return false;
                }
                if redact_enemies {
                    cfg.players
                        .iter()
                        .find(|p| p.id == pid)
                        .is_some_and(|p| p.team == viewer_team)
                } else {
                    true
                }
            })
            .map(|pid| {
                let slot = cfg.players.iter().find(|p| p.id == pid);
                let label = slot.map_or_else(
                    || format!("Player {}", u16::from(pid.0) + 1),
                    |p| truncate_display_name(&p.name, 14),
                );
                let color = slot.map_or_else(
                    || team_color32(usize::from(pid.0)),
                    |p| team_color32(usize::from(p.color_index)),
                );
                let values = (0..sample_count)
                    .map(|idx| {
                        runner
                            .timeline_player_metrics_at(idx)
                            .and_then(|m| m.get(&pid))
                            .copied()
                            .map_or(0.0, extract_val)
                    })
                    .collect();
                OutcomeChartSeries {
                    label,
                    color,
                    values,
                }
            })
            .collect()
    } else {
        let samples = &runner.timeline_samples;
        let mut team_ids: Vec<TeamId> = samples
            .iter()
            .flat_map(|s| s.teams.keys().copied())
            .filter(|&tid| {
                !crate::theme::is_neutral_team(tid) && (!redact_enemies || tid == viewer_team)
            })
            .collect();
        team_ids.sort_unstable();
        team_ids.dedup();
        team_ids
            .into_iter()
            .map(|tid| {
                let names: Vec<&str> = cfg
                    .players
                    .iter()
                    .filter(|p| p.team == tid && p.control != PlayerControl::Observer)
                    .map(|p| p.name.as_str())
                    .collect();
                let label = if group_by_team {
                    crate::theme::team_full_label(tid)
                } else if names.is_empty() {
                    crate::theme::team_short_label(tid)
                } else {
                    truncate_display_name(&names.join("+"), 14)
                };
                let color = team_color32_for_config(cfg, tid);
                let values = samples
                    .iter()
                    .map(|s| s.teams.get(&tid).copied().map_or(0.0, extract_val))
                    .collect();
                OutcomeChartSeries {
                    label,
                    color,
                    values,
                }
            })
            .collect()
    };

    if series_list.is_empty() {
        ui.label(
            RichText::new("No player or team telemetry series available for this match.")
                .size(11.5)
                .color(text_muted),
        );
        return;
    }

    let plot_h = (height - 46.0).clamp(76.0, 196.0);
    let (outer_rect, plot_resp) =
        ui.allocate_exact_size(Vec2::new(width.max(220.0), plot_h), Sense::hover());
    let p = ui.painter().with_clip_rect(outer_rect);
    p.rect_filled(
        outer_rect,
        CornerRadius::same(2),
        Color32::from_rgb(0x09, 0x0E, 0x16),
    );
    p.rect_stroke(
        outer_rect,
        CornerRadius::same(2),
        Stroke::new(1.0, RW_BORDER_SLATE),
        StrokeKind::Inside,
    );

    let pad_l = 48.0;
    let pad_r = 10.0;
    let pad_t = 8.0;
    let pad_b = 18.0;
    let plot = Rect::from_min_max(
        Pos2::new(outer_rect.min.x + pad_l, outer_rect.min.y + pad_t),
        Pos2::new(outer_rect.max.x - pad_r, outer_rect.max.y - pad_b),
    );
    if !plot.is_positive() {
        return;
    }

    let raw_max_val = if relative {
        100.0_f32
    } else {
        series_list
            .iter()
            .flat_map(|s| s.values.iter().copied())
            .filter(|v| v.is_finite())
            .fold(1.0_f32, f32::max)
    };
    let max_val = if raw_max_val.is_finite() && raw_max_val > 0.0 {
        raw_max_val
    } else {
        1.0
    };
    let raw_max_t = elapsed_times.last().copied().unwrap_or(1.0);
    let max_t = if raw_max_t.is_finite() && raw_max_t > 1.0 {
        raw_max_t
    } else {
        1.0
    };

    // Gridlines + Y-axis labels
    let grid_col = Color32::from_rgba_unmultiplied(62, 82, 108, 90);
    for step in 0..=4 {
        #[allow(clippy::cast_precision_loss)]
        let frac = step as f32 / 4.0;
        let y = plot.max.y - frac * plot.height();
        p.line_segment(
            [Pos2::new(plot.min.x, y), Pos2::new(plot.max.x, y)],
            Stroke::new(1.0, grid_col),
        );
        let y_val = max_val * frac;
        let lbl = if relative {
            format!("{y_val:.0}%")
        } else if y_val >= 10_000.0 {
            format!("{:.0}k", y_val / 1_000.0)
        } else {
            format!("{y_val:.0}")
        };
        p.text(
            Pos2::new(plot.min.x - 4.0, y),
            Align2::RIGHT_CENTER,
            lbl,
            FontId::monospace(9.0),
            text_muted,
        );
    }

    // X-axis time ticks (`00:00`, midpoint, end)
    for (frac, secs) in [(0.0_f32, 0.0_f32), (0.5, max_t * 0.5), (1.0, max_t)] {
        let x = plot.min.x + frac * plot.width();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let s_u64 = secs.max(0.0) as u64;
        let mins = s_u64 / 60;
        let rem = s_u64 % 60;
        let align = if frac <= 0.01 {
            Align2::LEFT_TOP
        } else if frac >= 0.99 {
            Align2::RIGHT_TOP
        } else {
            Align2::CENTER_TOP
        };
        p.text(
            Pos2::new(x, plot.max.y + 3.0),
            align,
            format!("{mins:02}:{rem:02}"),
            FontId::monospace(9.0),
            text_muted,
        );
    }

    let totals_per_sample: Vec<f32> = (0..sample_count)
        .map(|idx| {
            series_list
                .iter()
                .map(|s| s.values.get(idx).copied().unwrap_or(0.0))
                .filter(|v| v.is_finite())
                .sum()
        })
        .collect();

    // Plot each player or team polyline
    let mut series_points: Vec<Vec<Pos2>> = Vec::with_capacity(series_list.len());
    for series in &series_list {
        let mut pts = Vec::with_capacity(sample_count);
        for (idx, &t_secs) in elapsed_times.iter().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let x_frac = if sample_count <= 1 {
                0.5
            } else if max_t > 1.0 {
                (t_secs / max_t).clamp(0.0, 1.0)
            } else {
                idx as f32 / (sample_count - 1) as f32
            };
            let raw = series.values.get(idx).copied().unwrap_or(0.0);
            let raw_clean = if raw.is_finite() { raw.max(0.0) } else { 0.0 };
            let y_val = if relative {
                let total = totals_per_sample.get(idx).copied().unwrap_or(0.0);
                if total.is_finite() && total > 0.001 {
                    (raw_clean / total) * 100.0
                } else {
                    0.0
                }
            } else {
                raw_clean
            };
            let ratio = y_val / max_val;
            let y_frac = if ratio.is_finite() {
                ratio.clamp(0.0, 1.0)
            } else {
                0.0
            };
            pts.push(Pos2::new(
                plot.min.x + x_frac * plot.width(),
                plot.max.y - y_frac * plot.height(),
            ));
        }
        if pts.len() >= 2 {
            p.add(egui::Shape::line(
                pts.clone(),
                Stroke::new(2.0, series.color),
            ));
        }
        if let Some(&last_pt) = pts.last() {
            p.circle_filled(last_pt, 3.0, series.color);
        }
        series_points.push(pts);
    }

    // Interactive hover crosshair + timestamp/series readout tooltip
    if let Some(hpos) = plot_resp.hover_pos()
        && plot.contains(hpos)
        && sample_count > 0
    {
        let x_frac = ((hpos.x - plot.min.x) / plot.width()).clamp(0.0, 1.0);
        let hover_idx = if sample_count <= 1 {
            0
        } else if max_t > 1.0 {
            let target_t = x_frac * max_t;
            elapsed_times
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (*a - target_t).abs().total_cmp(&(*b - target_t).abs()))
                .map_or(0, |(idx, _)| idx)
        } else {
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss
            )]
            {
                ((x_frac * (sample_count - 1) as f32).round() as usize).min(sample_count - 1)
            }
        };
        let cross_x = series_points
            .first()
            .and_then(|pts| pts.get(hover_idx))
            .map_or(hpos.x, |pt| pt.x);
        p.line_segment(
            [
                Pos2::new(cross_x, plot.min.y),
                Pos2::new(cross_x, plot.max.y),
            ],
            Stroke::new(1.0, RW_ACCENT_CYAN.gamma_multiply(0.75)),
        );
        for (series, pts) in series_list.iter().zip(&series_points) {
            if let Some(&pt) = pts.get(hover_idx) {
                p.circle_filled(pt, 3.5, series.color);
                p.circle_stroke(pt, 5.0, Stroke::new(1.1, Color32::WHITE));
            }
        }
        let hover_secs = elapsed_times.get(hover_idx).copied().unwrap_or(0.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let s_u64 = hover_secs.max(0.0) as u64;
        let mins = s_u64 / 60;
        let rem = s_u64 % 60;
        let total_at_idx = totals_per_sample.get(hover_idx).copied().unwrap_or(0.0);
        let mut tip_lines = vec![format!("Time {mins:02}:{rem:02}")];
        for series in &series_list {
            let raw = series.values.get(hover_idx).copied().unwrap_or(0.0);
            let raw_clean = if raw.is_finite() { raw.max(0.0) } else { 0.0 };
            let formatted = format_outcome_chart_value(tab, relative, raw_clean, total_at_idx);
            tip_lines.push(format!("{}: {formatted}", series.label));
        }
        plot_resp.on_hover_text(tip_lines.join("\n"));
    }

    // Bounded scrollable legend below chart (supports up to 10 players/teams without vertical overflow)
    ui.add_space(4.0);
    let final_total = totals_per_sample.last().copied().unwrap_or(0.0);
    egui::ScrollArea::vertical()
        .id_salt("rw_outcome_chart_legend")
        .max_height(42.0)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 2.0);
                for series in &series_list {
                    let final_v = series.values.last().copied().unwrap_or(0.0);
                    let final_clean = if final_v.is_finite() {
                        final_v.max(0.0)
                    } else {
                        0.0
                    };
                    let val_str =
                        format_outcome_chart_value(tab, relative, final_clean, final_total);
                    let (sw, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                    ui.painter()
                        .rect_filled(sw, CornerRadius::same(1), series.color);
                    ui.label(
                        RichText::new(format!("{}: {val_str}", series.label))
                            .monospace()
                            .size(10.0)
                            .color(text_primary),
                    );
                }
            });
        });
}

/// Formats a single outcome chart legend or hover tooltip value honoring `Relative %` vs `Absolute`.
#[must_use]
pub fn format_outcome_chart_value(
    tab: OutcomeViewTab,
    relative: bool,
    raw_value: f32,
    sample_total: f32,
) -> String {
    let clean = if raw_value.is_finite() {
        raw_value.max(0.0)
    } else {
        0.0
    };
    if relative {
        let pct = if sample_total.is_finite() && sample_total > 0.001 {
            (clean / sample_total) * 100.0
        } else {
            0.0
        };
        format!("{pct:.1}%")
    } else {
        match tab {
            OutcomeViewTab::Income => format!("+${clean:.0}/s"),
            _ => format!("${clean:.0}"),
        }
    }
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn draw_chat_overlay(
    ctx: &Context,
    runner: &mut MatchRunner,
    audio: &mut SynthAudioEngine,
    bottom_offset_y: f32,
    max_width: f32,
    max_height: f32,
    chat_opened_this_frame: bool,
    modal_blocking: bool,
) -> Option<Rect> {
    let show_input = runner.input.chat_open && !modal_blocking;
    // P2CU-043 (`UI-031`): Honor `show_replay_chat` in Replay mode!
    let show_messages = runner.input.show_player_chat
        && (runner.mode != GameModeKind::Replay || runner.input.show_replay_chat);
    let visible_rich: Vec<_> = if show_messages {
        let mut recent: Vec<_> = runner
            .chat_messages
            .iter()
            .filter(|m| m.ttl_secs > 0.0 || show_input)
            .rev()
            .take(6)
            .cloned()
            .collect();
        recent.reverse();
        recent
    } else {
        Vec::new()
    };
    if visible_rich.is_empty() && !show_input {
        return None;
    }
    let accent_cyan = RW_ACCENT_CYAN;
    let accent_emerald = RW_ACCENT_EMERALD;
    let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);
    let clamped_max_w = max_width.clamp(160.0, 420.0);
    let inner_max_w = (clamped_max_w - 14.0).max(146.0);
    let inner_min_w = inner_max_w.min(296.0);
    let input_reserved_h = if show_input { 30.0 } else { 0.0 };
    let msg_budget_h = (max_height - input_reserved_h - 18.0).max(0.0);
    if !show_input && msg_budget_h < 18.0 {
        return None;
    }

    // UI-021: Render measured multiline/Unicode chat feed inside a bounded `ScrollArea`
    // (stick_to_bottom when open, full scrollback history when input is open) so a single long
    // multiline or CJK/accented message NEVER blanks older messages!
    let all_rich: Vec<_> = if show_messages {
        runner
            .chat_messages
            .iter()
            .filter(|m| m.ttl_secs > 0.0 || show_input)
            .cloned()
            .collect()
    } else {
        Vec::new()
    };
    if all_rich.is_empty() && !show_input {
        return None;
    }
    let chat_input_id = egui::Id::unique("rw_tactical_chat_input");
    let kb_all_chat = runner
        .input
        .keybinds
        .active_hint_label(KeyAction::ToggleChat);
    let kb_team_chat = runner
        .input
        .keybinds
        .active_hint_label(KeyAction::ToggleTeamChat);

    let area_resp = egui::Area::new(egui::Id::unique("rw_tactical_chat"))
        .order(Order::Middle)
        .default_size(Vec2::new(clamped_max_w, max_height.clamp(32.0, 180.0)))
        .anchor(Align2::LEFT_BOTTOM, Vec2::new(HUD_MARGIN, bottom_offset_y))
        .show(ctx, |ui| {
            ui.add_enabled_ui(!modal_blocking, |ui| {
                rw_hud_frame(accent_cyan.gamma_multiply(0.8), 6).show(ui, |ui| {
                    ui.set_min_width(inner_min_w);
                    ui.set_max_width(inner_max_w);
                    if !all_rich.is_empty() && msg_budget_h >= 18.0 {
                        egui::ScrollArea::vertical()
                            .id_salt("rw_tactical_chat_history_scroll")
                            .max_height(msg_budget_h.clamp(22.0, 160.0))
                            .auto_shrink([false, true])
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                ui.set_max_width(inner_max_w - 8.0);
                                for msg in &all_rich {
                                    let is_spec_chat = msg.team == crate::SPECTATOR_CHAT_TEAM;
                                    let chan_tag = if is_spec_chat {
                                        "[SPEC]"
                                    } else if msg.team_only {
                                        "[TEAM]"
                                    } else {
                                        "[ALL]"
                                    };
                                    let col = if is_spec_chat {
                                        RW_ACCENT_AMBER
                                    } else if msg.team_only {
                                        accent_emerald
                                    } else {
                                        accent_cyan
                                    };
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(format!(
                                                "[{}] {chan_tag} [{}] {}",
                                                msg.formatted_timestamp(),
                                                msg.sender,
                                                msg.text
                                            ))
                                            .monospace()
                                            .size(11.0)
                                            .color(col),
                                        )
                                        .wrap(),
                                    );
                                }
                            });
                    } else if show_input && !show_messages && msg_budget_h >= 18.0 {
                        ui.add(
                            egui::Label::new(
                                RichText::new("Incoming player chat is muted in Settings.")
                                    .size(10.0)
                                    .color(text_muted),
                            )
                            .wrap(),
                        );
                    }
                    if show_input {
                        let mut refocus_input = chat_opened_this_frame;
                        ui.horizontal(|ui| {
                            let mode_lbl = if runner.input.chat_team_only {
                                "[TEAM]"
                            } else {
                                "[ALL]"
                            };
                            let mode_col = if runner.input.chat_team_only {
                                accent_emerald
                            } else {
                                accent_cyan
                            };
                            if rw_micro_button(
                                ui,
                                mode_lbl,
                                mode_col,
                                runner.input.chat_team_only,
                                Vec2::new(48.0, 20.0),
                            )
                            .on_hover_text(format!(
                                "Click to toggle All Chat [{kb_all_chat}] vs Team Chat [{kb_team_chat}]"
                            ))
                            .clicked()
                            {
                                runner.input.chat_team_only = !runner.input.chat_team_only;
                                refocus_input = true;
                                audio.trigger(SfxCue::UiClick);
                            }
                            let input_w = (inner_max_w - 58.0).clamp(86.0, 320.0);
                            let resp = ui.add(
                                egui::TextEdit::singleline(&mut runner.input.chat_draft)
                                    .id(chat_input_id)
                                    .hint_text(if runner.input.chat_team_only {
                                        "Team message..."
                                    } else {
                                        "All chat message..."
                                    })
                                    .desired_width(input_w),
                            );
                            if refocus_input {
                                resp.request_focus();
                            }
                            if !chat_opened_this_frame {
                                let (enter_pressed, shift_held, esc_pressed) = ui.input(|i| {
                                    (
                                        i.key_pressed(Key::Enter),
                                        i.modifiers.shift,
                                        i.key_pressed(Key::Escape),
                                    )
                                });
                                if enter_pressed && shift_held {
                                    // P2CU-100: `Shift+Enter` toggles All/Team channel without sending!
                                    runner.input.chat_team_only = !runner.input.chat_team_only;
                                    resp.request_focus();
                                    audio.trigger(SfxCue::UiClick);
                                } else if enter_pressed {
                                    let text = runner.input.chat_draft.trim().to_owned();
                                    runner.input.chat_draft.clear();
                                    runner.input.chat_open = false;
                                    if !text.is_empty() {
                                        runner
                                            .queue_outgoing_chat(runner.input.chat_team_only, text);
                                        audio.trigger(SfxCue::UiClick);
                                    }
                                } else if esc_pressed {
                                    runner.input.chat_open = false;
                                    runner.input.chat_draft.clear();
                                } else if resp.lost_focus() && !refocus_input {
                                    // P2CU-100: Clicking outside the chat input closes chat instead
                                    // of soft-locking RTS keyboard shortcuts!
                                    runner.input.chat_open = false;
                                }
                            }
                        });
                    }
                });
            });
        });
    Some(area_resp.response.rect)
}

fn is_pointer_over_active_ui(
    ctx: &Context,
    hover_pos: Option<Pos2>,
    pointer_over_hud_panel: bool,
    modal_open_this_frame: bool,
    ping_palette_open: bool,
) -> bool {
    if modal_open_this_frame || pointer_over_hud_panel {
        return true;
    }
    if !(ctx.egui_wants_pointer_input() || ctx.is_pointer_over_egui()) {
        return false;
    }
    // When NO modal is open on this frame, ignore 1-frame-stale closed `Order::Foreground`
    // modal/scrim hit-test layers left over from the previous frame (while still honoring
    // active `Order::Middle` panels, `rw_hud_ping_palette`, or `Order::Tooltip`/popups).
    if let Some(pos) = hover_pos
        && let Some(layer) = ctx.layer_id_at(pos)
        && layer.order == Order::Foreground
    {
        let ping_id = egui::Id::unique("rw_hud_ping_palette");
        return ping_palette_open && layer.id == ping_id;
    }
    true
}

/// Returns the true world-space effect radius in tiles for a Sandbox cursor tool, matching
/// `SimWorld::apply_sandbox_brush` (`2.5` tiles for all four brush variants) (`P2CU-039`, `UI-033`).
#[must_use]
pub const fn sandbox_tool_effect_radius_tiles(tool: SandboxCursorTool) -> Option<f32> {
    match tool {
        SandboxCursorTool::Clone50
        | SandboxCursorTool::Delete
        | SandboxCursorTool::Kill
        | SandboxCursorTool::FinishQueue => Some(2.5),
        SandboxCursorTool::ChangeTeam => Some(3.0),
        SandboxCursorTool::DropNuke => Some(NUKE_RETICLE_OUTER_RADIUS_TILES),
    }
}

#[allow(clippy::too_many_lines)]
fn paint_world_overlays(
    ctx: &Context,
    runner: &MatchRunner,
    bf_viewport: [f32; 2],
    ui_scale: f32,
    modal_blocking: bool,
    pointer_over_ui: bool,
    right_sidebar_rect: Option<Rect>,
) {
    let painter = ctx.layer_painter(egui::LayerId::new(
        Order::Background,
        egui::Id::unique("rw_world_hud_overlays"),
    ));
    let hover_pos = ctx.input(|i| i.pointer.hover_pos());
    let screen_rect = ctx.content_rect();
    let screen_top_y = screen_rect.min.y;
    let safe_world_rect = Rect::from_min_max(
        Pos2::new(screen_rect.min.x + 8.0, screen_rect.min.y + 8.0),
        Pos2::new(
            right_sidebar_rect
                .map_or(screen_rect.max.x - 8.0, |r| r.min.x - 8.0)
                .max(screen_rect.min.x + 120.0),
            screen_rect.max.y - 8.0,
        ),
    );
    let zoom_egui = runner.input.camera.safe_zoom() / ui_scale.max(0.75);
    let world_to_egui = |world_pos: [f32; 2]| -> Pos2 {
        let bf = runner.input.camera.world_to_screen(world_pos, bf_viewport);
        let eg = battlefield_logical_to_egui(bf, ui_scale);
        Pos2::new(eg[0], eg[1])
    };

    // Modal order cursor icons (when pointer is over the open battlefield)
    if !modal_blocking && !pointer_over_ui {
        match runner.input.mode {
            CommandMode::Normal => {}
            CommandMode::AttackMove
            | CommandMode::Patrol
            | CommandMode::NukeTarget
            | CommandMode::AbilityTarget(_)
            | CommandMode::BuildPlacement(_)
            | CommandMode::SandboxPlaceUnit(_)
            | CommandMode::SandboxTool(_) => {
                ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
            }
            CommandMode::Reclaim => {
                ctx.set_cursor_icon(egui::CursorIcon::Copy);
            }
            CommandMode::Guard
            | CommandMode::Repair
            | CommandMode::LoadTransport
            | CommandMode::UnloadTransport
            | CommandMode::SetRally
            | CommandMode::TeamPing => {
                ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
            }
        }
    }

    // Queued friendly `UnitOrder::BuildBlueprint` ghost previews (strictly viewer-team only,
    // zero enemy FoW leakage!) so Shift-queued and drag-line blueprints remain visible until
    // builders arrive to instantiate the live construction site.
    let viewer_team = runner.active_viewer_team();
    let reveal_all_viewer = runner.is_observer_reveal_all();
    let friendly_blueprints = collect_friendly_queued_blueprints(&runner.world, viewer_team, None);
    if !friendly_blueprints.is_empty() {
        let map = runner.world.map();
        let tile_px = map.tile_size.to_f32() * zoom_egui;
        let viewer_col_idx = team_color_index_in_config(runner.world.config(), viewer_team);
        let bp_col = rgba8_to_color32(CYBERPUNK_HUD.accent_cyan);
        for &(bp_ty, bp_tile) in &friendly_blueprints {
            let footprint = runner.world.structure_footprint(bp_ty, bp_tile);
            let center_fx = footprint.center(map.tile_size);
            let center_pos = world_to_egui([center_fx.x.to_f32(), center_fx.y.to_f32()]);
            let [width, height] = footprint
                .size()
                .map(|n| Fixed::from_i32_saturating(n).to_f32());
            let rect = Rect::from_center_size(center_pos, Vec2::new(width, height) * tile_px);
            let reserved = runner.world.construction_footprint(bp_ty, bp_tile);
            if reserved != footprint {
                let c = reserved.center(map.tile_size);
                let [w, h] = reserved
                    .size()
                    .map(|n| Fixed::from_i32_saturating(n).to_f32());
                let outer = Rect::from_center_size(
                    world_to_egui([c.x.to_f32(), c.y.to_f32()]),
                    Vec2::new(w, h) * tile_px,
                );
                painter.rect_stroke(
                    outer,
                    CornerRadius::ZERO,
                    Stroke::new(1.0, bp_col.gamma_multiply(0.45)),
                    StrokeKind::Inside,
                );
            }
            painter.rect_filled(rect, CornerRadius::same(2), bp_col.gamma_multiply(0.14));
            if let Some(p) = runner.world.registry().unit(bp_ty) {
                paint_unit_thumbnail(
                    ctx,
                    &painter,
                    rect.shrink(2.0_f32.min(rect.width().min(rect.height()) * 0.15)),
                    &p.code_name,
                    viewer_col_idx,
                    Color32::from_rgba_unmultiplied(140, 235, 255, 135),
                );
            }
            painter.rect_stroke(
                rect,
                CornerRadius::same(2),
                Stroke::new(1.4, bp_col.gamma_multiply(0.85)),
                StrokeKind::Inside,
            );
            draw_corner_brackets(
                &painter,
                rect.expand(2.0),
                bp_col.gamma_multiply(0.75),
                5.0,
                1.4,
            );
        }
    }

    // Build preview covers the exact per-tile occupied & construction-clearance cells reserved
    // by the simulation (for both single-click and RW drag-line placement), with translucent
    // unit sprite previews, builder-range tether, & invalid_reason badge under the cursor!
    let active_drag_ghosts = !runner.input.build_drag_ghosts.is_empty();
    let preview_ghosts: Vec<crate::input::BuildGhostPreview> = if active_drag_ghosts {
        runner.input.build_drag_ghosts.clone()
    } else if let Some(g) = runner.input.build_ghost {
        vec![g]
    } else {
        Vec::new()
    };
    if !modal_blocking
        && (!pointer_over_ui || active_drag_ghosts)
        && (hover_pos.is_some() || active_drag_ghosts)
        && !preview_ghosts.is_empty()
    {
        let map = runner.world.map();
        let tile_px = map.tile_size.to_f32() * zoom_egui;
        let ok_col = rgba8_to_color32(CYBERPUNK_HUD.accent_acid);
        let bad_col = rgba8_to_color32(CYBERPUNK_HUD.accent_magenta);
        let viewer_col_idx = team_color_index_in_config(runner.world.config(), viewer_team);
        let shift_down = ctx.input(|i| i.modifiers.shift);
        let first_ty = preview_ghosts[0].structure_type;
        let capable_builders = runner
            .input
            .selected_capable_builders(&runner.world, first_ty);
        let ignore_builders = (!shift_down).then_some(capable_builders.as_slice());
        let mut rolling_blueprints =
            collect_friendly_queued_blueprints(&runner.world, viewer_team, ignore_builders);

        let mut primary_rect = None;
        for (idx, &ghost) in preview_ghosts.iter().enumerate() {
            let footprint = runner
                .world
                .structure_footprint(ghost.structure_type, ghost.tile);
            let reserved = runner
                .world
                .construction_footprint(ghost.structure_type, ghost.tile);
            let center_fx = footprint.center(map.tile_size);
            let center_pos = world_to_egui([center_fx.x.to_f32(), center_fx.y.to_f32()]);
            let proto = runner.world.registry().unit(ghost.structure_type);
            let [width, height] = footprint
                .size()
                .map(|n| Fixed::from_i32_saturating(n).to_f32());
            let rect = Rect::from_center_size(center_pos, Vec2::new(width, height) * tile_px);
            let col = if ghost.valid { ok_col } else { bad_col };

            // Exact per-cell green/red/unexplored footprint & construction clearance overlay!
            // P2CU-099 / P3CU-002: Honor paused Sandbox `suppress_sim_reveal_all` AND isolated
            // per-player Fog of War (`!world.shares_fog_with_allies()`).
            let cells = crate::input::evaluate_build_ghost_cells_for_viewer(
                &runner.world,
                viewer_team,
                runner.active_viewer_player(),
                reveal_all_viewer,
                runner.suppress_sim_reveal_all(),
                ghost.structure_type,
                ghost.tile,
                &rolling_blueprints,
            );
            for cell in cells {
                let c_world = map.tile_to_world_center(cell.tile);
                let c_pos = world_to_egui([c_world.x.to_f32(), c_world.y.to_f32()]);
                let cell_rect = Rect::from_center_size(c_pos, Vec2::splat(tile_px));
                let cell_col = match cell.state {
                    BuildCellState::Valid => {
                        if ghost.valid {
                            ok_col
                        } else {
                            // Whole site rejected for global rule (e.g. credits / nukes / CC)
                            // while this individual tile is open: tint subdued green vs red.
                            ok_col.gamma_multiply(0.55)
                        }
                    }
                    BuildCellState::Blocked | BuildCellState::Unexplored => bad_col,
                };
                let fill_alpha = if cell.is_occupied { 0.24 } else { 0.11 };
                painter.rect_filled(
                    cell_rect,
                    CornerRadius::ZERO,
                    cell_col.gamma_multiply(fill_alpha),
                );
                if tile_px >= 6.0 {
                    painter.rect_stroke(
                        cell_rect,
                        CornerRadius::ZERO,
                        Stroke::new(
                            if cell.is_occupied { 1.0 } else { 0.75 },
                            cell_col.gamma_multiply(if cell.is_occupied { 0.65 } else { 0.50 }),
                        ),
                        StrokeKind::Inside,
                    );
                }
            }

            if reserved != footprint {
                let c = reserved.center(map.tile_size);
                let [w, h] = reserved
                    .size()
                    .map(|n| Fixed::from_i32_saturating(n).to_f32());
                let outer = Rect::from_center_size(
                    world_to_egui([c.x.to_f32(), c.y.to_f32()]),
                    Vec2::new(w, h) * tile_px,
                );
                painter.rect_stroke(
                    outer,
                    CornerRadius::ZERO,
                    Stroke::new(1.2, col.gamma_multiply(0.85)),
                    StrokeKind::Inside,
                );
            }
            if let Some(p) = proto {
                let sprite_tint = if ghost.valid {
                    Color32::from_rgba_unmultiplied(180, 255, 200, 175)
                } else {
                    Color32::from_rgba_unmultiplied(255, 130, 175, 165)
                };
                paint_unit_thumbnail(
                    ctx,
                    &painter,
                    rect.shrink(2.0_f32.min(rect.width().min(rect.height()) * 0.15)),
                    &p.code_name,
                    viewer_col_idx,
                    sprite_tint,
                );
            }
            painter.rect_stroke(
                rect,
                CornerRadius::same(2),
                Stroke::new(2.0, col),
                StrokeKind::Inside,
            );
            draw_corner_brackets(&painter, rect.expand(3.0), col, 7.0, 1.8);

            if ghost.valid {
                rolling_blueprints.push((ghost.structure_type, ghost.tile));
            }
            if idx + 1 == preview_ghosts.len() {
                primary_rect = Some((ghost, rect, col));
            }
        }

        // Builder-to-site range tether from the nearest capable selected builder to the head ghost.
        if let Some((head_ghost, head_rect, head_col)) = primary_rect {
            let head_fp = runner
                .world
                .structure_footprint(head_ghost.structure_type, head_ghost.tile);
            let mut nearest_builder: Option<(Pos2, bool)> = None;
            let mut best_dist = f32::INFINITY;
            for &bid in &capable_builders {
                if let Some(b) = runner.world.unit(bid) {
                    let edge_dist = head_fp.distance_to(b.pos, map.tile_size).to_f32();
                    if edge_dist < best_dist {
                        best_dist = edge_dist;
                        let bp = runner.world.unit_profile(b.unit_type);
                        let raw_br = if b.is_deployed {
                            bp.deployed_build_range.unwrap_or(bp.build_range).to_f32()
                        } else {
                            bp.build_range.to_f32()
                        };
                        let in_range = edge_dist <= raw_br + 0.05;
                        nearest_builder = Some((
                            world_to_egui([b.pos.x.to_f32(), b.pos.y.to_f32()]),
                            in_range,
                        ));
                    }
                }
            }
            if let Some((b_pos, in_range)) = nearest_builder {
                let tether_col = if in_range {
                    ok_col.gamma_multiply(0.75)
                } else {
                    rgba8_to_color32(CYBERPUNK_HUD.accent_cyan).gamma_multiply(0.55)
                };
                painter.line_segment(
                    [b_pos, head_rect.center()],
                    Stroke::new(if in_range { 1.6 } else { 1.1 }, tether_col),
                );
            }

            let valid_count = preview_ghosts.iter().filter(|g| g.valid).count();
            if valid_count > 1 {
                if let Some(p) = runner.world.registry().unit(head_ghost.structure_type) {
                    let unit_cost = runner
                        .world
                        .unit_profile(head_ghost.structure_type)
                        .cumulative_cost;
                    let total_cost =
                        unit_cost.saturating_mul(i32::try_from(valid_count).unwrap_or(i32::MAX));
                    let caption = format!(
                        "{} ×{valid_count} ({})",
                        primary_unit_name(&p.display_name),
                        format_credits(total_cost)
                    );
                    draw_world_pill_badge(
                        &painter,
                        Pos2::new(head_rect.center().x, head_rect.min.y - 8.0),
                        Align2::CENTER_BOTTOM,
                        &caption,
                        ok_col,
                    );
                }
            } else if head_ghost.valid {
                if let Some(p) = runner.world.registry().unit(head_ghost.structure_type) {
                    let caption = format!(
                        "{} ({})",
                        primary_unit_name(&p.display_name),
                        format_credits(
                            runner
                                .world
                                .unit_profile(head_ghost.structure_type)
                                .cumulative_cost
                        )
                    );
                    draw_world_pill_badge(
                        &painter,
                        Pos2::new(head_rect.center().x, head_rect.min.y - 8.0),
                        Align2::CENTER_BOTTOM,
                        &caption,
                        head_col,
                    );
                }
            } else if let Some(display_reason) = head_ghost.display_invalid_reason() {
                let badge_pos = hover_pos.map_or_else(
                    || Pos2::new(head_rect.center().x, head_rect.max.y + 10.0),
                    |hp| Pos2::new(hp.x, hp.y + 20.0),
                );
                draw_world_pill_badge(
                    &painter,
                    badge_pos,
                    Align2::CENTER_TOP,
                    display_reason,
                    head_col,
                );
            }
        }
    }

    // Strategic Nuke targeting reticle (launch bounds rings from `nuke_launch_range_bounds_px` +
    // exact `12.5t` outer blast radius & `6.0t` inner core ring tinted invalid when out of bounds)
    if !modal_blocking && runner.input.mode == CommandMode::NukeTarget {
        let danger = rgba8_to_color32(CYBERPUNK_HUD.alert_danger);
        let invalid_col = Color32::from_rgba_unmultiplied(150, 92, 96, 220);
        let armed_silos: Vec<&UnitState> = runner
            .input
            .selected
            .iter()
            .filter_map(|&uid| runner.world.unit(uid))
            .filter(|u| {
                runner.input.can_control_unit(&runner.world, u)
                    && !u.under_construction
                    && u.stored_nukes > 0
                    && runner.world.unit_profile(u.unit_type).nuke_spec.is_some()
            })
            .collect();
        for u in &armed_silos {
            if let Some((min_px, max_px_opt)) =
                runner.world.nuke_launch_range_bounds_px(u.unit_type)
            {
                let silo_scr = world_to_egui([u.pos.x.to_f32(), u.pos.y.to_f32()]);
                if min_px > 0.0_f32 {
                    let min_r_egui = (min_px / 20.0_f32) * zoom_egui;
                    painter.circle_stroke(
                        silo_scr,
                        min_r_egui,
                        Stroke::new(1.5, danger.gamma_multiply(0.75)),
                    );
                }
                if let Some(max_px) = max_px_opt
                    && max_px > 0.0_f32
                {
                    let max_r_egui = (max_px / 20.0_f32) * zoom_egui;
                    painter.circle_stroke(
                        silo_scr,
                        max_r_egui,
                        Stroke::new(1.5, RW_ACCENT_AMBER.gamma_multiply(0.75)),
                    );
                }
            }
        }
        if !pointer_over_ui && let Some(pos) = hover_pos {
            let ptr_bf = egui_point_to_battlefield_logical([pos.x, pos.y], ui_scale);
            let ptr_world = runner.input.camera.screen_to_world(ptr_bf, bf_viewport);
            let ptr_fx = vec2_from_f32(ptr_world);
            let in_range = armed_silos.is_empty()
                || armed_silos
                    .iter()
                    .any(|u| runner.world.can_launch_nuke_at(u.id, ptr_fx));
            let col = if in_range { danger } else { invalid_col };
            let blast_radius_tiles = runner
                .input
                .selected
                .iter()
                .filter_map(|&uid| runner.world.unit(uid))
                .filter_map(|u| runner.world.unit_profile(u.unit_type).nuke_spec)
                .map(|spec| spec.blast_radius.to_f32())
                .next()
                .unwrap_or(NUKE_RETICLE_OUTER_RADIUS_TILES);
            let (outer_r, inner_r) = nuke_reticle_radii_px(blast_radius_tiles, zoom_egui);
            painter.circle_filled(pos, inner_r, col.gamma_multiply(0.08));
            painter.circle_stroke(pos, outer_r, Stroke::new(2.0, col));
            painter.circle_stroke(pos, inner_r, Stroke::new(1.6, col.gamma_multiply(0.85)));
            painter.line_segment(
                [
                    Pos2::new(pos.x - outer_r - 10.0, pos.y),
                    Pos2::new(pos.x + outer_r + 10.0, pos.y),
                ],
                Stroke::new(1.2, col),
            );
            painter.line_segment(
                [
                    Pos2::new(pos.x, pos.y - outer_r - 10.0),
                    Pos2::new(pos.x, pos.y + outer_r + 10.0),
                ],
                Stroke::new(1.2, col),
            );
            let badge_y = (pos.y - outer_r - 10.0).max(screen_top_y + 24.0);
            let caption = if in_range {
                format!("Thermonuclear Impact Zone ({blast_radius_tiles:.1}t)")
            } else if let Some(u) = armed_silos.first()
                && let Some((min_px, max_px_opt)) =
                    runner.world.nuke_launch_range_bounds_px(u.unit_type)
            {
                let dx = (ptr_fx.x - u.pos.x).to_f32() * 20.0_f32;
                let dy = (ptr_fx.y - u.pos.y).to_f32() * 20.0_f32;
                if min_px > 0.0_f32 && dx * dx + dy * dy < min_px * min_px {
                    format!(
                        "Out of Range — Too Close (Min {:.0} px / {:.1}t)",
                        min_px,
                        min_px / 20.0_f32
                    )
                } else if let Some(max_px) = max_px_opt {
                    format!(
                        "Out of Range — Too Far (Max {:.0} px / {:.1}t)",
                        max_px,
                        max_px / 20.0_f32
                    )
                } else {
                    String::from("Out of Launch Range")
                }
            } else {
                String::from("Out of Launch Range")
            };
            draw_world_pill_badge(
                &painter,
                Pos2::new(pos.x, badge_y),
                Align2::CENTER_BOTTOM,
                &caption,
                col,
            );
        }
    }

    // Modal tactical order reticles & AoE / cast range rings
    if !modal_blocking
        && !pointer_over_ui
        && let Some(pos) = hover_pos
    {
        match runner.input.mode {
            CommandMode::AttackMove => {
                let col = RW_ACCENT_RED;
                draw_crosshair_reticle(&painter, pos, 11.0, col);
                draw_world_pill_badge(
                    &painter,
                    Pos2::new(pos.x, pos.y - 16.0),
                    Align2::CENTER_BOTTOM,
                    "Attack-Move",
                    col,
                );
            }
            CommandMode::Patrol => {
                let col = RW_ACCENT_CYAN;
                draw_crosshair_reticle(&painter, pos, 10.0, col);
                painter.circle_stroke(pos, 14.0, Stroke::new(1.2, RW_ACCENT_AMBER));
                draw_world_pill_badge(
                    &painter,
                    Pos2::new(pos.x, pos.y - 18.0),
                    Align2::CENTER_BOTTOM,
                    "Patrol",
                    col,
                );
            }
            CommandMode::Guard => {
                let col = RW_ACCENT_EMERALD;
                painter.circle_stroke(pos, 12.0, Stroke::new(1.6, col));
                painter.circle_stroke(pos, 6.0, Stroke::new(1.2, col.gamma_multiply(0.8)));
                draw_world_pill_badge(
                    &painter,
                    Pos2::new(pos.x, pos.y - 16.0),
                    Align2::CENTER_BOTTOM,
                    "Guard",
                    col,
                );
            }
            CommandMode::Repair => {
                let col = RW_ACCENT_EMERALD;
                let r = (AREA_ORDER_RADIUS_TILES * zoom_egui).clamp(18.0, 260.0);
                painter.circle_filled(pos, r, col.gamma_multiply(0.08));
                painter.circle_stroke(pos, r, Stroke::new(1.6, col));
                draw_crosshair_reticle(&painter, pos, 8.0, col);
                draw_world_pill_badge(
                    &painter,
                    Pos2::new(pos.x, pos.y - r.min(90.0) - 8.0),
                    Align2::CENTER_BOTTOM,
                    "Area Repair (6t)",
                    col,
                );
            }
            CommandMode::Reclaim => {
                let col = RW_ACCENT_AMBER;
                let r = (AREA_ORDER_RADIUS_TILES * zoom_egui).clamp(18.0, 260.0);
                painter.circle_filled(pos, r, col.gamma_multiply(0.08));
                painter.circle_stroke(pos, r, Stroke::new(1.6, col));
                draw_crosshair_reticle(&painter, pos, 8.0, col);
                draw_world_pill_badge(
                    &painter,
                    Pos2::new(pos.x, pos.y - r.min(90.0) - 8.0),
                    Align2::CENTER_BOTTOM,
                    "Area Reclaim (6t)",
                    col,
                );
            }
            CommandMode::LoadTransport => {
                let col = RW_ACCENT_CYAN;
                draw_crosshair_reticle(&painter, pos, 10.0, col);
                draw_world_pill_badge(
                    &painter,
                    Pos2::new(pos.x, pos.y - 16.0),
                    Align2::CENTER_BOTTOM,
                    "Load Transport",
                    col,
                );
            }
            CommandMode::UnloadTransport => {
                let col = RW_ACCENT_CYAN;
                let r = (1.8 * zoom_egui).clamp(14.0, 64.0);
                painter.circle_filled(pos, r, col.gamma_multiply(0.10));
                painter.circle_stroke(pos, r, Stroke::new(1.5, col));
                draw_world_pill_badge(
                    &painter,
                    Pos2::new(pos.x, pos.y - r - 8.0),
                    Align2::CENTER_BOTTOM,
                    "Unload Zone",
                    col,
                );
            }
            CommandMode::SetRally => {
                let col = RW_ACCENT_AMBER;
                draw_crosshair_reticle(&painter, pos, 10.0, col);
                draw_world_pill_badge(
                    &painter,
                    Pos2::new(pos.x, pos.y - 16.0),
                    Align2::CENTER_BOTTOM,
                    "Set Rally Point",
                    col,
                );
            }
            CommandMode::TeamPing => {
                let col = rgba8_to_color32(runner.selected_ping_kind.accent_color());
                let pulse = 10.0 + ((runner.time_secs * 2.8).fract() * 14.0);
                painter.circle_stroke(pos, pulse, Stroke::new(1.8, col));
                draw_world_pill_badge(
                    &painter,
                    Pos2::new(pos.x, pos.y - pulse - 6.0),
                    Align2::CENTER_BOTTOM,
                    runner.selected_ping_kind.label(),
                    col,
                );
            }
            CommandMode::AbilityTarget(aid) => {
                if let Some(ab) = runner.world.ability(aid) {
                    let params = ab.parameters();
                    let binding = runner.input.blink_binding;
                    // P2CU-098: When `blink_binding` is set, resolve the ring caster directly from
                    // `binding.0` so rings still draw even if `owner != primary_selected_unit`!
                    let caster = binding
                        .and_then(|(owner, _)| runner.world.unit(owner))
                        .or_else(|| {
                            runner
                                .input
                                .primary_selected_unit(&runner.world)
                                .and_then(|uid| runner.world.unit(uid))
                        });
                    let is_blink = params.effect == rw_types::AbilityEffect::Blink;
                    let is_emp = params.effect == rw_types::AbilityEffect::Emp;
                    let cast_range_tiles = ab.range.to_f32();
                    let ptr_bf = egui_point_to_battlefield_logical([pos.x, pos.y], ui_scale);
                    let point =
                        vec2_from_f32(runner.input.camera.screen_to_world(ptr_bf, bf_viewport));
                    let mut best_avail: Option<rw_sim::ActionAvailability> = None;
                    for &id in &runner.input.selected {
                        if binding.is_some_and(|(owner, _)| owner != id) {
                            continue;
                        }
                        let Some(u) = runner.world.unit(id) else {
                            continue;
                        };
                        if !runner.input.can_control_unit(&runner.world, u) {
                            continue;
                        }
                        let av = runner.world.action_availability(
                            id,
                            aid,
                            Some(point),
                            binding.map(|(_, s)| s),
                        );
                        if av == rw_sim::ActionAvailability::Valid {
                            best_avail = Some(av);
                            break;
                        }
                        if best_avail.is_none() {
                            best_avail = Some(av);
                        }
                    }
                    let lock_reason: Option<&str> = match best_avail {
                        Some(rw_sim::ActionAvailability::Valid) => None,
                        Some(rw_sim::ActionAvailability::Locked(reason)) => Some(reason),
                        _ => Some("Out of Range"),
                    };
                    let out_of_range = lock_reason.is_some();
                    if cast_range_tiles > 0.0
                        && let Some(c) = caster
                    {
                        let range_px = cast_range_tiles * zoom_egui;
                        let ring_col = if is_blink {
                            RW_ACCENT_CYAN
                        } else {
                            RW_ACCENT_AMBER
                        };

                        let slots = runner.world.unit_profile(c.unit_type).max_module_slots;
                        if is_blink && slots > 0 {
                            let max_s = usize::from(slots).min(6);
                            for s_idx in 0..max_s {
                                let s_u8 = u8::try_from(s_idx).unwrap_or(0);
                                if binding.is_none_or(|b| b == (c.id, s_u8))
                                    && runner
                                        .world
                                        .can_queue_modular_blink_on_slot(c.id, s_u8, None)
                                {
                                    let origin = c.modular_slot_world_pos(s_idx);
                                    painter.circle_stroke(
                                        world_to_egui([origin.x.to_f32(), origin.y.to_f32()]),
                                        range_px,
                                        Stroke::new(1.5, ring_col.gamma_multiply(0.75)),
                                    );
                                }
                            }
                        } else {
                            for origin in c.ability_origins(params.effect, slots) {
                                let x = origin.x.to_f32();
                                let y = origin.y.to_f32();
                                painter.circle_stroke(
                                    world_to_egui([x, y]),
                                    range_px,
                                    Stroke::new(1.5, ring_col.gamma_multiply(0.75)),
                                );
                            }
                        }
                    }
                    let col = if out_of_range {
                        RW_ACCENT_RED
                    } else if is_emp {
                        RW_ACCENT_AMBER
                    } else {
                        RW_ACCENT_CYAN
                    };
                    if is_emp {
                        let aoe_r = params.radius.to_f32() * zoom_egui;
                        let caption = if let Some(reason) = lock_reason {
                            format!("EMP Pulse — {reason}")
                        } else {
                            format!("EMP Pulse ({}t AoE)", params.radius.to_f32())
                        };
                        painter.circle_filled(pos, aoe_r, col.gamma_multiply(0.12));
                        painter.circle_stroke(pos, aoe_r, Stroke::new(1.8, col));
                        draw_crosshair_reticle(&painter, pos, 8.0, col);
                        draw_world_pill_badge(
                            &painter,
                            Pos2::new(pos.x, pos.y - aoe_r.min(96.0) - 8.0),
                            Align2::CENTER_BOTTOM,
                            &caption,
                            col,
                        );
                    } else if is_blink {
                        draw_crosshair_reticle(&painter, pos, 12.0, col);
                        painter.circle_stroke(pos, 16.0, Stroke::new(1.4, col));
                        let caption = if let Some(reason) = lock_reason {
                            format!("Blink — {reason} ({cast_range_tiles}t)")
                        } else {
                            format!("Blink Target ({cast_range_tiles}t)")
                        };
                        draw_world_pill_badge(
                            &painter,
                            Pos2::new(pos.x, pos.y - 20.0),
                            Align2::CENTER_BOTTOM,
                            &caption,
                            col,
                        );
                    } else {
                        let (_, full_name, _) = ability_display_meta(ab);
                        let caption = if let Some(reason) = lock_reason {
                            format!("{full_name} — {reason}")
                        } else {
                            full_name
                        };
                        draw_crosshair_reticle(&painter, pos, 11.0, col);
                        draw_world_pill_badge(
                            &painter,
                            Pos2::new(pos.x, pos.y - 16.0),
                            Align2::CENTER_BOTTOM,
                            &caption,
                            col,
                        );
                    }
                }
            }
            _ => {}
        }
    }

    // Sandbox click-to-place / action cursor reticle
    if !modal_blocking
        && !pointer_over_ui
        && matches!(
            runner.input.mode,
            CommandMode::SandboxPlaceUnit(_) | CommandMode::SandboxTool(_)
        )
        && let Some(pos) = hover_pos
    {
        if matches!(
            runner.input.mode,
            CommandMode::SandboxTool(SandboxCursorTool::DropNuke)
        ) {
            let col = RW_ACCENT_RED;
            let (outer_r, inner_r) =
                nuke_reticle_radii_px(NUKE_RETICLE_OUTER_RADIUS_TILES, zoom_egui);
            painter.circle_filled(pos, inner_r, col.gamma_multiply(0.08));
            painter.circle_stroke(pos, outer_r, Stroke::new(2.0, col));
            painter.circle_stroke(pos, inner_r, Stroke::new(1.6, col.gamma_multiply(0.85)));
            painter.line_segment(
                [
                    Pos2::new(pos.x - outer_r - 10.0, pos.y),
                    Pos2::new(pos.x + outer_r + 10.0, pos.y),
                ],
                Stroke::new(1.2, col),
            );
            painter.line_segment(
                [
                    Pos2::new(pos.x, pos.y - outer_r - 10.0),
                    Pos2::new(pos.x, pos.y + outer_r + 10.0),
                ],
                Stroke::new(1.2, col),
            );
            let badge_y = (pos.y - outer_r - 10.0).max(screen_top_y + 24.0);
            draw_world_pill_badge(
                &painter,
                Pos2::new(pos.x, badge_y),
                Align2::CENTER_BOTTOM,
                "Sandbox Nuke (12.5t)",
                col,
            );
        } else {
            // UI-033: Share exact per-tool world effect radius (`FinishQueue` = 4.0t, point tools
            // draw crisp crosshair only without a misleading area ring!).
            let (maybe_r_tiles, col, caption) = match runner.input.mode {
                CommandMode::SandboxPlaceUnit(uid) => {
                    let name = runner
                        .world
                        .registry()
                        .unit(uid)
                        .map_or("Unit", |p| primary_unit_name(&p.display_name));
                    (
                        Some(1.5_f32),
                        RW_ACCENT_EMERALD,
                        format!("Place {name} x{}", runner.sandbox.spawn_count),
                    )
                }
                CommandMode::SandboxTool(tool) => (
                    sandbox_tool_effect_radius_tiles(tool),
                    RW_ACCENT_AMBER,
                    match sandbox_tool_effect_radius_tiles(tool) {
                        Some(rt) if (rt - rt.round()).abs() > 0.05 => {
                            format!("{} ({rt:.1}t)", tool.banner_label())
                        }
                        Some(rt) => format!("{} ({rt:.0}t)", tool.banner_label()),
                        None => format!("{} (Point)", tool.banner_label()),
                    },
                ),
                _ => (None, RW_ACCENT_CYAN, String::new()),
            };
            let badge_offset_y = if let Some(r_tiles) = maybe_r_tiles {
                let real_r_px = (r_tiles * zoom_egui).max(4.0);
                painter.circle_stroke(pos, real_r_px, Stroke::new(1.8, col));
                draw_crosshair_reticle(&painter, pos, 8.0, col);
                real_r_px + 8.0
            } else {
                draw_crosshair_reticle(&painter, pos, 11.0, col);
                20.0
            };
            draw_world_pill_badge_clamped(
                &painter,
                Pos2::new(pos.x, pos.y - badge_offset_y),
                Pos2::new(pos.x, pos.y + badge_offset_y),
                &caption,
                col,
                safe_world_rect,
            );
        }
    }

    // P2SC-003: Render active scenario `mapText` floating battlefield labels!
    for mt in runner.world.scenario_active_map_texts() {
        let wx = Fixed::from_raw(mt.pos_x_raw).to_f32();
        let wy = Fixed::from_raw(mt.pos_y_raw).to_f32();
        let sp = world_to_egui([wx, wy]);
        if safe_world_rect.expand(48.0).contains(sp) {
            let accent = if mt
                .style
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("arrow"))
            {
                RW_ACCENT_AMBER
            } else {
                RW_ACCENT_CYAN
            };
            draw_world_pill_badge_clamped(
                &painter,
                Pos2::new(sp.x, sp.y - 8.0),
                Pos2::new(sp.x, sp.y + 8.0),
                &mt.text,
                accent,
                safe_world_rect,
            );
        }
    }

    // Compact hovered world unit status readout (neutral-safe `UI-001`, owner-tinted `UI-011`,
    // edge-clamped & flip-below near top edge `UI-032`, fog-fair!)
    if !modal_blocking
        && !pointer_over_ui
        && runner.input.mode == CommandMode::Normal
        && let Some(hovered_id) = runner.input.hovered
        && let Some(u) = runner.world.unit(hovered_id)
    {
        let visible = runner.effective_unit_visibility(u.id) == UnitVisibility::Visible;
        if visible {
            let name = runner
                .world
                .registry()
                .unit(u.unit_type)
                .map_or("Unit", |p| primary_unit_name(&p.display_name));
            let faction_lbl = crate::theme::team_short_label(u.team);
            let mut status_text = format!("{faction_lbl} {name}  |  {}/{} HP", u.hp, u.max_hp);
            if u.max_shield > 0 {
                let _ = write!(status_text, "  |  {}/{} SH", u.shield, u.max_shield);
            }
            if u.under_construction {
                let pct = (u.build_progress * 100) / u.build_time_ticks.max(1);
                let _ = write!(status_text, "  [{pct}%]");
            } else if u.is_submerged {
                status_text.push_str("  [Submerged]");
            } else if u.is_deployed {
                status_text.push_str("  [Deployed]");
            }
            let unit_scr = world_to_egui([
                u.pos.x.to_f32(),
                u.pos.y.to_f32() - crate::input::unit_visual_y_offset(&runner.world, u),
            ]);
            let unit_r_px = (u.radius.to_f32() * zoom_egui).clamp(10.0, 64.0);
            let col =
                crate::theme::owner_color32_for_config(runner.world.config(), u.owner, u.team);
            draw_world_pill_badge_clamped(
                &painter,
                Pos2::new(unit_scr.x, unit_scr.y - unit_r_px - 8.0),
                Pos2::new(unit_scr.x, unit_scr.y + unit_r_px + 8.0),
                &status_text,
                col,
                safe_world_rect,
            );
        }
    }

    // Active rich 11-kind tactical pings on world viewport (honors `show_map_pings_on_battlefield`
    // and the exact same viewer-team filter as `draw_top_left_minimap`, `P3CU-009`).
    if !runner.input.show_map_pings_on_battlefield {
        return;
    }
    let observer_reveal_all = runner.is_observer_reveal_all();
    if runner.tactical_pings.is_empty() {
        for ping in &runner.input.pings {
            if !observer_reveal_all && ping.team != viewer_team {
                continue;
            }
            let p = world_to_egui(ping.world_pos);
            let col = rgba8_to_color32(CYBERPUNK_HUD.accent_amber);
            let pulse = 10.0 + ((runner.time_secs * 2.5).fract() * 24.0);
            painter.circle_stroke(p, pulse, Stroke::new(2.0, col));
            painter.text(
                Pos2::new(p.x, p.y - pulse - 6.0),
                Align2::CENTER_BOTTOM,
                &ping.label,
                FontId::monospace(11.0),
                col,
            );
        }
    } else {
        for ping in &runner.tactical_pings {
            if !observer_reveal_all
                && ping.team != viewer_team
                && ping.alert_style != MinimapAlertStyle::Nuke
            {
                continue;
            }
            let p = world_to_egui(ping.world_pos);
            let col = rgba8_to_color32(ping.ping_kind.accent_color());
            let pulse = 10.0 + ((runner.time_secs * 2.5).fract() * 24.0);
            painter.circle_stroke(p, pulse, Stroke::new(2.0, col));
            painter.text(
                Pos2::new(p.x, p.y - pulse - 6.0),
                Align2::CENTER_BOTTOM,
                &ping.label,
                FontId::monospace(11.0),
                col,
            );
        }
    }
}

fn draw_crosshair_reticle(painter: &egui::Painter, center: Pos2, radius: f32, color: Color32) {
    let stroke = Stroke::new(1.6, color);
    painter.circle_stroke(center, radius, stroke);
    let inner = (radius * 0.45).max(3.0);
    let outer = radius + 5.0;
    painter.line_segment(
        [
            Pos2::new(center.x - outer, center.y),
            Pos2::new(center.x - inner, center.y),
        ],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(center.x + inner, center.y),
            Pos2::new(center.x + outer, center.y),
        ],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(center.x, center.y - outer),
            Pos2::new(center.x, center.y - inner),
        ],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(center.x, center.y + inner),
            Pos2::new(center.x, center.y + outer),
        ],
        stroke,
    );
}

fn draw_world_pill_badge(
    painter: &egui::Painter,
    anchor: Pos2,
    align: Align2,
    text: &str,
    accent: Color32,
) {
    let font = FontId::monospace(10.5);
    let max_wrap_w = (painter.clip_rect().width() - 28.0).clamp(120.0, 320.0);
    let galley = painter.layout(text.to_owned(), font, accent, max_wrap_w);
    let pad = Vec2::new(6.0, 3.0);
    let size = galley.size() + pad * 2.0;
    let mut rect = align.anchor_size(anchor, size);
    let clip = painter.clip_rect().shrink(6.0);
    if rect.max.x > clip.max.x {
        rect = rect.translate(Vec2::new(clip.max.x - rect.max.x, 0.0));
    }
    if rect.min.x < clip.min.x {
        rect = rect.translate(Vec2::new(clip.min.x - rect.min.x, 0.0));
    }
    if rect.min.y < clip.min.y {
        rect = rect.translate(Vec2::new(0.0, clip.min.y - rect.min.y));
    }
    if rect.max.y > clip.max.y {
        rect = rect.translate(Vec2::new(0.0, clip.max.y - rect.max.y));
    }
    painter.rect_filled(
        rect,
        CornerRadius::same(2),
        Color32::from_rgba_unmultiplied(8, 12, 20, 224),
    );
    painter.rect_stroke(
        rect,
        CornerRadius::same(2),
        Stroke::new(1.0, accent.gamma_multiply(0.85)),
        StrokeKind::Inside,
    );
    painter.galley(
        Pos2::new(rect.min.x + pad.x, rect.min.y + pad.y),
        galley,
        accent,
    );
}

/// Edge-aware world pill badge (`UI-032`) that wraps long names, flips below the target when near
/// the top edge, and clamps cleanly inside `bounds` (avoiding sidebar/viewport clipping).
fn draw_world_pill_badge_clamped(
    painter: &egui::Painter,
    above_anchor: Pos2,
    below_anchor: Pos2,
    text: &str,
    accent: Color32,
    bounds: Rect,
) {
    let font = FontId::monospace(10.5);
    let max_wrap_w = (bounds.width() - 16.0).clamp(120.0, 320.0);
    let galley = painter.layout(text.to_owned(), font, accent, max_wrap_w);
    let pad = Vec2::new(6.0, 3.0);
    let size = galley.size() + pad * 2.0;
    let mut rect = Align2::CENTER_BOTTOM.anchor_size(above_anchor, size);
    if rect.min.y < bounds.min.y {
        rect = Align2::CENTER_TOP.anchor_size(below_anchor, size);
    }
    if rect.max.x > bounds.max.x {
        rect = rect.translate(Vec2::new(bounds.max.x - rect.max.x, 0.0));
    }
    if rect.min.x < bounds.min.x {
        rect = rect.translate(Vec2::new(bounds.min.x - rect.min.x, 0.0));
    }
    if rect.max.y > bounds.max.y {
        rect = rect.translate(Vec2::new(0.0, bounds.max.y - rect.max.y));
    }
    if rect.min.y < bounds.min.y {
        rect = rect.translate(Vec2::new(0.0, bounds.min.y - rect.min.y));
    }
    painter.rect_filled(
        rect,
        CornerRadius::same(2),
        Color32::from_rgba_unmultiplied(8, 12, 20, 224),
    );
    painter.rect_stroke(
        rect,
        CornerRadius::same(2),
        Stroke::new(1.0, accent.gamma_multiply(0.85)),
        StrokeKind::Inside,
    );
    painter.galley(
        Pos2::new(rect.min.x + pad.x, rect.min.y + pad.y),
        galley,
        accent,
    );
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn handle_rts_keyboard_and_camera(
    ctx: &Context,
    runner: &mut MatchRunner,
    audio: &mut SynthAudioEngine,
    action: &mut HudFrameAction,
    edge_scroll_enabled: bool,
    egui_viewport: [f32; 2],
    bf_viewport: [f32; 2],
    ui_scale: f32,
    modal_blocking: bool,
) -> bool {
    let hover_pos = ctx.input(|i| i.pointer.hover_pos());
    let pointer_over_ui = is_pointer_over_active_ui(
        ctx,
        hover_pos,
        false,
        modal_blocking,
        runner.input.show_ping_palette,
    );
    let map_w = runner.world.map().world_width().to_f32();
    let map_h = runner.world.map().world_height().to_f32();
    let is_observer = runner.is_local_observer();
    let is_read_only = runner.is_local_read_only();
    let text_edit_focused = ctx.text_edit_focused();
    let escape_unfocused_text_edit = runner.input.was_text_edit_focused && !text_edit_focused;
    let external_escape_consumed = std::mem::take(&mut runner.input.external_escape_consumed);
    let numpad = crate::app::NumpadInputState::from_egui_ctx(ctx);
    let mut rebind_captured_this_frame = false;

    // Mouse-driven edge-scroll, MMB drag pan, and cursor-anchored scroll-wheel zoom remain active
    // even when a non-modal TextEdit (like Sandbox FIND:) or chat is focused — ONLY suppressed by modals/UI hover!
    if !modal_blocking && !pointer_over_ui {
        ctx.input(|input| {
            let dt = input.stable_dt.clamp(0.001, 0.05);
            let edge_mult = runner.input.edge_scroll_speed.clamp(0.0, 4.0);
            let pan_speed = (480.0 * edge_mult / runner.input.camera.safe_zoom()) * dt;
            let mut mouse_pan = [0.0_f32, 0.0_f32];

            if edge_scroll_enabled
                && edge_mult > 0.001
                && let Some(pos) = input.pointer.hover_pos()
            {
                let margin = 12.0;
                if pos.x <= margin {
                    mouse_pan[0] -= pan_speed;
                } else if pos.x >= egui_viewport[0] - margin {
                    mouse_pan[0] += pan_speed;
                }
                if pos.y <= margin {
                    mouse_pan[1] -= pan_speed;
                } else if pos.y >= egui_viewport[1] - margin {
                    mouse_pan[1] += pan_speed;
                }
            }

            if input.pointer.middle_down() {
                let delta = input.pointer.delta();
                let bf_delta = egui_point_to_battlefield_logical([delta.x, delta.y], ui_scale);
                mouse_pan[0] -= bf_delta[0] / runner.input.camera.safe_zoom();
                mouse_pan[1] -= bf_delta[1] / runner.input.camera.safe_zoom();
            }

            if mouse_pan[0].abs() > 0.0 || mouse_pan[1].abs() > 0.0 {
                runner.input.pan_camera(mouse_pan, map_w, map_h);
            }

            if input.smooth_scroll_delta.y.abs() > 0.1 {
                let zoom_mult = runner.input.scroll_speed.clamp(0.2, 4.0);
                let steps = input.smooth_scroll_delta.y * 0.03 * zoom_mult;
                if let Some(pos) = input.pointer.hover_pos() {
                    let bf_pos = egui_point_to_battlefield_logical([pos.x, pos.y], ui_scale);
                    runner.input.zoom_camera_at_screen_pos(
                        steps,
                        bf_pos,
                        bf_viewport,
                        map_w,
                        map_h,
                    );
                } else {
                    runner.input.zoom_camera(steps);
                }
            }
        });
    }

    // Gate RTS keyboard shortcuts strictly on `text_edit_focused() || chat_open` (NEVER
    // `egui_wants_keyboard_input()`, which locks out ALL keyboard input permanently after Tab!).
    if text_edit_focused || runner.input.chat_open {
        return false;
    }

    ctx.input(|input| {
        let mods = KeyModifiers::from_egui(input.modifiers);
        let kb = runner.input.keybinds.clone();

        // Interactive click-to-rebind capture inside F1 overlay (Escape cancels cleanly, 0-9 rejected when enabled!)
        if let Some((rebind_act, is_secondary)) = runner.input.pending_rebind {
            if kb.pressed_reserved_digit_for_config(input, &numpad) {
                runner.input.rebind_status_msg = Some(String::from(
                    "Keys 0–9 are reserved for Control Groups. Choose another key or press Esc.",
                ));
                audio.trigger(SfxCue::ErrorAlert);
                rebind_captured_this_frame = true;
                return;
            }
            if let Some(captured) = kb.capture_rebind_press_for_config(input, &numpad) {
                rebind_captured_this_frame = true;
                if let Some(chord) = captured {
                    if let Some(reason) = kb.reserved_reason(rebind_act, chord) {
                        runner.input.rebind_status_msg = Some(reason.to_owned());
                        audio.trigger(SfxCue::ErrorAlert);
                        return;
                    }
                    let swapped =
                        runner
                            .input
                            .keybinds
                            .rebind_slot_checked(rebind_act, is_secondary, chord);
                    runner.input.rebind_status_msg = swapped.map(|other| {
                        format!(
                            "Bound {} to {} (resolved conflict with {}).",
                            chord.display_label(),
                            rebind_act.display_name(),
                            other.display_name()
                        )
                    });
                    action.settings_dirty = true;
                    audio.trigger(SfxCue::BuildConfirm);
                } else {
                    runner.input.rebind_status_msg = None;
                    audio.trigger(SfxCue::UiClick);
                }
                runner.input.pending_rebind = None;
            }
            return;
        }

        // When a blocking modal (Esc Pause, Settings, F1 Keybinds, Victory/Defeat, or external
        // Named Save / In-Match Load / Leave Guard) is active, ONLY allow dynamic `CancelOrClear` /
        // `ToggleKeybindsOverlay` dismissal (NEVER hardcoded keys!).
        if modal_blocking {
            runner.input.suppressed_pan_keys.clear();
            if runner.input.external_modal_blocking
                || (runner.match_outcome.is_some() && !runner.outcome_dismissed)
            {
                return;
            }
            let was_kb_open = runner.input.show_keybinds_overlay;
            for &code in &KeyCode::ALL {
                if !KeybindConfig::is_code_pressed_in_egui(code, input, &numpad) {
                    continue;
                }
                if (escape_unfocused_text_edit || external_escape_consumed)
                    && code == KeyCode::Escape
                {
                    continue;
                }
                let is_modal_key = kb.matches_press(KeyAction::CancelOrClear, code, mods)
                    || (!runner.input.show_help_modal
                        && kb.matches_press(KeyAction::ToggleKeybindsOverlay, code, mods));
                if !is_modal_key {
                    continue;
                }
                let outcome = runner.input.dispatch_key_press(
                    &runner.world,
                    code,
                    mods,
                    input.time,
                    runner.nukes_enabled,
                    audio,
                );
                if !was_kb_open && runner.input.show_keybinds_overlay {
                    runner.input.pause_before_keybinds =
                        Some(runner.input.pause_before_menu.unwrap_or(runner.paused));
                    runner.input.show_in_game_settings = false;
                }
                if matches!(runner.mode, GameModeKind::Skirmish | GameModeKind::Sandbox) {
                    if outcome.toggled_pause_menu && runner.input.show_pause_menu {
                        runner.input.pause_before_menu.get_or_insert(
                            runner.input.pause_before_keybinds.unwrap_or(runner.paused),
                        );
                        runner.paused = true;
                    } else if (outcome.toggled_pause_menu || was_kb_open)
                        && !runner.input.show_keybinds_overlay
                        && !runner.input.show_pause_menu
                        && !runner.input.show_in_game_settings
                    {
                        runner.paused = runner
                            .input
                            .pause_before_menu
                            .take()
                            .or(runner.input.pause_before_keybinds.take())
                            .unwrap_or(runner.paused);
                    }
                    if !runner.input.show_keybinds_overlay {
                        runner.input.pause_before_keybinds = None;
                    }
                }
                break;
            }
            return;
        }

        let dt = input.stable_dt.clamp(0.001, 0.05);

        // Dynamic camera pan suppression (zero hardcoded Key::A / Key::S / Arrow*!):
        // prune released keys, and suppress any key that just fired a selection order until released.
        runner
            .input
            .suppressed_pan_keys
            .retain(|&k| KeybindConfig::is_code_down_in_egui(k, input, &numpad));
        let has_selection = !runner.input.selected.is_empty();
        if !is_read_only && has_selection && mods == KeyModifiers::NONE {
            for &code in &KeyCode::ALL {
                if KeybindConfig::is_code_pressed_in_egui(code, input, &numpad)
                    && kb.is_camera_pan_chord(code, KeyModifiers::NONE)
                    && kb.is_selection_order_chord(code, KeyModifiers::NONE)
                {
                    runner.input.suppressed_pan_keys.insert(code);
                }
            }
        }

        let suppressed = &runner.input.suppressed_pan_keys;
        let pan_up =
            kb.is_pan_down_egui_with_numpad(KeyAction::CameraPanUp, input, &numpad, suppressed);
        let pan_down =
            kb.is_pan_down_egui_with_numpad(KeyAction::CameraPanDown, input, &numpad, suppressed);
        let pan_left =
            kb.is_pan_down_egui_with_numpad(KeyAction::CameraPanLeft, input, &numpad, suppressed);
        let pan_right =
            kb.is_pan_down_egui_with_numpad(KeyAction::CameraPanRight, input, &numpad, suppressed);
        runner
            .input
            .pan_with_held_keys(pan_up, pan_down, pan_left, pan_right, dt, map_w, map_h);

        let zoom_in = kb.is_down_egui_with_numpad(KeyAction::CameraZoomIn, input, &numpad);
        let zoom_out = kb.is_down_egui_with_numpad(KeyAction::CameraZoomOut, input, &numpad);
        runner.input.zoom_with_keys(zoom_in, zoom_out, dt);

        // Discrete shortcut & control-group dispatch through canonical KeybindConfig
        let now_secs = input.time;
        for &code in &KeyCode::ALL {
            if !KeybindConfig::is_code_pressed_in_egui(code, input, &numpad) {
                continue;
            }
            if (escape_unfocused_text_edit || external_escape_consumed) && code == KeyCode::Escape {
                continue;
            }
            if is_read_only && is_read_only_blocked_key(&kb, code, mods, is_observer) {
                continue;
            }
            let was_kb_open = runner.input.show_keybinds_overlay;
            let outcome = runner.input.dispatch_key_press(
                &runner.world,
                code,
                mods,
                now_secs,
                runner.nukes_enabled,
                audio,
            );
            if !was_kb_open && runner.input.show_keybinds_overlay {
                runner.input.pause_before_keybinds = Some(runner.paused);
                runner.input.show_in_game_settings = false;
                // P2CU-041: Pause SP/Sandbox while the opaque F1 Keybinds modal is open!
                if matches!(runner.mode, GameModeKind::Skirmish | GameModeKind::Sandbox) {
                    runner.paused = true;
                }
            }
            if !is_read_only && !outcome.commands.is_empty() {
                runner.enqueue_commands(outcome.commands);
            }
            if outcome.jump_notification {
                let _ = runner.jump_to_next_notification();
            }
            if let Some(slot_idx) = outcome.command_slot
                && !is_read_only
            {
                let _ = trigger_command_slot(runner, slot_idx, mods.shift, mods.ctrl, audio);
            }
            if outcome.quick_save {
                if matches!(runner.mode, GameModeKind::Skirmish | GameModeKind::Sandbox) {
                    action.quick_save = true;
                } else if runner.mode == GameModeKind::Multiplayer {
                    runner.input.toast = Some(TacticalToast {
                        text: String::from(
                            "Quick save is only available in Single-Player and Sandbox",
                        ),
                        is_smart_flank: false,
                        ttl_secs: 2.2,
                    });
                    audio.trigger(SfxCue::ErrorAlert);
                }
            }
            if outcome.next_music_track {
                audio.next_music_track();
                let track = audio.current_music_track_name();
                runner.input.toast = Some(TacticalToast {
                    text: format!("Music: {track}"),
                    is_smart_flank: true,
                    ttl_secs: 2.5,
                });
            }
            if outcome.toggle_sandbox_invincible && runner.mode == GameModeKind::Sandbox {
                let next = !runner.input.sandbox_invincible;
                runner.input.sandbox_invincible = next;
                runner.sandbox_set_invincible(None, next);
                runner.input.toast = Some(TacticalToast {
                    text: String::from(if next {
                        "Sandbox: Invincible units enabled"
                    } else {
                        "Sandbox: Invincible units disabled"
                    }),
                    is_smart_flank: true,
                    ttl_secs: 2.5,
                });
            }
            if let Some(hi_res) = outcome.capture_screenshot {
                runner.request_screenshot(hi_res);
                runner.input.toast = Some(TacticalToast {
                    text: String::from(if hi_res {
                        "Capturing 2x hi-res screenshot..."
                    } else {
                        "Capturing screenshot..."
                    }),
                    is_smart_flank: true,
                    ttl_secs: 2.0,
                });
            }
            if outcome.toggled_pause_menu
                && matches!(runner.mode, GameModeKind::Skirmish | GameModeKind::Sandbox)
            {
                if runner.input.show_pause_menu {
                    runner.input.pause_before_menu = Some(runner.paused);
                    runner.paused = true;
                } else {
                    runner.paused = runner.input.pause_before_menu.take().unwrap_or(false);
                }
            }
            if outcome.toggle_pause {
                runner.toggle_pause();
            }
            if outcome.speed_delta > 0 {
                let _ = runner.step_game_speed_faster();
            } else if outcome.speed_delta < 0 {
                let _ = runner.step_game_speed_slower();
            }
        }
    });

    rebind_captured_this_frame
}

fn is_read_only_blocked_key(
    kb: &KeybindConfig,
    key: KeyCode,
    mods: KeyModifiers,
    is_observer: bool,
) -> bool {
    const COMMAND_SLOTS: &[KeyAction] = &[
        KeyAction::CommandSlot1,
        KeyAction::CommandSlot2,
        KeyAction::CommandSlot3,
        KeyAction::CommandSlot4,
        KeyAction::CommandSlot5,
        KeyAction::CommandSlot6,
        KeyAction::CommandSlot7,
        KeyAction::CommandSlot8,
        KeyAction::CommandSlot9,
        KeyAction::CommandSlot10,
    ];
    const MUTATING_ACTIONS: &[KeyAction] = &[
        KeyAction::AttackMove,
        KeyAction::Stop,
        KeyAction::Patrol,
        KeyAction::Guard,
        KeyAction::Repair,
        KeyAction::Reclaim,
        KeyAction::Upgrade,
        KeyAction::SellStructure,
        KeyAction::CancelAction,
        KeyAction::SetRally,
        KeyAction::ToggleSubmerge,
        KeyAction::UseAbility1,
        KeyAction::UseAbility2,
        KeyAction::LoadTransport,
        KeyAction::UnloadTransport,
        KeyAction::LaunchNuke,
        KeyAction::CycleStance,
        KeyAction::OpenBuildMenu,
        KeyAction::QuickSave,
        KeyAction::SandboxToggleInvincible,
    ];
    if COMMAND_SLOTS
        .iter()
        .any(|&slot| kb.matches_command_slot_press(slot, key, mods))
    {
        return true;
    }
    if is_observer && kb.matches_press(KeyAction::MapPing, key, mods) {
        return true;
    }
    MUTATING_ACTIONS.iter().any(|&action| {
        kb.matches_press(action, key, mods) || kb.matches_queueable_order_press(action, key, mods)
    })
}

fn is_box_drag_past_threshold(
    start_world: [f32; 2],
    end_world: [f32; 2],
    start_screen: Option<[f32; 2]>,
    end_screen: Option<[f32; 2]>,
) -> bool {
    if let (Some(ss), Some(es)) = (start_screen, end_screen) {
        let sdx = es[0] - ss[0];
        let sdy = es[1] - ss[1];
        return sdx.hypot(sdy) >= BOX_DRAG_MIN_SCREEN_PX;
    }
    let dx = end_world[0] - start_world[0];
    let dy = end_world[1] - start_world[1];
    dx * dx + dy * dy > 0.64
}

#[allow(clippy::too_many_lines)]
fn handle_viewport_pointer(
    ctx: &Context,
    runner: &mut MatchRunner,
    path_bridge: &mut SmartPathBridge,
    audio: &mut SynthAudioEngine,
    bf_viewport: [f32; 2],
    ui_scale: f32,
    pointer_over_ui: bool,
) {
    let (
        hover_pos,
        primary_pressed,
        primary_down,
        primary_released,
        secondary_pressed,
        secondary_down,
        secondary_released,
        ctrl,
        shift,
        alt,
        now,
    ) = ctx.input(|i| {
        (
            i.pointer.hover_pos(),
            i.pointer.primary_pressed(),
            i.pointer.primary_down(),
            i.pointer.primary_released(),
            i.pointer.secondary_pressed(),
            i.pointer.secondary_down(),
            i.pointer.secondary_released(),
            i.modifiers.ctrl,
            i.modifiers.shift,
            i.modifiers.alt,
            i.time,
        )
    });

    let is_replay = runner.mode == GameModeKind::Replay;
    let is_observer = runner.is_local_observer();
    let is_read_only = runner.is_local_read_only();

    // Honor MouseOrdersMode (`LeftActionRightSelect` swaps normal select vs order buttons)
    // BEFORE any early return so drags crossing HUD panels or leaving the window complete cleanly!
    let swap_orders = runner.input.mouse_orders == MouseOrdersMode::LeftActionRightSelect;
    let (sel_pressed, sel_down, sel_released, ord_pressed, ord_down, ord_released) = if swap_orders
    {
        (
            secondary_pressed,
            secondary_down,
            secondary_released,
            primary_pressed,
            primary_down,
            primary_released,
        )
    } else {
        (
            primary_pressed,
            primary_down,
            primary_released,
            secondary_pressed,
            secondary_down,
            secondary_released,
        )
    };

    let swap_place = runner.input.mouse_placement == MousePlacementMode::LeftCancelRightApply;
    let (apply_pressed, apply_down, apply_released, cancel_pressed) = if swap_place {
        (
            secondary_pressed,
            secondary_down,
            secondary_released,
            primary_pressed,
        )
    } else {
        (
            primary_pressed,
            primary_down,
            primary_released,
            secondary_pressed,
        )
    };

    if pointer_over_ui {
        runner.input.hovered = None;
        if runner.input.build_drag_start_world.is_some() {
            if cancel_pressed || is_read_only {
                runner.input.cancel_build_drag();
            } else if apply_released || !apply_down {
                // P2CU-102: Freeze build-line drag over UI panels — release at the last battlefield
                // drag coordinate instead of projecting through the HUD panel!
                let end = runner
                    .input
                    .build_drag_end_world
                    .or(runner.input.build_drag_start_world)
                    .unwrap_or([0.0, 0.0]);
                let cmds = runner.input.finish_build_drag(
                    &runner.world,
                    end,
                    shift,
                    runner.nukes_enabled,
                    audio,
                );
                runner.enqueue_commands(cmds);
            }
        } else {
            runner.input.build_ghost = None;
        }
        // Never drop release events on active drags that crossed onto a HUD panel!
        if let Some(start) = runner.input.box_drag_start_world {
            let end_screen =
                hover_pos.map(|p| egui_point_to_battlefield_logical([p.x, p.y], ui_scale));
            if let Some(bf_ptr) = end_screen {
                let wpos = runner.input.camera.screen_to_world(bf_ptr, bf_viewport);
                runner.input.box_drag_end_world = Some(wpos);
            }
            if sel_released || !sel_down {
                let end = runner.input.box_drag_end_world.unwrap_or(start);
                if is_box_drag_past_threshold(
                    start,
                    end,
                    runner.input.box_drag_start_screen,
                    end_screen,
                ) {
                    let _ = runner.input.finish_box_select_with_mods(
                        &runner.world,
                        [start[0], start[1], end[0], end[1]],
                        shift,
                        ctrl,
                        audio,
                    );
                } else {
                    runner.input.box_drag_start_world = None;
                    runner.input.box_drag_end_world = None;
                    runner.input.box_drag_start_screen = None;
                }
            }
        }
        if runner.input.rmb_drag_start_world.is_some() {
            if let Some(ptr) = hover_pos {
                let bf_ptr = egui_point_to_battlefield_logical([ptr.x, ptr.y], ui_scale);
                let wpos = runner.input.camera.screen_to_world(bf_ptr, bf_viewport);
                if ord_released || !ord_down {
                    if is_read_only {
                        runner.input.cancel_rmb_drag();
                    } else {
                        let report = runner.input.finish_rmb_drag_with_screen(
                            &mut runner.world,
                            path_bridge,
                            wpos,
                            Some(bf_ptr),
                            shift,
                            alt,
                            now,
                            audio,
                        );
                        runner.enqueue_commands(report.commands);
                    }
                } else if ord_down {
                    runner
                        .input
                        .update_rmb_drag_with_screen(&runner.world, wpos, Some(bf_ptr));
                }
            } else if ord_released || !ord_down {
                runner.input.cancel_rmb_drag();
            }
        }
        return;
    }

    let Some(ptr) = hover_pos else {
        runner.input.hovered = None;
        runner.input.build_ghost = None;
        if runner.input.build_drag_start_world.is_some() && !apply_down {
            runner.input.cancel_build_drag();
        }
        if runner.input.box_drag_start_world.is_some() && !sel_down {
            runner.input.box_drag_start_world = None;
            runner.input.box_drag_end_world = None;
            runner.input.box_drag_start_screen = None;
        }
        if runner.input.rmb_drag_start_world.is_some() && !ord_down {
            runner.input.cancel_rmb_drag();
        }
        return;
    };
    let screen_pos = egui_point_to_battlefield_logical([ptr.x, ptr.y], ui_scale);
    let world_pos = runner.input.camera.screen_to_world(screen_pos, bf_viewport);
    let viewer = runner.active_viewer_team();
    let reveal_all = runner.is_observer_reveal_all();

    // Update hover highlight (strictly respecting Fog of War, isolated player vision, and paused Sandbox toggles) and build placement ghost
    let suppress_sim_reveal = runner.suppress_sim_reveal_all();
    runner.input.hovered = crate::input::find_visible_unit_at_world_for_player(
        &runner.world,
        world_pos,
        viewer,
        runner.active_viewer_player(),
        reveal_all,
        suppress_sim_reveal,
        None,
        runner.input.cursor_zoom_scale(),
        Some(&runner.input.selected),
    );
    runner.input.update_build_ghost_with_rules_and_shift(
        &runner.world,
        world_pos,
        runner.nukes_enabled,
        shift,
    );

    if matches!(runner.input.mode, CommandMode::BuildPlacement(_)) {
        if cancel_pressed {
            runner.input.cancel_build_drag();
            runner.input.mode = CommandMode::Normal;
            runner.input.build_ghost = None;
            audio.trigger(SfxCue::UiClick);
        } else if apply_pressed {
            if is_read_only {
                runner.input.cancel_build_drag();
                runner.input.mode = CommandMode::Normal;
                runner.input.build_ghost = None;
            } else if apply_released {
                let cmds = runner.input.confirm_modal_command_with_rules(
                    &runner.world,
                    world_pos,
                    shift,
                    runner.nukes_enabled,
                    audio,
                );
                runner.enqueue_commands(cmds);
            } else {
                runner.input.begin_build_drag(
                    &runner.world,
                    world_pos,
                    runner.nukes_enabled,
                    shift,
                );
            }
        } else if runner.input.build_drag_start_world.is_some() {
            if apply_released || !apply_down {
                if is_read_only {
                    runner.input.cancel_build_drag();
                } else {
                    let cmds = runner.input.finish_build_drag(
                        &runner.world,
                        world_pos,
                        shift,
                        runner.nukes_enabled,
                        audio,
                    );
                    runner.enqueue_commands(cmds);
                }
            } else if apply_down {
                runner.input.update_build_drag(
                    &runner.world,
                    world_pos,
                    runner.nukes_enabled,
                    shift,
                );
            }
        }
        return;
    }

    // Handle Sandbox click-to-place and Sandbox cursor action tools (honors MousePlacementMode!)
    if matches!(
        runner.input.mode,
        CommandMode::SandboxPlaceUnit(_) | CommandMode::SandboxTool(_)
    ) {
        if cancel_pressed {
            runner.input.mode = CommandMode::Normal;
            audio.trigger(SfxCue::UiClick);
            return;
        }
        if apply_pressed && !is_read_only && runner.mode == GameModeKind::Sandbox {
            match runner.input.mode {
                CommandMode::SandboxPlaceUnit(utype) => {
                    runner.enqueue_command(SimCommand::SandboxSpawnUnit {
                        team: runner.sandbox.active_team,
                        owner: Some(runner.input.local_player),
                        unit_type: utype,
                        pos: vec2_from_f32(world_pos),
                        count: runner.sandbox.spawn_count,
                    });
                    audio.trigger(SfxCue::BuildConfirm);
                }
                CommandMode::SandboxTool(tool) => {
                    match tool {
                        SandboxCursorTool::Clone50 => {
                            runner.enqueue_command(SimCommand::SandboxBrush {
                                pos: vec2_from_f32(world_pos),
                                tool: rw_types::SandboxBrush::Clone,
                            });
                        }
                        SandboxCursorTool::Delete => {
                            runner.enqueue_command(SimCommand::SandboxBrush {
                                pos: vec2_from_f32(world_pos),
                                tool: rw_types::SandboxBrush::Delete,
                            });
                        }
                        SandboxCursorTool::Kill => {
                            runner.enqueue_command(SimCommand::SandboxBrush {
                                pos: vec2_from_f32(world_pos),
                                tool: rw_types::SandboxBrush::Kill,
                            });
                        }
                        SandboxCursorTool::FinishQueue => {
                            runner.enqueue_command(SimCommand::SandboxBrush {
                                pos: vec2_from_f32(world_pos),
                                tool: rw_types::SandboxBrush::FinishQueue,
                            });
                        }
                        SandboxCursorTool::DropNuke => {
                            runner.sandbox_drop_nuke(world_pos, runner.sandbox.active_team);
                        }
                        SandboxCursorTool::ChangeTeam => {
                            runner.sandbox_set_unit_team_at(
                                world_pos,
                                3.0,
                                runner.sandbox.active_team,
                            );
                        }
                    }
                    audio.trigger(SfxCue::BuildConfirm);
                }
                _ => {}
            }
        }
        return;
    }

    if runner.input.mode == CommandMode::TeamPing {
        if apply_pressed {
            if !is_observer {
                let kind = runner.selected_ping_kind;
                if is_replay {
                    runner.push_minimap_alert(world_pos, viewer, kind.alert_style(), kind.label());
                    audio.trigger(SfxCue::TeamPing);
                } else {
                    let res = runner.emit_tactical_ping(world_pos, kind);
                    if res == crate::match_runner::PingDispatchResult::Dispatched {
                        audio.trigger(SfxCue::TeamPing);
                    } else {
                        audio.trigger(SfxCue::ErrorAlert);
                    }
                }
            }
            runner.input.mode = CommandMode::Normal;
            runner.input.show_ping_palette = false;
        } else if cancel_pressed {
            runner.input.mode = CommandMode::Normal;
            runner.input.show_ping_palette = false;
            audio.trigger(SfxCue::UiClick);
        }
        return;
    }

    if runner.input.mode != CommandMode::Normal {
        if apply_pressed {
            runner.input.record_world_press_history(now, screen_pos);
            if is_read_only {
                runner.input.mode = CommandMode::Normal;
                runner.input.build_ghost = None;
            } else {
                let cmds = runner.input.confirm_modal_command_with_rules(
                    &runner.world,
                    world_pos,
                    shift,
                    runner.nukes_enabled,
                    audio,
                );
                runner.enqueue_commands(cmds);
            }
        } else if cancel_pressed {
            runner.input.mode = CommandMode::Normal;
            runner.input.patrol_points_placed = 0;
            runner.input.build_ghost = None;
            audio.trigger(SfxCue::UiClick);
        }
        return;
    }

    if sel_pressed {
        runner.input.box_drag_start_world = Some(world_pos);
        runner.input.box_drag_end_world = Some(world_pos);
        runner.input.box_drag_start_screen = Some(screen_pos);
    }
    if (sel_released || (!sel_down && !sel_pressed))
        && let Some(start) = runner.input.box_drag_start_world
    {
        let start_screen = runner.input.box_drag_start_screen;
        if is_box_drag_past_threshold(start, world_pos, start_screen, Some(screen_pos)) {
            let _ = runner.input.finish_box_select_with_mods(
                &runner.world,
                [start[0], start[1], world_pos[0], world_pos[1]],
                shift,
                ctrl,
                audio,
            );
        } else {
            runner.input.box_drag_start_world = None;
            runner.input.box_drag_end_world = None;
            runner.input.box_drag_start_screen = None;
            runner.input.left_click_select_with_mods(
                &runner.world,
                world_pos,
                bf_viewport,
                shift,
                ctrl,
                now,
                audio,
            );
        }
    } else if sel_down && runner.input.box_drag_start_world.is_some() {
        runner.input.box_drag_end_world = Some(world_pos);
    }

    if is_read_only {
        runner.input.cancel_rmb_drag();
        return;
    }

    if ord_pressed {
        runner.input.begin_rmb_press(world_pos, screen_pos, now);
    }
    if (ord_released || (!ord_down && !ord_pressed)) && runner.input.rmb_drag_start_world.is_some()
    {
        let report = runner.input.finish_rmb_drag_with_screen(
            &mut runner.world,
            path_bridge,
            world_pos,
            Some(screen_pos),
            shift,
            alt,
            now,
            audio,
        );
        runner.enqueue_commands(report.commands);
    } else if ord_down && runner.input.rmb_drag_start_world.is_some() {
        runner
            .input
            .update_rmb_drag_with_screen(&runner.world, world_pos, Some(screen_pos));
    }
}
