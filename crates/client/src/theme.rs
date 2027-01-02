//! Rusty Warfare PC desktop UI theme with subtle cyberpunk dystopian accents.
//!
//! Dark semi-opaque gunmetal/slate panels (`#0D131C` / `#131B26`), crisp 1px borders,
//! clean plain-English typography, and subtle 2px cyberpunk neon accent bars
//! (cyan `#00E5FF`, amber `#FFB020`, emerald `#2CE59B`, red `#FF3B5C`) on headers,
//! active tabs, and primary actions.

use egui::epaint::Shadow;
use egui::{
    Align2, Color32, CornerRadius, FontFamily, FontId, Frame, Margin, Painter, Pos2, Rect,
    Response, RichText, Sense, Stroke, StrokeKind, Style, TextStyle, Ui, Vec2, Visuals,
};
use rw_types::{BiomeKind, CYBERPUNK_HUD, Rgba8};

#[allow(clippy::cast_possible_truncation)]
const fn premultiply_channel(ch: u8, alpha: u8) -> u8 {
    let prod = (ch as u16) * (alpha as u16);
    ((prod + 127) / 255) as u8
}

/// Converts a compile-time [`Rgba8`] token into a premultiplied [`Color32`] matching
/// [`egui::Color32::from_rgba_unmultiplied`].
const fn rgba8_const_color32(c: Rgba8) -> Color32 {
    if c.a() == 255 {
        Color32::from_rgb(c.r(), c.g(), c.b())
    } else {
        Color32::from_rgba_premultiplied(
            premultiply_channel(c.r(), c.a()),
            premultiply_channel(c.g(), c.a()),
            premultiply_channel(c.b(), c.a()),
            c.a(),
        )
    }
}

/// Dark semi-opaque gunmetal/slate panel surface derived from [`CYBERPUNK_HUD`] (`P2DM-015`).
pub const RW_PANEL_BG: Color32 = rgba8_const_color32(CYBERPUNK_HUD.panel_bg);
/// Elevated slate card / button fill derived from [`CYBERPUNK_HUD`].
pub const RW_PANEL_ELEVATED: Color32 = rgba8_const_color32(CYBERPUNK_HUD.panel_bg_elevated);
/// Subtle crisp 1px slate panel border derived from [`CYBERPUNK_HUD`].
pub const RW_BORDER_SLATE: Color32 = rgba8_const_color32(CYBERPUNK_HUD.border_dim);
/// Subtle cyberpunk cyan neon accent derived from [`CYBERPUNK_HUD`] (`#00E5FF`).
pub const RW_ACCENT_CYAN: Color32 = rgba8_const_color32(CYBERPUNK_HUD.accent_cyan);
/// Subtle cyberpunk amber neon accent derived from [`CYBERPUNK_HUD`].
pub const RW_ACCENT_AMBER: Color32 = rgba8_const_color32(CYBERPUNK_HUD.accent_amber);
/// Subtle cyberpunk emerald neon accent (`#2CE59B`).
pub const RW_ACCENT_EMERALD: Color32 = Color32::from_rgb(0x2C, 0xE5, 0x9B);
/// Subtle cyberpunk danger red neon accent derived from [`CYBERPUNK_HUD`].
pub const RW_ACCENT_RED: Color32 = rgba8_const_color32(CYBERPUNK_HUD.alert_danger);
/// Muted neutral steel tint for neutral world entities (`TeamId(255)` / `PlayerId(255)`).
pub const NEUTRAL_TEAM_COLOR32: Color32 = Color32::from_rgb(0x8E, 0xA0, 0xB4);
/// Muted neutral steel `Rgba8` tint matching [`NEUTRAL_TEAM_COLOR32`].
pub const NEUTRAL_TEAM_RGBA8: Rgba8 = Rgba8::from_rgb(0x8E, 0xA0, 0xB4);

/// Returns `true` when `team` represents neutral world entities (`TeamId(255)`).
#[must_use]
pub const fn is_neutral_team(team: rw_types::TeamId) -> bool {
    team.0 == u8::MAX
}

/// Returns `true` when `player` represents the neutral owner sentinel (`PlayerId(255)`).
#[must_use]
pub const fn is_neutral_player(player: rw_types::PlayerId) -> bool {
    player.0 == u8::MAX
}

/// Returns a neutral-safe short faction badge label (`"Neutral"` or `"T1"`..`"T10"`).
#[must_use]
pub fn team_short_label(team: rw_types::TeamId) -> String {
    if is_neutral_team(team) {
        String::from("Neutral")
    } else {
        format!("T{}", u16::from(team.0) + 1)
    }
}

/// Returns a neutral-safe full faction label (`"Neutral"` or `"Team 1"`..`"Team 10"`).
#[must_use]
pub fn team_full_label(team: rw_types::TeamId) -> String {
    if is_neutral_team(team) {
        String::from("Neutral")
    } else {
        format!("Team {}", u16::from(team.0) + 1)
    }
}

/// Returns a color-independent secondary geometric shape cue for `team` (`UI-011` / `UI-044`).
#[must_use]
pub const fn team_shape_glyph(team: rw_types::TeamId) -> &'static str {
    const SHAPES: [&str; 10] = ["◆", "▲", "■", "●", "★", "⬢", "✚", "▼", "◈", "⬟"];
    if is_neutral_team(team) {
        return "○";
    }
    SHAPES[(team.0 as usize) % SHAPES.len()]
}

/// Converts an `rw_types::Rgba8` color token into an `egui::Color32`.
#[must_use]
pub fn rgba8_to_color32(c: Rgba8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), c.a())
}

/// Converts an `rw_types::Rgba8` with a custom alpha override.
#[must_use]
pub fn rgba8_with_alpha(c: Rgba8, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), alpha)
}

/// Returns the team neon accent color for `color_idx` (`0..10`, wrapping safely across all 10 slots).
#[must_use]
pub fn team_color32(color_idx: usize) -> Color32 {
    let idx = color_idx % CYBERPUNK_HUD.team_palette.len();
    rgba8_to_color32(CYBERPUNK_HUD.team_palette[idx])
}

/// Returns the team neon RGB triple `[r, g, b]` for `color_idx` (`0..10`, wrapping safely).
#[must_use]
pub const fn team_rgb(color_idx: u8) -> [u8; 3] {
    let c = CYBERPUNK_HUD.team_color(color_idx);
    [c.r(), c.g(), c.b()]
}

/// Resolves the configured `PlayerSlot::color_index` for `team` from `config` (falling back to `team.0`).
#[must_use]
pub fn team_color_index_in_config(config: &rw_types::MatchConfig, team: rw_types::TeamId) -> u8 {
    config
        .players
        .iter()
        .find(|p| p.team == team)
        .map_or(team.0, |p| p.color_index)
}

/// Resolves the configured `PlayerSlot::color_index` for `owner` first, falling back to `team`.
/// Returns `None` for neutral entities (`TeamId(255)` / `PlayerId(255)`).
#[must_use]
pub fn owner_color_index_in_config(
    config: &rw_types::MatchConfig,
    owner: rw_types::PlayerId,
    team: rw_types::TeamId,
) -> Option<u8> {
    if is_neutral_team(team) || is_neutral_player(owner) {
        return None;
    }
    if let Some(slot) = config.players.iter().find(|p| p.id == owner) {
        return Some(slot.color_index);
    }
    Some(team_color_index_in_config(config, team))
}

/// Resolves the neutral-aware [`Rgba8`] faction tint for `(owner, team)` honoring per-player
/// `PlayerSlot::color_index` before falling back to team color (`UI-001`, `UI-011`).
#[must_use]
pub fn owner_rgba8_for_config(
    config: &rw_types::MatchConfig,
    owner: rw_types::PlayerId,
    team: rw_types::TeamId,
) -> Rgba8 {
    match owner_color_index_in_config(config, owner, team) {
        Some(idx) => CYBERPUNK_HUD.team_color(idx),
        None => NEUTRAL_TEAM_RGBA8,
    }
}

/// Resolves the neutral-aware [`Color32`] faction tint for `(owner, team)` honoring per-player
/// `PlayerSlot::color_index` before falling back to team color (`UI-001`, `UI-011`).
#[must_use]
pub fn owner_color32_for_config(
    config: &rw_types::MatchConfig,
    owner: rw_types::PlayerId,
    team: rw_types::TeamId,
) -> Color32 {
    rgba8_to_color32(owner_rgba8_for_config(config, owner, team))
}

/// Resolves the [`Color32`] for `team` honoring `PlayerSlot::color_index` across all 10 team
/// colors, and returning muted steel for neutral (`TeamId(255)`).
#[must_use]
pub fn team_color32_for_config(config: &rw_types::MatchConfig, team: rw_types::TeamId) -> Color32 {
    if is_neutral_team(team) {
        return NEUTRAL_TEAM_COLOR32;
    }
    let idx = team_color_index_in_config(config, team);
    rgba8_to_color32(CYBERPUNK_HUD.team_color(idx))
}

/// Paints crisp high-contrast text with a 1px dark outline/shadow behind it so labels over bright
/// HP/Shield/Energy bars maintain >= 7:1 contrast against every bar color.
pub fn draw_outlined_text(
    painter: &Painter,
    pos: Pos2,
    align: Align2,
    text: &str,
    font: FontId,
    color: Color32,
) {
    let shadow = Color32::from_rgba_unmultiplied(4, 7, 13, 245);
    for (ox, oy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0), (1.0, 1.0)] {
        painter.text(
            Pos2::new(pos.x + ox, pos.y + oy),
            align,
            text,
            font.clone(),
            shadow,
        );
    }
    painter.text(pos, align, text, font, color);
}

/// Returns the primary neon badge accent color for a cyberpunk [`BiomeKind`].
#[must_use]
pub fn biome_accent_color(biome: BiomeKind) -> Color32 {
    let pal = biome.palette();
    rgba8_to_color32(pal.hazard_accent)
}

/// Returns a concise plain-English display label for a [`BiomeKind`].
#[must_use]
pub const fn biome_label(biome: BiomeKind) -> &'static str {
    match biome {
        BiomeKind::NeonRidge => "Neon Ridge",
        BiomeKind::AshDesert => "Ash Desert",
        BiomeKind::SlagCaldera => "Slag Caldera",
        BiomeKind::AcidWetlands => "Acid Wetlands",
        BiomeKind::DarkArchipelago => "Dark Archipelago",
        BiomeKind::ToxicHighlands => "Toxic Highlands",
    }
}

/// Applies the canonical Rusty Warfare PC slate + subtle cyberpunk visual theme to `ctx`.
pub fn apply_cyberpunk_theme(ctx: &egui::Context) {
    let mut style = Style::default();
    let mut visuals = Visuals::dark();

    let panel_bg = RW_PANEL_BG;
    let elevated = RW_PANEL_ELEVATED;
    let border_dim = RW_BORDER_SLATE;
    let accent_cyan = rgba8_to_color32(CYBERPUNK_HUD.border_active);
    let text_primary = rgba8_to_color32(CYBERPUNK_HUD.text_primary);
    let text_muted = rgba8_to_color32(CYBERPUNK_HUD.text_muted);

    visuals.dark_mode = true;
    visuals.override_text_color = Some(text_primary);
    visuals.panel_fill = panel_bg;
    visuals.window_fill = Color32::from_rgba_unmultiplied(0x0D, 0x13, 0x1C, 246);
    visuals.faint_bg_color = Color32::from_rgba_unmultiplied(0x13, 0x1B, 0x26, 200);
    visuals.extreme_bg_color = Color32::from_rgb(0x08, 0x0D, 0x14);
    visuals.hyperlink_color = accent_cyan;
    visuals.warn_fg_color = RW_ACCENT_AMBER;
    visuals.error_fg_color = RW_ACCENT_RED;

    visuals.window_stroke = Stroke::new(1.0, border_dim);
    visuals.window_corner_radius = CornerRadius::same(2);
    visuals.window_shadow = Shadow {
        offset: [0, 4],
        blur: 14,
        spread: 0,
        color: Color32::from_rgba_unmultiplied(0, 0, 0, 140),
    };
    visuals.popup_shadow = visuals.window_shadow;
    visuals.menu_corner_radius = CornerRadius::same(2);

    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(0x00, 0xE5, 0xFF, 0x3A);
    visuals.selection.stroke = Stroke::new(1.0, accent_cyan);
    visuals.slider_trailing_fill = true;

    visuals.widgets.noninteractive.bg_fill = panel_bg;
    visuals.widgets.noninteractive.weak_bg_fill = panel_bg;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, border_dim);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, text_muted);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(2);

    // Crisp slate rail & control surface (`#1E2C3E` with `#3A5575` border) clearly distinct
    // from `RW_PANEL_BG` so slider tracks, checkboxes, and inputs remain unmistakable, while
    // buttons keep the darker `elevated` surface via `weak_bg_fill`.
    let slider_rail_bg = Color32::from_rgba_unmultiplied(0x1E, 0x2C, 0x3E, 250);
    let slider_rail_border = Color32::from_rgba_unmultiplied(0x3A, 0x55, 0x75, 240);
    visuals.widgets.inactive.bg_fill = slider_rail_bg;
    visuals.widgets.inactive.weak_bg_fill = elevated;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, slider_rail_border);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, text_primary);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(2);

    visuals.widgets.hovered.bg_fill = Color32::from_rgba_unmultiplied(0x1B, 0x2A, 0x3D, 245);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgba_unmultiplied(0x1B, 0x2A, 0x3D, 245);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, accent_cyan);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.2, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(2);

    visuals.widgets.active.bg_fill = Color32::from_rgba_unmultiplied(0x14, 0x35, 0x4A, 250);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgba_unmultiplied(0x14, 0x35, 0x4A, 250);
    visuals.widgets.active.bg_stroke = Stroke::new(1.2, accent_cyan);
    visuals.widgets.active.fg_stroke = Stroke::new(1.4, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(2);

    visuals.widgets.open.bg_fill = elevated;
    visuals.widgets.open.weak_bg_fill = elevated;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, accent_cyan);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0, accent_cyan);
    visuals.widgets.open.corner_radius = CornerRadius::same(2);

    style.visuals = visuals;
    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.button_padding = Vec2::new(10.0, 5.0);
    style.spacing.window_margin = Margin::same(10);

    style.text_styles = [
        (
            TextStyle::Heading,
            FontId::new(18.0, FontFamily::Proportional),
        ),
        (TextStyle::Body, FontId::new(13.0, FontFamily::Proportional)),
        (
            TextStyle::Monospace,
            FontId::new(12.0, FontFamily::Monospace),
        ),
        (
            TextStyle::Button,
            FontId::new(13.0, FontFamily::Proportional),
        ),
        (
            TextStyle::Small,
            FontId::new(11.5, FontFamily::Proportional),
        ),
    ]
    .into();

    ctx.set_theme(egui::Theme::Dark);
    ctx.set_style_of(egui::Theme::Dark, style);
}

/// Standard semi-opaque gunmetal/slate panel frame (`#0D131C`) with a crisp 1px border.
pub fn hud_panel_frame(border: Color32) -> Frame {
    Frame::new()
        .fill(RW_PANEL_BG)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(2))
        .inner_margin(Margin::same(10))
}

/// Elevated dark slate card frame (`#131B26`) for menus, dialogs, and detail panes.
pub fn elevated_card_frame(border: Color32) -> Frame {
    Frame::new()
        .fill(RW_PANEL_ELEVATED)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(2))
        .inner_margin(Margin::same(10))
}

/// Slate menu surface (`#0D131C` with crisp 1px accent-tinted border).
pub fn rw_menu_panel_frame(accent: Color32) -> Frame {
    Frame::new()
        .fill(RW_PANEL_BG)
        .stroke(Stroke::new(1.0, accent.gamma_multiply(0.55)))
        .corner_radius(CornerRadius::same(2))
        .inner_margin(Margin::same(10))
}

/// Paints crisp cyberpunk L-shaped corner brackets around `rect`.
pub fn draw_corner_brackets(painter: &Painter, rect: Rect, color: Color32, len: f32, width: f32) {
    let stroke = Stroke::new(width, color);
    let min = rect.min;
    let max = rect.max;
    // Top-left
    painter.line_segment([min, Pos2::new(min.x + len, min.y)], stroke);
    painter.line_segment([min, Pos2::new(min.x, min.y + len)], stroke);
    // Top-right
    painter.line_segment(
        [Pos2::new(max.x - len, min.y), Pos2::new(max.x, min.y)],
        stroke,
    );
    painter.line_segment(
        [Pos2::new(max.x, min.y), Pos2::new(max.x, min.y + len)],
        stroke,
    );
    // Bottom-left
    painter.line_segment(
        [Pos2::new(min.x, max.y - len), Pos2::new(min.x, max.y)],
        stroke,
    );
    painter.line_segment(
        [Pos2::new(min.x, max.y), Pos2::new(min.x + len, max.y)],
        stroke,
    );
    // Bottom-right
    painter.line_segment([Pos2::new(max.x - len, max.y), max], stroke);
    painter.line_segment([Pos2::new(max.x, max.y - len), max], stroke);
}

/// Paints subtle horizontal scanlines across `rect`.
pub fn draw_scanlines(painter: &Painter, rect: Rect, step_px: f32) {
    let step = step_px.max(2.0);
    let scan_col = rgba8_to_color32(CYBERPUNK_HUD.scanline_overlay);
    let stroke = Stroke::new(1.0, scan_col);
    let mut y = rect.min.y;
    while y < rect.max.y {
        painter.line_segment([Pos2::new(rect.min.x, y), Pos2::new(rect.max.x, y)], stroke);
        y += step;
    }
}

/// Renders a clean PC section header with a subtle 2px cyberpunk left accent bar
/// and bottom hairline rule. Measures and truncates long titles gracefully so they never overflow
/// narrow panels (`UI-032`), exposing full text on hover.
pub fn section_header(ui: &mut Ui, title: &str, accent: Color32) {
    let row_h = 22.0;
    let w = ui.available_width().max(80.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, row_h), Sense::hover());
    let p = ui.painter();
    // Subtle 2px neon left accent bar
    p.rect_filled(
        Rect::from_min_size(
            Pos2::new(rect.min.x, rect.min.y + 3.0),
            Vec2::new(2.0, row_h - 8.0),
        ),
        CornerRadius::ZERO,
        accent,
    );
    let font = FontId::proportional(13.5);
    let text_col = Color32::from_rgb(0xE8, 0xF1, 0xF8);
    let avail_text_w = (rect.width() - 12.0).max(24.0);
    let mut display = title.to_owned();
    let full_w = p
        .layout_no_wrap(display.clone(), font.clone(), text_col)
        .size()
        .x;
    let truncated = if full_w > avail_text_w {
        let mut chars: Vec<char> = title.chars().collect();
        while chars.len() > 1 {
            chars.pop();
            let candidate: String = chars.iter().collect::<String>() + "…";
            if p.layout_no_wrap(candidate.clone(), font.clone(), text_col)
                .size()
                .x
                <= avail_text_w
            {
                display = candidate;
                break;
            }
        }
        true
    } else {
        false
    };
    let clipped = p.with_clip_rect(rect);
    clipped.text(
        Pos2::new(rect.min.x + 8.0, rect.center().y - 1.0),
        Align2::LEFT_CENTER,
        display,
        font,
        text_col,
    );
    p.line_segment(
        [
            Pos2::new(rect.min.x, rect.max.y - 1.0),
            Pos2::new(rect.max.x, rect.max.y - 1.0),
        ],
        Stroke::new(1.0, accent.gamma_multiply(0.45)),
    );
    if truncated {
        resp.on_hover_text(title);
    }
    ui.add_space(3.0);
}

/// Beveled dark-slate menu button with crisp 1px border and a subtle
/// 2px cyberpunk neon left accent bar.
pub fn rw_menu_button(ui: &mut Ui, label: &str, accent: Color32, min_size: Vec2) -> Response {
    let muted = accent == RW_BORDER_SLATE;
    let fill = if muted {
        Color32::from_rgba_unmultiplied(0x10, 0x17, 0x21, 236)
    } else {
        RW_PANEL_ELEVATED
    };
    let border = if muted {
        RW_BORDER_SLATE
    } else {
        Color32::from_rgba_unmultiplied(
            accent.r() / 3 + 32,
            accent.g() / 3 + 46,
            accent.b() / 3 + 62,
            225,
        )
    };
    let text_col = if muted {
        Color32::from_rgb(0xB4, 0xC4, 0xD6)
    } else {
        Color32::from_rgb(0xEC, 0xF4, 0xFC)
    };
    let btn = egui::Button::new(RichText::new(label).strong().size(12.5).color(text_col))
        .fill(fill)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(2))
        .min_size(min_size);
    let enabled = ui.is_enabled();
    let resp = ui.add(btn);
    if !muted || (enabled && resp.hovered()) {
        let base_col = if enabled && resp.hovered() {
            if muted { RW_ACCENT_CYAN } else { accent }
        } else {
            accent.gamma_multiply(0.85)
        };
        let bar_col = if enabled {
            base_col
        } else {
            base_col.gamma_multiply(0.32)
        };
        // Subtle 2px cyberpunk neon left accent bar
        ui.painter().rect_filled(
            Rect::from_min_size(
                Pos2::new(resp.rect.min.x + 1.0, resp.rect.min.y + 2.0),
                Vec2::new(2.0, (resp.rect.height() - 4.0).max(2.0)),
            ),
            CornerRadius::ZERO,
            bar_col,
        );
    }
    if enabled && resp.has_focus() {
        ui.painter().rect_stroke(
            resp.rect.expand(1.0),
            CornerRadius::same(2),
            Stroke::new(2.0, RW_ACCENT_CYAN),
            StrokeKind::Outside,
        );
    }
    resp
}

/// Tab button with a subtle 2px cyberpunk neon top bar when active.
pub fn rw_tab_button(
    ui: &mut Ui,
    label: &str,
    active: bool,
    accent: Color32,
    min_size: Vec2,
) -> Response {
    let fill = if active {
        Color32::from_rgba_unmultiplied(
            accent.r() / 6 + 18,
            accent.g() / 6 + 26,
            accent.b() / 6 + 38,
            245,
        )
    } else {
        Color32::from_rgba_unmultiplied(0x0F, 0x16, 0x20, 232)
    };
    let border = if active {
        accent.gamma_multiply(0.85)
    } else {
        RW_BORDER_SLATE
    };
    let text_col = if active {
        Color32::WHITE
    } else {
        Color32::from_rgb(0xA6, 0xB8, 0xCC)
    };
    let btn = egui::Button::new(RichText::new(label).strong().size(12.5).color(text_col))
        .fill(fill)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(2))
        .min_size(min_size);
    let enabled = ui.is_enabled();
    let resp = ui.add(btn);
    if active || (enabled && resp.hovered()) {
        let base_col = if active {
            accent
        } else {
            accent.gamma_multiply(0.55)
        };
        let bar_col = if enabled {
            base_col
        } else {
            base_col.gamma_multiply(0.32)
        };
        ui.painter().rect_filled(
            Rect::from_min_size(
                Pos2::new(resp.rect.min.x + 1.0, resp.rect.min.y + 1.0),
                Vec2::new((resp.rect.width() - 2.0).max(2.0), 2.0),
            ),
            CornerRadius::ZERO,
            bar_col,
        );
    }
    if enabled && resp.has_focus() {
        ui.painter().rect_stroke(
            resp.rect.expand(1.0),
            CornerRadius::same(2),
            Stroke::new(2.0, RW_ACCENT_CYAN),
            StrokeKind::Outside,
        );
    }
    resp
}

/// Renders a crisp slate button with subtle cyberpunk left accent bar.
pub fn neon_button(ui: &mut Ui, label: &str, accent: Color32, min_size: Vec2) -> Response {
    rw_menu_button(ui, label, accent, min_size)
}

/// Renders a compact gunmetal pill badge (used for NAT, Mods, AI status, mod state).
pub fn neon_badge(ui: &mut Ui, text: &str, accent: Color32) {
    let bg = Color32::from_rgba_unmultiplied(
        accent.r() / 8 + 12,
        accent.g() / 8 + 16,
        accent.b() / 8 + 24,
        232,
    );
    Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, accent.gamma_multiply(0.75)))
        .corner_radius(CornerRadius::same(2))
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).strong().size(11.0).color(accent));
        });
}

/// Renders a segmented progress bar (HP, shield, production, timeline).
pub fn tactical_progress_bar(ui: &mut Ui, frac: f32, accent: Color32, height: f32, label: &str) {
    let desired = Vec2::new(ui.available_width().max(60.0), height.max(12.0));
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let p = ui.painter();
    p.rect_filled(
        rect,
        CornerRadius::same(1),
        rgba8_to_color32(CYBERPUNK_HUD.minimap_bg),
    );
    let clamped = frac.clamp(0.0, 1.0);
    let fill_rect = Rect::from_min_size(rect.min, Vec2::new(rect.width() * clamped, rect.height()));
    p.rect_filled(
        fill_rect,
        CornerRadius::same(1),
        accent.gamma_multiply(0.85),
    );
    p.rect_stroke(
        rect,
        CornerRadius::same(1),
        Stroke::new(1.0, accent.gamma_multiply(0.7)),
        StrokeKind::Inside,
    );
    if !label.is_empty() {
        p.text(
            rect.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::monospace(10.5),
            rgba8_to_color32(CYBERPUNK_HUD.text_primary),
        );
    }
}

/// Returns health bar color token based on remaining HP fraction.
#[must_use]
pub fn health_bar_color(hp_frac: f32) -> Color32 {
    if hp_frac > 0.60 {
        rgba8_to_color32(CYBERPUNK_HUD.health_high)
    } else if hp_frac >= 0.25 {
        rgba8_to_color32(CYBERPUNK_HUD.health_mid)
    } else {
        rgba8_to_color32(CYBERPUNK_HUD.health_low)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rw_types::{MatchConfig, PlayerControl, PlayerId, PlayerSlot, TeamId};

    #[test]
    fn w17_theme_color_helpers_biome_labels_and_health_thresholds() {
        // 1. `team_color32` wraps safely across all 10 team palette entries and matches `team_rgb`
        let pal_len = CYBERPUNK_HUD.team_palette.len();
        assert_eq!(pal_len, 10);
        for idx in 0..20_usize {
            let c = team_color32(idx);
            let rgb = team_rgb(u8::try_from(idx).unwrap_or(0));
            assert_eq!([c.r(), c.g(), c.b()], rgb);
            assert_eq!(c, team_color32(idx % pal_len));
        }

        // 2. `team_color_index_in_config` & `team_color32_for_config` honor PlayerSlot::color_index
        let mut cfg = MatchConfig::default_skirmish(7, "dual_ridge");
        cfg.players = vec![
            PlayerSlot {
                id: PlayerId(0),
                team: TeamId(0),
                name: String::from("Alpha"),
                control: PlayerControl::Human,
                color_index: 7,
            },
            PlayerSlot {
                id: PlayerId(1),
                team: TeamId(1),
                name: String::from("Bravo"),
                control: PlayerControl::Ai,
                color_index: 4,
            },
        ];
        assert_eq!(team_color_index_in_config(&cfg, TeamId(0)), 7);
        assert_eq!(team_color_index_in_config(&cfg, TeamId(1)), 4);
        assert_eq!(team_color_index_in_config(&cfg, TeamId(5)), 5);
        assert_eq!(team_color32_for_config(&cfg, TeamId(0)), team_color32(7));
        assert_eq!(team_color32_for_config(&cfg, TeamId(1)), team_color32(4));

        // 3. `biome_accent_color` & `biome_label` cover all 6 cyberpunk biomes cleanly
        let biomes = [
            (BiomeKind::NeonRidge, "Neon Ridge"),
            (BiomeKind::AshDesert, "Ash Desert"),
            (BiomeKind::SlagCaldera, "Slag Caldera"),
            (BiomeKind::AcidWetlands, "Acid Wetlands"),
            (BiomeKind::DarkArchipelago, "Dark Archipelago"),
            (BiomeKind::ToxicHighlands, "Toxic Highlands"),
        ];
        for (biome, expected_label) in biomes {
            assert_eq!(biome_label(biome), expected_label);
            let expected_col = rgba8_to_color32(biome.palette().hazard_accent);
            assert_eq!(biome_accent_color(biome), expected_col);
        }

        // 4. `health_bar_color` threshold boundaries (> 0.60 high, 0.25..=0.60 mid, < 0.25 low)
        let high = rgba8_to_color32(CYBERPUNK_HUD.health_high);
        let mid = rgba8_to_color32(CYBERPUNK_HUD.health_mid);
        let low = rgba8_to_color32(CYBERPUNK_HUD.health_low);
        assert_eq!(health_bar_color(1.0), high);
        assert_eq!(health_bar_color(0.61), high);
        assert_eq!(health_bar_color(0.60), mid);
        assert_eq!(health_bar_color(0.25), mid);
        assert_eq!(health_bar_color(0.249), low);
        assert_eq!(health_bar_color(0.0), low);

        // 5. `rgba8_with_alpha` preserves RGB and overrides alpha
        let c = rgba8_with_alpha(CYBERPUNK_HUD.accent_cyan, 96);
        assert_eq!(c.a(), 96);
        let expected_rgb = rgba8_to_color32(CYBERPUNK_HUD.accent_cyan);
        assert_eq!(
            c,
            Color32::from_rgba_unmultiplied(
                expected_rgb.r(),
                expected_rgb.g(),
                expected_rgb.b(),
                96
            )
        );
    }

    #[test]
    fn w17_theme_apply_and_widgets_render_without_panic() {
        let ctx = egui::Context::default();
        apply_cyberpunk_theme(&ctx);
        assert_eq!(ctx.theme(), egui::Theme::Dark);
        let dark_style = ctx.style_of(egui::Theme::Dark);
        assert_eq!(dark_style.visuals.panel_fill, RW_PANEL_BG);

        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            egui::CentralPanel::default()
                .frame(rw_menu_panel_frame(RW_ACCENT_CYAN))
                .show(ui, |ui| {
                    section_header(ui, "Test Section", RW_ACCENT_CYAN);
                    let _ =
                        rw_menu_button(ui, "Primary", RW_ACCENT_EMERALD, Vec2::new(100.0, 24.0));
                    let _ = rw_menu_button(ui, "Muted", RW_BORDER_SLATE, Vec2::new(100.0, 24.0));
                    let _ = rw_tab_button(
                        ui,
                        "Active Tab",
                        true,
                        RW_ACCENT_CYAN,
                        Vec2::new(90.0, 24.0),
                    );
                    let _ = rw_tab_button(
                        ui,
                        "Idle Tab",
                        false,
                        RW_ACCENT_AMBER,
                        Vec2::new(90.0, 24.0),
                    );
                    let _ = neon_button(ui, "Neon", RW_ACCENT_AMBER, Vec2::new(90.0, 24.0));
                    neon_badge(ui, "Status", RW_ACCENT_CYAN);
                    tactical_progress_bar(ui, 0.72, RW_ACCENT_EMERALD, 14.0, "72%");
                    hud_panel_frame(RW_BORDER_SLATE).show(ui, |ui| {
                        ui.label("Panel");
                    });
                    elevated_card_frame(RW_ACCENT_AMBER).show(ui, |ui| {
                        let rect = ui.max_rect();
                        draw_corner_brackets(ui.painter(), rect, RW_ACCENT_CYAN, 6.0, 1.2);
                        draw_scanlines(ui.painter(), rect, 4.0);
                        draw_outlined_text(
                            ui.painter(),
                            rect.center(),
                            Align2::CENTER_CENTER,
                            "HP 100%",
                            FontId::monospace(10.0),
                            Color32::WHITE,
                        );
                    });
                });
        });
        out.textures_delta.clear();
    }
}
