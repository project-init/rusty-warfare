//! HUD-only portrait art. The default atlas is also used without a loaded registry.

use rw_types::{StrategicIcon, UnitProto};

/// Mirrors core tech profiles, including the advanced branches of tier-one turrets.
/// The bridge tests check this table against all core profiles without a sim dependency here.
pub(super) fn core_emblem(slug: &str) -> &'static str {
    match slug {
        "flying_mech" | "laboratory" | "mega_tank" | "tank_destroyer" | "supply_depot"
        | "supply_depot_t2" | "wall_v" => "SBX",
        "bug_melee_t31"
        | "experimental_tank"
        | "shielded_hovertank"
        | "experimental_spider"
        | "modular_spider"
        | "support_hovertank"
        | "fire_bee"
        | "flying_fortress"
        | "nautilus"
        | "carrier" => "EXP",
        "aa_turret_t3"
        | "turret_t3"
        | "anti_nuke_defense"
        | "nuke_launcher"
        | "artillery_turret_t2"
        | "lightning_turret_t2"
        | "experimental_factory"
        | "extractor_overclocked"
        | "extractor_reinforced"
        | "extractor_t3"
        | "fabricator_t3" => "T3",
        "aa_beam_gunship"
        | "aa_missile_tank"
        | "amphibious_jet"
        | "artillery_turret_t1"
        | "bomber"
        | "combat_engineer"
        | "dropship"
        | "flak_turret"
        | "flame_mech"
        | "flame_turret"
        | "gunship"
        | "heavy_aa_ship"
        | "heavy_anti_air_mech"
        | "heavy_artillery"
        | "heavy_battleship"
        | "heavy_hovertank"
        | "heavy_interceptor"
        | "heavy_missile_ship"
        | "heavy_sub"
        | "heavy_tank"
        | "laser_tank"
        | "lightning_turret_t1"
        | "mammoth_tank"
        | "mech_engineer"
        | "minigun_mech"
        | "missile_airship"
        | "plasma_mech"
        | "plasma_tank"
        | "spy_drone"
        | "tesla_mech" => "T2",
        _ if slug.ends_with("_t2") => "T2",
        _ => "T1",
    }
}

pub(super) fn registry_emblem(unit: &UnitProto, default: &'static str) -> &'static str {
    if unit.traits.sandbox_only.unwrap_or(default == "SBX") {
        return "SBX";
    }
    if unit.visual.strategic_icon == StrategicIcon::Experimental {
        return "EXP";
    }
    match unit.traits.tech_tier {
        Some(4..) => "EXP",
        Some(3) => "T3",
        Some(2) => "T2",
        Some(_) => "T1",
        None => default,
    }
}

// 3×5 bitmap strokes, top to bottom. Keep them on whole pixels after supersampling.
fn glyph(letter: u8) -> [u8; 5] {
    match letter {
        b'T' => [7, 2, 2, 2, 2],
        b'1' => [2, 6, 2, 2, 7],
        b'2' => [7, 1, 7, 4, 7],
        b'3' => [7, 1, 7, 1, 7],
        b'E' => [7, 4, 6, 4, 7],
        b'X' => [5, 5, 2, 5, 5],
        b'P' => [7, 5, 7, 4, 4],
        b'S' => [7, 4, 7, 1, 7],
        b'B' => [6, 5, 6, 5, 6],
        _ => [0; 5],
    }
}

/// Pixel-aligned chamfers and corner marks around a recessed, scan-lined display.
/// The upper left label is part of the backing, beneath every hull and mount.
#[allow(clippy::cast_precision_loss)]
pub(super) fn backing(
    px: usize,
    py: usize,
    dim: usize,
    team: [f32; 3],
    role: [f32; 3],
    emblem: &str,
) -> Option<[f32; 3]> {
    let x = (2 * px + 1) * 24 / dim;
    let y = (2 * py + 1) * 24 / dim;
    let dx = x.min(47 - x);
    let dy = y.min(47 - y);
    let armor = [0x16_u8, 0x1B, 0x26].map(|v| f32::from(v) / 255.);
    let bevel = [0x27_u8, 0x31, 0x42].map(|v| f32::from(v) / 255.);
    if dx + dy < 4 {
        return None;
    }
    if dx == 0 || dy == 0 || dx + dy == 4 {
        return Some(if x + y < 48 { bevel } else { armor });
    }
    if x == 46 && (12..36).contains(&y) || y == 46 && (33..40).contains(&x) {
        return Some(role);
    }
    if dx + dy == 5 || (dx == 1 || dy == 1) && dx + dy < 10 {
        return Some(std::array::from_fn(|i| bevel[i] + team[i] * 0.55));
    }
    if dx == 1 || dy == 1 {
        return Some(bevel);
    }

    // Rasterize 3x5 emblem strokes directly in pixel space so non-48 sizes (e.g. 32x32)
    // never drop 1-pixel strokes, while preserving exact pixel-for-pixel layout at 48x48 / 96x96.
    if dim >= 32 {
        let scale = (dim / 48).max(1);
        let gx0 = (4 * dim / 48).max(3);
        let gy0 = (3 * dim / 48).max(2);
        let badge_w = gx0 + 4 * emblem.len() * scale;
        let badge_h = gy0 + 5 * scale;
        if py <= badge_h && px <= badge_w && px + py <= badge_w + gy0 + 3 * scale {
            if py >= gy0 && py < gy0 + 5 * scale && px >= gx0 {
                let rel_x = (px - gx0) / scale;
                let rel_y = (py - gy0) / scale;
                let col = rel_x % 4;
                if col < 3
                    && let Some(&letter) = emblem.as_bytes().get(rel_x / 4)
                    && glyph(letter)[rel_y] & (4 >> col) != 0
                {
                    return Some(role.map(|v| 0.74 + 0.26 * v));
                }
            }
            return Some(armor);
        }
    }

    let u = (px as f32 + 0.5) * 2. / dim as f32 - 1.;
    let v = (py as f32 + 0.5) * 2. / dim as f32 - 1.;
    let glow = (1. - 0.65 * (u * u + v * v)).max(0.);
    let scan = if y.is_multiple_of(3) { 0.90 } else { 1. };
    Some(std::array::from_fn(|i| {
        (armor[i] * (0.65 + glow * 0.55) + team[i] * (0.03 + glow * 0.10)) * scan
    }))
}
