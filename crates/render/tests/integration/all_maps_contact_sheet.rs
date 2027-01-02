//! High-fidelity visual verification suite for all 48
//! skirmish `.tmx` maps (`maps/*.tmx`) rendered through `rw-render`'s HD auto-tiled
//! terrain, 3D-shaded elevation/cliffs, roads, and 15-archetype landmark prop renderer.
//!
//! Produces 6 crisp verification PNGs:
//! 1. `hd_maps_sheet_01_of_2.png` — All maps 01–25 (2p, 3p, 4p, 6p)
//! 2. `hd_maps_sheet_02_of_2.png` — All maps 26–48 (8p, 10p) + legend
//! 3. `hd_closeup_01_grassland_bridge.png` (1280×720) — *River Crossing (6p)*
//! 4. `hd_closeup_02_ocean_beach.png` (1280×720) — *Big Island Atoll (2p)*
//! 5. `hd_closeup_03_volcano_lava.png` (1280×720) — *Fire Bridge Span (2p)*
//! 6. `hd_closeup_04_snow_alpine.png` (1280×720) — *Two Cold Sides (2p)*

#![forbid(unsafe_code)]
#![allow(clippy::cast_precision_loss)]

use std::collections::{BTreeSet, HashMap};
use std::f32::consts::PI;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use rw_render::{
    Camera2D, ChassisShape, ExplosionKind, MuzzleFlashStyle, RenderBeam, RenderExplosion,
    RenderMapProp, RenderPropKind, RenderQuality, RenderShield, RenderSnapshot, RenderTurret,
    RenderUnit, RenderWaterWake, render_snapshot_software, render_snapshot_to_png_with_unit_names,
    write_rgba_png,
};
use rw_types::{
    BiomeKind, CYBERPUNK_HUD, MoveDomain, PERF_BUDGETS, Rgba8, StrategicIcon, TeamId, TerrainKind,
    Tick, TrailStyle, UnitId, WeaponVisualStyle,
};

const GRID_COLS: u32 = 5;
const GRID_ROWS: u32 = 5;
const MAP_VP_W: u32 = 360;
const MAP_VP_H: u32 = 360;
const CELL_PAD: u32 = 10;
const CELL_HEADER_H: u32 = 22;
const CELL_FOOTER_H: u32 = 20;
const CELL_W: u32 = MAP_VP_W + CELL_PAD * 2;
const CELL_H: u32 = MAP_VP_H + CELL_HEADER_H + CELL_FOOTER_H + CELL_PAD * 2;
const SHEET_GAP: u32 = 10;
const SHEET_MARGIN: u32 = 16;
const BANNER_H: u32 = 44;
const SHEET_W: u32 = SHEET_MARGIN * 2 + GRID_COLS * CELL_W + (GRID_COLS - 1) * SHEET_GAP;
const SHEET_H: u32 = SHEET_MARGIN * 2 + BANNER_H + GRID_ROWS * CELL_H + (GRID_ROWS - 1) * SHEET_GAP;

const CLOSEUP_W: u32 = 1280;
const CLOSEUP_H: u32 = 720;

#[derive(Clone, Debug)]
struct ParsedSpawn {
    team: u8,
    x_tiles: f32,
    y_tiles: f32,
}

#[derive(Clone, Debug)]
struct ParsedPool {
    tier: String,
    x_tiles: f32,
    y_tiles: f32,
}

#[derive(Clone, Debug)]
struct ParsedTmxMap {
    id: String,
    name: String,
    biome: BiomeKind,
    max_players: u8,
    width: u32,
    height: u32,
    terrain: Vec<TerrainKind>,
    elevation: Vec<u8>,
    road_mask: Vec<u8>,
    visual_material: Vec<u8>,
    props: Vec<RenderMapProp>,
    trees: Vec<rw_render::RenderTree>,
    spawns: Vec<ParsedSpawn>,
    pools: Vec<ParsedPool>,
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn output_dir() -> crate::TestTempDir {
    crate::TestTempDir::from_env_or_temp("RW_MAPS_SHEET_OUT_DIR", "rw_maps_sheet")
}

fn parse_roster_ids(path: &Path) -> Result<Vec<String>, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let mut in_map = false;
    let mut ids = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line == "[[maps]]" {
            in_map = true;
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_map = false;
            continue;
        }
        if in_map && let Some(rest) = line.strip_prefix("id =") {
            let trimmed = rest.trim();
            if let Some(id) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
                ids.push(id.to_owned());
                in_map = false;
            }
        }
    }
    Ok(ids)
}

fn extract_xml_attr<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    let needle = format!("{attr}=\"");
    let start = tag.find(&needle)? + needle.len();
    let tail = &tag[start..];
    let end = tail.find('"')?;
    Some(&tail[..end])
}

fn parse_biome(raw: &str) -> Result<BiomeKind, String> {
    match raw {
        "NeonRidge" => Ok(BiomeKind::NeonRidge),
        "AshDesert" => Ok(BiomeKind::AshDesert),
        "SlagCaldera" => Ok(BiomeKind::SlagCaldera),
        "AcidWetlands" => Ok(BiomeKind::AcidWetlands),
        "DarkArchipelago" => Ok(BiomeKind::DarkArchipelago),
        "ToxicHighlands" => Ok(BiomeKind::ToxicHighlands),
        other => Err(format!("unknown biome '{other}'")),
    }
}

fn gid_to_terrain(gid: u32) -> Result<TerrainKind, String> {
    match gid & 0x1FFF_FFFF {
        1 => Ok(TerrainKind::IndustrialFloor),
        2 => Ok(TerrainKind::AshSand),
        3 => Ok(TerrainKind::DeepWater),
        4 => Ok(TerrainKind::ShallowWater),
        5 => Ok(TerrainKind::MegastructureCliff),
        6 => Ok(TerrainKind::MoltenSlag),
        7 => Ok(TerrainKind::AcidSwamp),
        8 => Ok(TerrainKind::Bridge),
        9 => Ok(TerrainKind::ResourceNode),
        other => Err(format!("unknown terrain GID {other}")),
    }
}

fn parse_prop_kind(raw: &str) -> Option<RenderPropKind> {
    let norm: String = raw
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    match norm.as_str() {
        "pinetree" | "pine" => Some(RenderPropKind::PineTree),
        "broadleaftree" | "broadleaf" | "tree" => Some(RenderPropKind::BroadleafTree),
        "palmtree" | "palm" => Some(RenderPropKind::PalmTree),
        "deadtree" | "charredtree" => Some(RenderPropKind::DeadTree),
        "boulder" | "rock" => Some(RenderPropKind::Boulder),
        "rockoutcrop" | "outcrop" => Some(RenderPropKind::RockOutcrop),
        "mountainpeak" | "mountain" | "peak" => Some(RenderPropKind::MountainPeak),
        "crater" => Some(RenderPropKind::Crater),
        "ruinwall" | "ruin" | "ruins" => Some(RenderPropKind::RuinWall),
        "concretebunker" | "bunker" => Some(RenderPropKind::ConcreteBunker),
        "bridgepiling" | "piling" => Some(RenderPropKind::BridgePiling),
        "marshreeds" | "reeds" => Some(RenderPropKind::MarshReeds),
        "icespire" => Some(RenderPropKind::IceSpire),
        "lavavent" | "fumarole" => Some(RenderPropKind::LavaVent),
        "snowdrift" => Some(RenderPropKind::SnowDrift),
        _ => None,
    }
}

fn extract_layer_csv<'a>(xml: &'a str, layer_name: &str) -> Option<&'a str> {
    let marker = format!("name=\"{layer_name}\"");
    let l_start = xml.find(&marker)?;
    let tail = &xml[l_start..];
    let data_marker = "<data encoding=\"csv\">";
    let d_rel = tail.find(data_marker)? + data_marker.len();
    let d_tail = &tail[d_rel..];
    let d_end = d_tail.find("</data>")?;
    Some(&d_tail[..d_end])
}

fn parse_u8_layer(
    csv: &str,
    expected_len: usize,
    layer_name: &str,
    max_val: u8,
    path: &Path,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(expected_len);
    for token in csv.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
        if token.is_empty() {
            continue;
        }
        let val: u8 = token
            .parse()
            .map_err(|e| format!("{}: bad {layer_name} value '{token}': {e}", path.display()))?;
        out.push(val.min(max_val));
    }
    if out.len() != expected_len {
        return Err(format!(
            "{}: {layer_name} len {} != {expected_len}",
            path.display(),
            out.len()
        ));
    }
    Ok(out)
}

#[allow(clippy::too_many_lines)]
fn parse_tmx_file(path: &Path) -> Result<ParsedTmxMap, String> {
    let xml =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let map_start = xml
        .find("<map ")
        .ok_or_else(|| format!("{}: missing <map>", path.display()))?;
    let map_end = xml[map_start..]
        .find('>')
        .ok_or_else(|| format!("{}: unterminated <map>", path.display()))?
        + map_start;
    let map_tag = &xml[map_start..=map_end];

    let width: u32 = extract_xml_attr(map_tag, "width")
        .ok_or_else(|| format!("{}: missing width", path.display()))?
        .parse()
        .map_err(|e| format!("{}: bad width: {e}", path.display()))?;
    let height: u32 = extract_xml_attr(map_tag, "height")
        .ok_or_else(|| format!("{}: missing height", path.display()))?
        .parse()
        .map_err(|e| format!("{}: bad height: {e}", path.display()))?;
    let tile_w: f32 = extract_xml_attr(map_tag, "tilewidth")
        .unwrap_or("20")
        .parse()
        .map_err(|e| format!("{}: bad tilewidth: {e}", path.display()))?;
    let tile_h: f32 = extract_xml_attr(map_tag, "tileheight")
        .unwrap_or("20")
        .parse()
        .map_err(|e| format!("{}: bad tileheight: {e}", path.display()))?;

    let mut id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_owned();
    let mut name = id.clone();
    let mut biome = BiomeKind::NeonRidge;
    let mut max_players: u8 = 2;

    if let Some(p_start) = xml.find("<properties>")
        && let Some(p_end_rel) = xml[p_start..].find("</properties>")
    {
        let props_block = &xml[p_start..p_start + p_end_rel];
        for line in props_block.lines() {
            if line.contains("<property ")
                && let (Some(k), Some(v)) = (
                    extract_xml_attr(line, "name"),
                    extract_xml_attr(line, "value"),
                )
            {
                match k {
                    "id" => v.clone_into(&mut id),
                    "name" => v.clone_into(&mut name),
                    "biome" => biome = parse_biome(v)?,
                    "max_players" => {
                        max_players = v
                            .parse()
                            .map_err(|e| format!("{}: bad max_players: {e}", path.display()))?;
                    }
                    _ => {}
                }
            }
        }
    }

    let expected_len = (width * height) as usize;
    let terrain_csv = extract_layer_csv(&xml, "terrain")
        .ok_or_else(|| format!("{}: missing terrain csv layer", path.display()))?;
    let mut terrain = Vec::with_capacity(expected_len);
    for token in terrain_csv.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
        if token.is_empty() {
            continue;
        }
        let gid: u32 = token
            .parse()
            .map_err(|e| format!("{}: bad GID '{token}': {e}", path.display()))?;
        terrain.push(gid_to_terrain(gid)?);
    }
    if terrain.len() != expected_len {
        return Err(format!(
            "{}: terrain len {} != {}x{}",
            path.display(),
            terrain.len(),
            width,
            height
        ));
    }

    let elevation = if let Some(csv) = extract_layer_csv(&xml, "elevation") {
        parse_u8_layer(csv, expected_len, "elevation", 5, path)?
    } else {
        Vec::new()
    };
    let road_mask = if let Some(csv) = extract_layer_csv(&xml, "roads") {
        parse_u8_layer(csv, expected_len, "roads", 2, path)?
    } else {
        Vec::new()
    };
    let visual_material = if let Some(csv) = extract_layer_csv(&xml, "visual_material") {
        parse_u8_layer(csv, expected_len, "visual_material", 15, path)?
    } else {
        Vec::new()
    };

    let spawns = parse_spawns(&xml, tile_w, tile_h)?;
    let pools = parse_pools(&xml, tile_w, tile_h)?;
    let props = parse_landmarks(&xml, tile_w, tile_h)?;
    let trees = parse_trees(&xml, tile_w, tile_h)?;

    Ok(ParsedTmxMap {
        id,
        name,
        biome,
        max_players,
        width,
        height,
        terrain,
        elevation,
        road_mask,
        visual_material,
        props,
        trees,
        spawns,
        pools,
    })
}

fn parse_trees(xml: &str, tile_w: f32, tile_h: f32) -> Result<Vec<rw_render::RenderTree>, String> {
    let Some(og_start) = xml.find("name=\"trees\"") else {
        return Ok(Vec::new());
    };
    let og_end = xml[og_start..]
        .find("</objectgroup>")
        .ok_or_else(|| String::from("unterminated trees objectgroup"))?
        + og_start;
    let block = &xml[og_start..og_end];
    let mut out = Vec::new();
    let mut cur_pos: Option<[f32; 2]> = None;
    let mut cur_type: u8 = 1;
    let mut cur_sub: u8 = 0;

    for line in block.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("<object ") {
            let px: f32 = extract_xml_attr(trimmed, "x")
                .unwrap_or("0")
                .parse()
                .unwrap_or(0.0);
            let py: f32 = extract_xml_attr(trimmed, "y")
                .unwrap_or("0")
                .parse()
                .unwrap_or(0.0);
            let obj_w: f32 = extract_xml_attr(trimmed, "width")
                .unwrap_or("0")
                .parse()
                .unwrap_or(0.0);
            let obj_h: f32 = extract_xml_attr(trimmed, "height")
                .unwrap_or("0")
                .parse()
                .unwrap_or(0.0);
            cur_pos = Some([(px + obj_w * 0.5) / tile_w, (py + obj_h * 0.5) / tile_h]);
            cur_type = 1;
            cur_sub = 0;
            if trimmed.ends_with("/>")
                && let Some(pos) = cur_pos.take()
            {
                out.push(rw_render::RenderTree {
                    pos,
                    tree_type: cur_type,
                    sub_type: cur_sub,
                    felled: false,
                    fall_angle_rad: 0.0,
                });
            }
        } else if trimmed.starts_with("<property ") {
            if extract_xml_attr(trimmed, "name") == Some("tree_type")
                && let Some(val) = extract_xml_attr(trimmed, "value")
            {
                cur_type = val.parse().unwrap_or(1);
            } else if extract_xml_attr(trimmed, "name") == Some("sub_type")
                && let Some(val) = extract_xml_attr(trimmed, "value")
            {
                cur_sub = val.parse().unwrap_or(0);
            }
        } else if trimmed == "</object>"
            && let Some(pos) = cur_pos.take()
        {
            out.push(rw_render::RenderTree {
                pos,
                tree_type: cur_type,
                sub_type: cur_sub,
                felled: false,
                fall_angle_rad: 0.0,
            });
        }
    }
    Ok(out)
}

fn parse_spawns(xml: &str, tile_w: f32, tile_h: f32) -> Result<Vec<ParsedSpawn>, String> {
    let Some(og_start) = xml.find("name=\"spawns\"") else {
        return Ok(Vec::new());
    };
    let og_end = xml[og_start..]
        .find("</objectgroup>")
        .ok_or_else(|| String::from("unterminated spawns objectgroup"))?
        + og_start;
    let block = &xml[og_start..og_end];
    let mut out = Vec::new();
    let mut cur_x: Option<f32> = None;
    let mut cur_y: Option<f32> = None;
    let mut cur_team: u8 = 1;

    for line in block.lines() {
        let t = line.trim();
        if t.starts_with("<object ") {
            let x: f32 = extract_xml_attr(t, "x")
                .unwrap_or("0")
                .parse()
                .map_err(|e| format!("bad spawn x: {e}"))?;
            let y: f32 = extract_xml_attr(t, "y")
                .unwrap_or("0")
                .parse()
                .map_err(|e| format!("bad spawn y: {e}"))?;
            cur_x = Some(x / tile_w);
            cur_y = Some(y / tile_h);
            cur_team = 1;
            if t.ends_with("/>")
                && let (Some(cx), Some(cy)) = (cur_x.take(), cur_y.take())
            {
                out.push(ParsedSpawn {
                    team: cur_team,
                    x_tiles: cx,
                    y_tiles: cy,
                });
            }
        } else if t.starts_with("<property ")
            && extract_xml_attr(t, "name") == Some("team")
            && let Some(v) = extract_xml_attr(t, "value")
        {
            cur_team = v.parse().unwrap_or(1);
        } else if t == "</object>"
            && let (Some(cx), Some(cy)) = (cur_x.take(), cur_y.take())
        {
            out.push(ParsedSpawn {
                team: cur_team,
                x_tiles: cx,
                y_tiles: cy,
            });
        }
    }
    Ok(out)
}

fn parse_pools(xml: &str, tile_w: f32, tile_h: f32) -> Result<Vec<ParsedPool>, String> {
    let Some(og_start) = xml.find("name=\"resources\"") else {
        return Ok(Vec::new());
    };
    let og_end = xml[og_start..]
        .find("</objectgroup>")
        .ok_or_else(|| String::from("unterminated resources objectgroup"))?
        + og_start;
    let block = &xml[og_start..og_end];
    let mut out = Vec::new();
    let mut cur_x: Option<f32> = None;
    let mut cur_y: Option<f32> = None;
    let mut cur_tier = String::from("natural");

    for line in block.lines() {
        let t = line.trim();
        if t.starts_with("<object ") {
            let x: f32 = extract_xml_attr(t, "x")
                .unwrap_or("0")
                .parse()
                .map_err(|e| format!("bad pool x: {e}"))?;
            let y: f32 = extract_xml_attr(t, "y")
                .unwrap_or("0")
                .parse()
                .map_err(|e| format!("bad pool y: {e}"))?;
            cur_x = Some(x / tile_w);
            cur_y = Some(y / tile_h);
            cur_tier = String::from("natural");
            if t.ends_with("/>")
                && let (Some(cx), Some(cy)) = (cur_x.take(), cur_y.take())
            {
                out.push(ParsedPool {
                    tier: cur_tier.clone(),
                    x_tiles: cx,
                    y_tiles: cy,
                });
            }
        } else if t.starts_with("<property ")
            && extract_xml_attr(t, "name") == Some("tier")
            && let Some(v) = extract_xml_attr(t, "value")
        {
            v.clone_into(&mut cur_tier);
        } else if t == "</object>"
            && let (Some(cx), Some(cy)) = (cur_x.take(), cur_y.take())
        {
            out.push(ParsedPool {
                tier: cur_tier.clone(),
                x_tiles: cx,
                y_tiles: cy,
            });
        }
    }
    Ok(out)
}

fn parse_landmarks(xml: &str, tile_w: f32, tile_h: f32) -> Result<Vec<RenderMapProp>, String> {
    let Some(og_start) = xml.find("name=\"landmarks\"") else {
        return Ok(Vec::new());
    };
    let og_end = xml[og_start..]
        .find("</objectgroup>")
        .ok_or_else(|| String::from("unterminated landmarks objectgroup"))?
        + og_start;
    let block = &xml[og_start..og_end];
    let mut out = Vec::new();

    for line in block.lines() {
        let t = line.trim();
        if !t.starts_with("<object ") {
            continue;
        }
        let x: f32 = extract_xml_attr(t, "x")
            .unwrap_or("0")
            .parse()
            .map_err(|e| format!("bad landmark x: {e}"))?;
        let y: f32 = extract_xml_attr(t, "y")
            .unwrap_or("0")
            .parse()
            .map_err(|e| format!("bad landmark y: {e}"))?;
        let kind_raw = extract_xml_attr(t, "type")
            .or_else(|| extract_xml_attr(t, "name"))
            .unwrap_or("pine_tree");
        let kind = parse_prop_kind(kind_raw)
            .ok_or_else(|| format!("unknown landmark kind '{kind_raw}'"))?;

        let mut scale_pct: f32 = 100.0;
        let mut variant: u8 = 0;
        let mut cursor = t;
        while let Some(pos) = cursor.find("<property ") {
            let sub = &cursor[pos..];
            let end = sub.find("/>").map_or(sub.len(), |e| e + 2);
            let ptag = &sub[..end];
            if let (Some(k), Some(v)) = (
                extract_xml_attr(ptag, "name"),
                extract_xml_attr(ptag, "value"),
            ) {
                match k {
                    "scale_pct" => {
                        scale_pct = v.parse::<f32>().unwrap_or(100.0).clamp(40.0, 250.0);
                    }
                    "variant" => {
                        variant = v.parse::<u8>().unwrap_or(0);
                    }
                    _ => {}
                }
            }
            cursor = &sub[end..];
        }

        out.push(RenderMapProp {
            pos: [x / tile_w, y / tile_h],
            kind,
            scale: scale_pct / 100.0,
            variant,
        });
    }
    Ok(out)
}

fn biome_label(biome: BiomeKind) -> (&'static str, [u8; 4]) {
    match biome {
        BiomeKind::NeonRidge => ("GRASSLAND", [105, 198, 92, 255]),
        BiomeKind::DarkArchipelago => ("ISLANDS", [72, 198, 232, 255]),
        BiomeKind::SlagCaldera => ("VOLCANIC", [248, 128, 56, 255]),
        BiomeKind::ToxicHighlands => ("SNOW/ICE", [198, 228, 248, 255]),
        BiomeKind::AshDesert => ("DESERT", [236, 196, 114, 255]),
        BiomeKind::AcidWetlands => ("WETLANDS", [148, 194, 112, 255]),
    }
}

fn team_color(team: u8) -> [u8; 4] {
    match team {
        1 => [40, 230, 255, 255],
        2 => [255, 76, 68, 255],
        3 => [255, 214, 64, 255],
        4 => [198, 92, 255, 255],
        5 => [76, 255, 148, 255],
        _ => [255, 154, 64, 255],
    }
}

struct Canvas {
    w: u32,
    h: u32,
    rgba: Vec<u8>,
}

impl Canvas {
    fn new(w: u32, h: u32, bg: [u8; 4]) -> Self {
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            rgba.extend_from_slice(&bg);
        }
        Self { w, h, rgba }
    }

    fn set_px(&mut self, x: i32, y: i32, col: [u8; 4]) {
        if x < 0 || y < 0 {
            return;
        }
        let Ok(ux) = u32::try_from(x) else { return };
        let Ok(uy) = u32::try_from(y) else { return };
        if ux >= self.w || uy >= self.h {
            return;
        }
        let idx = ((uy * self.w + ux) * 4) as usize;
        if col[3] == 255 {
            self.rgba[idx..idx + 4].copy_from_slice(&col);
        } else {
            let a = f32::from(col[3]) / 255.0;
            let inv = 1.0 - a;
            for (c, &channel) in col.iter().enumerate().take(3) {
                let blended = f32::from(self.rgba[idx + c]) * inv + f32::from(channel) * a;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    self.rgba[idx + c] = blended.clamp(0.0, 255.0).round() as u8;
                }
            }
            self.rgba[idx + 3] = 255;
        }
    }

    fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, col: [u8; 4]) {
        for py in y..(y + h) {
            for px in x..(x + w) {
                self.set_px(px, py, col);
            }
        }
    }

    fn stroke_rect(&mut self, x: i32, y: i32, w: i32, h: i32, col: [u8; 4]) {
        for px in x..(x + w) {
            self.set_px(px, y, col);
            self.set_px(px, y + h - 1, col);
        }
        for py in y..(y + h) {
            self.set_px(x, py, col);
            self.set_px(x + w - 1, py, col);
        }
    }

    fn fill_circle(&mut self, cx: i32, cy: i32, r: i32, col: [u8; 4]) {
        let r2 = r * r;
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r2 {
                    self.set_px(cx + dx, cy + dy, col);
                }
            }
        }
    }

    fn fill_diamond(&mut self, cx: i32, cy: i32, r: i32, col: [u8; 4]) {
        for dy in -r..=r {
            for dx in -r..=r {
                if dx.abs() + dy.abs() <= r {
                    self.set_px(cx + dx, cy + dy, col);
                }
            }
        }
    }

    fn blit_rgba(&mut self, dst_x: u32, dst_y: u32, src_w: u32, src_h: u32, src: &[u8]) {
        for sy in 0..src_h {
            let dy = dst_y + sy;
            if dy >= self.h {
                continue;
            }
            let src_row = (sy * src_w * 4) as usize;
            let dst_row = ((dy * self.w + dst_x) * 4) as usize;
            let copy_w = src_w.min(self.w.saturating_sub(dst_x)) as usize * 4;
            self.rgba[dst_row..dst_row + copy_w].copy_from_slice(&src[src_row..src_row + copy_w]);
        }
    }

    fn draw_text(&mut self, x: i32, y: i32, text: &str, scale: i32, col: [u8; 4]) {
        let mut cursor = x;
        for ch in text.chars() {
            let glyph = glyph_5x7(ch.to_ascii_uppercase());
            for (row, bits) in glyph.iter().enumerate() {
                let Ok(ry) = i32::try_from(row) else { continue };
                for bit in 0..5_i32 {
                    if (bits >> (4 - bit)) & 1 != 0 {
                        self.fill_rect(cursor + bit * scale, y + ry * scale, scale, scale, col);
                    }
                }
            }
            cursor += 6 * scale;
        }
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        _ => [0x00; 7],
    }
}

fn draw_cell_header_title(canvas: &mut Canvas, x: i32, y: i32, cell_w: i32, title: &str) {
    let max_px = cell_w - 14;
    let char_w = i32::try_from(title.len()).unwrap_or(0) * 12;
    if char_w <= max_px {
        canvas.draw_text(x + 8, y + 8, title, 2, [238, 244, 252, 255]);
    } else {
        let mut cursor = x + 7;
        for ch in title.chars() {
            let glyph = glyph_5x7(ch.to_ascii_uppercase());
            for (row_idx, bits) in glyph.iter().enumerate() {
                let Ok(ry) = i32::try_from(row_idx) else {
                    continue;
                };
                for bit in 0..5_i32 {
                    if (bits >> (4 - bit)) & 1 != 0 {
                        canvas.fill_rect(
                            cursor + bit * 2,
                            y + 8 + ry * 2,
                            2,
                            2,
                            [238, 244, 252, 255],
                        );
                    }
                }
            }
            cursor += 11;
        }
    }
}

fn rgba_luma_stddev(rgba: &[u8], w: u32, h: u32) -> f64 {
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let n = f64::from(w * h);
    for px in rgba.as_chunks::<4>().0 {
        let luma =
            0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
        sum += luma;
        sum_sq += luma * luma;
    }
    let mean = sum / n;
    (sum_sq / n - mean * mean).max(0.0).sqrt()
}

fn draw_map_markers(
    canvas: &mut Canvas,
    frame_left: i32,
    frame_top: i32,
    zoom: f32,
    map: &ParsedTmxMap,
) {
    let map_w = map.width as f32;
    let map_h = map.height as f32;
    let world_to_px = |wx: f32, wy: f32| -> (i32, i32) {
        let sx = (wx - map_w * 0.5) * zoom + (MAP_VP_W as f32) * 0.5;
        let sy = (wy - map_h * 0.5) * zoom + (MAP_VP_H as f32) * 0.5;
        #[allow(clippy::cast_possible_truncation)]
        (
            frame_left + sx.round() as i32,
            frame_top + sy.round() as i32,
        )
    };

    for pool in &map.pools {
        let (px, py) = world_to_px(pool.x_tiles + 0.5, pool.y_tiles + 0.5);
        let fill = match pool.tier.as_str() {
            "contested" => [255, 218, 56, 255],
            "expansion" => [146, 255, 86, 255],
            _ => [42, 236, 134, 255],
        };
        canvas.fill_circle(px, py, 4, [10, 14, 18, 230]);
        canvas.fill_circle(px, py, 3, fill);
        canvas.set_px(px, py, [255, 255, 255, 255]);
    }

    for spawn in &map.spawns {
        let (px, py) = world_to_px(spawn.x_tiles + 0.5, spawn.y_tiles + 0.5);
        let team_col = team_color(spawn.team);
        canvas.fill_diamond(px, py, 6, [8, 10, 14, 240]);
        canvas.fill_diamond(px, py, 5, team_col);
        canvas.fill_diamond(px, py, 2, [255, 255, 255, 255]);
    }
}

fn render_map_cell(canvas: &mut Canvas, cell_idx: u32, map_num: usize, map: &ParsedTmxMap) -> f64 {
    let col = cell_idx % GRID_COLS;
    let row = cell_idx / GRID_COLS;
    let cell_x = SHEET_MARGIN + col * (CELL_W + SHEET_GAP);
    let cell_y = SHEET_MARGIN + BANNER_H + row * (CELL_H + SHEET_GAP);

    let (biome_tag, biome_col) = biome_label(map.biome);
    let (Ok(origin_x), Ok(origin_y), Ok(box_w), Ok(box_h)) = (
        i32::try_from(cell_x),
        i32::try_from(cell_y),
        i32::try_from(CELL_W),
        i32::try_from(CELL_H),
    ) else {
        return 0.0;
    };

    canvas.fill_rect(origin_x, origin_y, box_w, box_h, [22, 26, 33, 255]);
    canvas.stroke_rect(origin_x, origin_y, box_w, box_h, [62, 74, 92, 255]);
    canvas.fill_rect(origin_x + 1, origin_y + 1, box_w - 2, 3, biome_col);

    let title = format!("#{map_num:02} {}P {}", map.max_players, map.name);
    draw_cell_header_title(canvas, origin_x, origin_y, box_w, &title);

    let map_w = map.width as f32;
    let map_h = map.height as f32;
    let zoom = ((MAP_VP_W as f32) / map_w)
        .min((MAP_VP_H as f32) / map_h)
        .max(0.25);
    let mut camera = Camera2D::new([map_w * 0.5, map_h * 0.5], zoom);
    // Keep landmark props visible even on zoomed-out 256x256 full-map overview cells.
    camera.strategic_zoom_threshold = 1.0;
    let snapshot = RenderSnapshot {
        tick: Tick(120),
        time_secs: 2.0,
        biome: map.biome,
        quality: RenderQuality::High,
        camera,
        map_width: map.width,
        map_height: map.height,
        tile_size: 1.0,
        terrain: map.terrain.clone(),
        elevation: map.elevation.clone(),
        road_mask: map.road_mask.clone(),
        visual_material: map.visual_material.clone(),
        props: map.props.clone(),
        trees: map.trees.clone(),
        ..Default::default()
    };
    let (rgba, _stats) = render_snapshot_software(&snapshot, MAP_VP_W, MAP_VP_H);

    let vp_left = cell_x + CELL_PAD;
    let vp_top = cell_y + CELL_PAD + CELL_HEADER_H;
    canvas.blit_rgba(vp_left, vp_top, MAP_VP_W, MAP_VP_H, &rgba);

    let (Ok(frame_left), Ok(frame_top), Ok(frame_w), Ok(frame_h)) = (
        i32::try_from(vp_left),
        i32::try_from(vp_top),
        i32::try_from(MAP_VP_W),
        i32::try_from(MAP_VP_H),
    ) else {
        return 0.0;
    };
    canvas.stroke_rect(
        frame_left - 1,
        frame_top - 1,
        frame_w + 2,
        frame_h + 2,
        [82, 96, 118, 255],
    );

    draw_map_markers(canvas, frame_left, frame_top, zoom, map);

    let footer = format!(
        "{} {}X{} {}R {}P",
        biome_tag,
        map.width,
        map.height,
        map.pools.len(),
        map.props.len(),
    );
    let footer_h = i32::try_from(CELL_FOOTER_H).unwrap_or(20);
    let fy = origin_y + box_h - footer_h + 4;
    canvas.draw_text(origin_x + 8, fy, &footer, 1, biome_col);
    let mut slug_label = map.id.clone();
    if slug_label.len() > 20 {
        slug_label.truncate(20);
    }
    let slug_w = i32::try_from(slug_label.len()).unwrap_or(0) * 6;
    canvas.draw_text(
        origin_x + box_w - 8 - slug_w,
        fy,
        &slug_label,
        1,
        [168, 180, 198, 255],
    );

    rgba_luma_stddev(&rgba, MAP_VP_W, MAP_VP_H)
}

fn draw_legend_cell(canvas: &mut Canvas, cell_idx: u32, total_maps: usize) {
    let col = cell_idx % GRID_COLS;
    let row = cell_idx / GRID_COLS;
    let cx = SHEET_MARGIN + col * (CELL_W + SHEET_GAP);
    let cy = SHEET_MARGIN + BANNER_H + row * (CELL_H + SHEET_GAP);
    let Ok(icx) = i32::try_from(cx) else { return };
    let Ok(icy) = i32::try_from(cy) else { return };
    let Ok(icw) = i32::try_from(CELL_W) else {
        return;
    };
    let Ok(ich) = i32::try_from(CELL_H) else {
        return;
    };

    canvas.fill_rect(icx, icy, icw, ich, [18, 22, 30, 255]);
    canvas.stroke_rect(icx, icy, icw, ich, [72, 198, 232, 255]);
    canvas.draw_text(
        icx + 14,
        icy + 18,
        "RUSTY WARFARE HD",
        2,
        [72, 228, 255, 255],
    );
    canvas.draw_text(
        icx + 14,
        icy + 44,
        &format!("{total_maps}/48 OFFICIAL MAPS"),
        2,
        [235, 242, 250, 255],
    );

    canvas.draw_text(
        icx + 14,
        icy + 80,
        "MARKER LEGEND:",
        2,
        [190, 204, 222, 255],
    );
    let mut y = icy + 108;
    for (label, col_rgba, diamond) in [
        ("TEAM 1 SPAWN", team_color(1), true),
        ("TEAM 2 SPAWN", team_color(2), true),
        ("TEAM 3+ SPAWN", team_color(3), true),
        ("NATURAL POOL", [42, 236, 134, 255], false),
        ("EXPANSION POOL", [146, 255, 86, 255], false),
        ("CONTESTED POOL", [255, 218, 56, 255], false),
    ] {
        if diamond {
            canvas.fill_diamond(icx + 24, y + 6, 6, [8, 10, 14, 255]);
            canvas.fill_diamond(icx + 24, y + 6, 5, col_rgba);
            canvas.fill_diamond(icx + 24, y + 6, 2, [255, 255, 255, 255]);
        } else {
            canvas.fill_circle(icx + 24, y + 6, 5, [8, 10, 14, 255]);
            canvas.fill_circle(icx + 24, y + 6, 4, col_rgba);
            canvas.set_px(icx + 24, y + 6, [255, 255, 255, 255]);
        }
        canvas.draw_text(icx + 40, y, label, 2, [224, 232, 242, 255]);
        y += 26;
    }

    canvas.draw_text(
        icx + 14,
        icy + 280,
        "HD AUTO-TILED TERRAIN",
        2,
        [146, 218, 132, 255],
    );
    canvas.draw_text(
        icx + 14,
        icy + 304,
        "3D CLIFFS & LANDMARKS",
        2,
        [146, 218, 132, 255],
    );
    canvas.draw_text(
        icx + 14,
        icy + 338,
        "ZERO SPIROGRAPHS | 0.5T SYM",
        1,
        [160, 174, 194, 255],
    );
    canvas.draw_text(
        icx + 14,
        icy + 354,
        "ELEV 0..5 | ROADS | 15 PROPS",
        1,
        [160, 174, 194, 255],
    );
}

fn verify_png(path: &Path, expected_w: u32, expected_h: u32) -> Result<f64, String> {
    let file = File::open(path).map_err(|e| format!("open {} failed: {e}", path.display()))?;
    let decoder = png::Decoder::new(std::io::BufReader::new(file));
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("png header {} failed: {e}", path.display()))?;
    let buf_size = reader
        .output_buffer_size()
        .ok_or_else(|| String::from("missing PNG output buffer size"))?;
    let mut buf = vec![0_u8; buf_size];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("png decode {} failed: {e}", path.display()))?;
    assert_eq!(info.width, expected_w, "PNG width mismatch");
    assert_eq!(info.height, expected_h, "PNG height mismatch");
    Ok(rgba_luma_stddev(&buf, info.width, info.height))
}

#[allow(clippy::too_many_arguments)]
fn push_unit(
    units: &mut Vec<RenderUnit>,
    names: &mut HashMap<UnitId, String>,
    id_num: u32,
    slug: &str,
    team_idx: u8,
    pos: [f32; 2],
    altitude: f32,
    heading: f32,
    radius: f32,
    chassis_shape: ChassisShape,
    domain: MoveDomain,
    turret_angle: Option<f32>,
    muzzle_style: MuzzleFlashStyle,
) {
    let uid = UnitId::new(id_num, 0);
    names.insert(uid, slug.to_owned());
    let accent =
        CYBERPUNK_HUD.team_palette[usize::from(team_idx) % CYBERPUNK_HUD.team_palette.len()];
    let (primary, secondary) = if team_idx == 0 {
        (
            Rgba8::from_rgb(0x1E, 0x26, 0x36),
            Rgba8::from_rgb(0x31, 0x3E, 0x56),
        )
    } else {
        (
            Rgba8::from_rgb(0x28, 0x1D, 0x2C),
            Rgba8::from_rgb(0x42, 0x2D, 0x4A),
        )
    };
    let turrets = turret_angle
        .map(|ang| {
            vec![RenderTurret {
                offset: [0.06, 0.0],
                angle: ang,
                barrel_length: radius * 1.15,
                barrel_width: 0.14,
                barrel_count: if chassis_shape == ChassisShape::HeavyTank {
                    2
                } else {
                    1
                },
                recoil: 0.35,
                muzzle_flash: 0.78,
                muzzle_style,
                accent_color: accent,
            }]
        })
        .unwrap_or_default();
    units.push(RenderUnit {
        id: uid,
        team: TeamId(team_idx),
        pos,
        altitude,
        heading,
        radius,
        tier: if radius >= 1.3 { 3 } else { 2 },
        domain,
        chassis_shape,
        strategic_icon: StrategicIcon::Tank,
        trail_style: TrailStyle::PlasmaExhaust,
        primary_color: primary,
        secondary_color: secondary,
        accent_color: accent,
        hp_frac: 0.88,
        shield_frac: if radius >= 1.2 { 0.80 } else { 0.0 },
        selected: team_idx == 0 && id_num <= 2,
        turrets,
        ..Default::default()
    });
}

#[allow(clippy::too_many_arguments)]
fn render_closeup_scene(
    map: &ParsedTmxMap,
    center: [f32; 2],
    zoom: f32,
    units: Vec<RenderUnit>,
    names: &HashMap<UnitId, String>,
    beams: Vec<RenderBeam>,
    shields: Vec<RenderShield>,
    explosions: Vec<RenderExplosion>,
    water_wakes: Vec<RenderWaterWake>,
    out_path: &Path,
) -> Result<(), String> {
    let snapshot = RenderSnapshot {
        tick: Tick(240),
        time_secs: 3.6,
        biome: map.biome,
        quality: RenderQuality::High,
        camera: Camera2D::new(center, zoom),
        map_width: map.width,
        map_height: map.height,
        tile_size: 1.0,
        terrain: map.terrain.clone(),
        elevation: map.elevation.clone(),
        road_mask: map.road_mask.clone(),
        visual_material: map.visual_material.clone(),
        props: map.props.clone(),
        trees: map.trees.clone(),
        units,
        beams,
        shields,
        explosions,
        water_wakes,
        ..Default::default()
    };
    let stats =
        render_snapshot_to_png_with_unit_names(&snapshot, names, CLOSEUP_W, CLOSEUP_H, out_path)
            .map_err(|e| format!("render {} failed: {e}", out_path.display()))?;
    assert!(
        stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame,
        "{}: draw_calls={} exceeded {}",
        out_path.display(),
        stats.draw_calls,
        PERF_BUDGETS.max_draw_calls_per_frame
    );
    assert!(
        stats.vram_estimate_bytes < u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024,
        "{}: vram={} exceeded 150 MB",
        out_path.display(),
        stats.vram_estimate_bytes
    );
    let stddev = verify_png(out_path, CLOSEUP_W, CLOSEUP_H)?;
    assert!(
        stddev >= 16.0,
        "{}: closeup rendered too flat (stddev={stddev:.2})",
        out_path.display()
    );
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn render_four_hd_closeups(
    by_id: &HashMap<&str, &ParsedTmxMap>,
    out_dir: &Path,
) -> Result<(), String> {
    let cyan = CYBERPUNK_HUD.team_palette[0];
    let magenta = CYBERPUNK_HUD.team_palette[1];
    let amber = Rgba8::from_rgb(255, 194, 62);

    // 1. Grassland Bridge Close-up: River Crossing (6p) centered on steel bridge, forested hills, riverbanks & resource craters
    {
        let map = *by_id
            .get("crossing_six")
            .ok_or_else(|| String::from("missing crossing_six"))?;
        let center = [76.0_f32, 84.0_f32];
        let mut units = Vec::new();
        let mut names = HashMap::new();
        push_unit(
            &mut units,
            &mut names,
            1,
            "heavy_tank",
            0,
            [68.0, 83.4],
            0.0,
            0.05,
            1.0,
            ChassisShape::HeavyTank,
            MoveDomain::Land,
            Some(0.02),
            MuzzleFlashStyle::Railgun,
        );
        push_unit(
            &mut units,
            &mut names,
            2,
            "experimental_spider",
            0,
            [64.0, 85.8],
            0.0,
            -0.08,
            1.45,
            ChassisShape::Spider,
            MoveDomain::Land,
            Some(-0.06),
            MuzzleFlashStyle::Laser,
        );
        push_unit(
            &mut units,
            &mut names,
            3,
            "laser_tank",
            0,
            [72.5, 84.6],
            0.0,
            0.0,
            0.92,
            ChassisShape::Tank,
            MoveDomain::Land,
            Some(0.0),
            MuzzleFlashStyle::Laser,
        );
        push_unit(
            &mut units,
            &mut names,
            4,
            "gunship",
            0,
            [76.5, 78.0],
            1.8,
            0.18,
            0.95,
            ChassisShape::Gunship,
            MoveDomain::Air,
            Some(0.22),
            MuzzleFlashStyle::Cannon,
        );
        push_unit(
            &mut units,
            &mut names,
            5,
            "mammoth_tank",
            1,
            [91.0, 84.0],
            0.0,
            PI,
            1.45,
            ChassisShape::Experimental,
            MoveDomain::Land,
            Some(PI + 0.04),
            MuzzleFlashStyle::Cannon,
        );
        push_unit(
            &mut units,
            &mut names,
            6,
            "heavy_tank",
            1,
            [87.5, 82.6],
            0.0,
            PI + 0.08,
            1.0,
            ChassisShape::HeavyTank,
            MoveDomain::Land,
            Some(PI - 0.05),
            MuzzleFlashStyle::Railgun,
        );
        push_unit(
            &mut units,
            &mut names,
            7,
            "artillery",
            1,
            [94.0, 86.2],
            0.0,
            PI - 0.10,
            0.95,
            ChassisShape::Artillery,
            MoveDomain::Land,
            Some(PI - 0.06),
            MuzzleFlashStyle::Artillery,
        );
        let beams = vec![
            RenderBeam {
                start: [73.4, 84.6],
                end: [89.4, 84.0],
                width: 0.24,
                style: WeaponVisualStyle::LaserBeam,
                neon_glow: cyan,
                core_color: Rgba8::from_rgb(255, 255, 255),
                intensity: 0.95,
                is_laser_defense: false,
            },
            RenderBeam {
                start: [86.6, 82.6],
                end: [69.0, 83.4],
                width: 0.24,
                style: WeaponVisualStyle::IonArc,
                neon_glow: magenta,
                core_color: Rgba8::from_rgb(255, 235, 255),
                intensity: 0.90,
                is_laser_defense: false,
            },
        ];
        let shields = vec![RenderShield {
            unit_id: None,
            pos: [91.0, 84.0],
            radius: 2.0,
            strength_frac: 0.80,
            hit_flash: 0.65,
            hit_angle: PI,
            color: CYBERPUNK_HUD.shield_cyan,
        }];
        let explosions = vec![RenderExplosion {
            pos: [83.5, 84.0],
            radius: 1.75,
            progress: 0.30,
            kind: ExplosionKind::Medium,
            primary_color: amber,
            core_color: Rgba8::from_rgb(255, 250, 224),
        }];
        render_closeup_scene(
            map,
            center,
            28.0,
            units,
            &names,
            beams,
            shields,
            explosions,
            Vec::new(),
            &out_dir.join("hd_closeup_01_grassland_bridge.png"),
        )?;
    }

    // 2. Ocean Beach Close-up: Big Island Atoll (2p) — naval fleet IN deep blue ocean, hovertanks skimming surf onto sandy palm beach!
    {
        let map = *by_id
            .get("central_atoll")
            .ok_or_else(|| String::from("missing central_atoll"))?;
        let center = [30.0_f32, 82.0_f32];
        let mut units = Vec::new();
        let mut names = HashMap::new();
        // Naval warships genuinely sailing in deep cobalt ocean (x=14..20, y=75..85)
        push_unit(
            &mut units,
            &mut names,
            11,
            "battleship",
            0,
            [16.5, 76.5],
            0.0,
            0.32,
            1.48,
            ChassisShape::NavalShip,
            MoveDomain::Naval,
            Some(0.24),
            MuzzleFlashStyle::Artillery,
        );
        push_unit(
            &mut units,
            &mut names,
            12,
            "missile_ship",
            0,
            [14.0, 83.5],
            0.0,
            0.18,
            1.12,
            ChassisShape::NavalShip,
            MoveDomain::Naval,
            Some(0.12),
            MuzzleFlashStyle::Missile,
        );
        // Hovertanks skimming shallow turquoise surf onto golden beach (x=23..28)
        push_unit(
            &mut units,
            &mut names,
            13,
            "heavy_hovertank",
            0,
            [24.0, 81.5],
            0.25,
            0.12,
            0.96,
            ChassisShape::Hovercraft,
            MoveDomain::Hover,
            Some(0.08),
            MuzzleFlashStyle::Railgun,
        );
        push_unit(
            &mut units,
            &mut names,
            14,
            "gunship",
            0,
            [27.5, 87.5],
            1.8,
            -0.22,
            0.95,
            ChassisShape::Gunship,
            MoveDomain::Air,
            Some(-0.18),
            MuzzleFlashStyle::Cannon,
        );
        // Defenders on coastal green ridge approach (x=34..39)
        push_unit(
            &mut units,
            &mut names,
            15,
            "heavy_hovertank",
            1,
            [35.5, 82.0],
            0.25,
            PI - 0.12,
            0.98,
            ChassisShape::Hovercraft,
            MoveDomain::Hover,
            Some(PI - 0.08),
            MuzzleFlashStyle::Laser,
        );
        push_unit(
            &mut units,
            &mut names,
            16,
            "heavy_tank",
            1,
            [38.0, 85.8],
            0.0,
            PI + 0.10,
            1.0,
            ChassisShape::HeavyTank,
            MoveDomain::Land,
            Some(PI + 0.05),
            MuzzleFlashStyle::Cannon,
        );
        let beams = vec![
            RenderBeam {
                start: [25.0, 81.5],
                end: [34.6, 82.0],
                width: 0.24,
                style: WeaponVisualStyle::LaserBeam,
                neon_glow: cyan,
                core_color: Rgba8::from_rgb(255, 255, 255),
                intensity: 0.94,
                is_laser_defense: false,
            },
            RenderBeam {
                start: [34.5, 82.0],
                end: [17.8, 77.0],
                width: 0.22,
                style: WeaponVisualStyle::IonArc,
                neon_glow: magenta,
                core_color: Rgba8::from_rgb(255, 235, 255),
                intensity: 0.88,
                is_laser_defense: false,
            },
        ];
        let shields = vec![RenderShield {
            unit_id: None,
            pos: [16.5, 76.5],
            radius: 2.05,
            strength_frac: 0.85,
            hit_flash: 0.55,
            hit_angle: 0.25,
            color: CYBERPUNK_HUD.shield_cyan,
        }];
        let explosions = vec![RenderExplosion {
            pos: [31.5, 81.8],
            radius: 1.65,
            progress: 0.32,
            kind: ExplosionKind::Medium,
            primary_color: amber,
            core_color: Rgba8::from_rgb(255, 250, 224),
        }];
        let wakes = vec![
            RenderWaterWake {
                pos: [15.0, 76.0],
                angle: 0.32,
                radius: 1.6,
                is_dive: false,
                progress: 0.35,
            },
            RenderWaterWake {
                pos: [12.8, 83.2],
                angle: 0.18,
                radius: 1.2,
                is_dive: false,
                progress: 0.65,
            },
        ];
        render_closeup_scene(
            map,
            center,
            28.0,
            units,
            &names,
            beams,
            shields,
            explosions,
            wakes,
            &out_dir.join("hd_closeup_02_ocean_beach.png"),
        )?;
    }

    // 3. Volcano Lava Close-up: Fire Bridge Span (2p) centered over the monumental Fire Bridge & molten lava chasm
    {
        let map = *by_id
            .get("fire_bridge")
            .ok_or_else(|| String::from("missing fire_bridge"))?;
        let center = [56.0_f32, 60.0_f32];
        let mut units = Vec::new();
        let mut names = HashMap::new();
        push_unit(
            &mut units,
            &mut names,
            21,
            "mammoth_tank",
            0,
            [44.0, 59.6],
            0.0,
            0.04,
            1.45,
            ChassisShape::Experimental,
            MoveDomain::Land,
            Some(0.02),
            MuzzleFlashStyle::Railgun,
        );
        push_unit(
            &mut units,
            &mut names,
            22,
            "heavy_tank",
            0,
            [47.8, 61.5],
            0.0,
            -0.08,
            1.0,
            ChassisShape::HeavyTank,
            MoveDomain::Land,
            Some(-0.04),
            MuzzleFlashStyle::Cannon,
        );
        push_unit(
            &mut units,
            &mut names,
            23,
            "laser_tank",
            0,
            [49.2, 58.2],
            0.0,
            0.06,
            0.92,
            ChassisShape::Tank,
            MoveDomain::Land,
            Some(0.04),
            MuzzleFlashStyle::Laser,
        );
        push_unit(
            &mut units,
            &mut names,
            24,
            "experimental_spider",
            1,
            [66.5, 60.2],
            0.0,
            PI,
            1.48,
            ChassisShape::Spider,
            MoveDomain::Land,
            Some(PI + 0.03),
            MuzzleFlashStyle::Laser,
        );
        push_unit(
            &mut units,
            &mut names,
            25,
            "heavy_tank",
            1,
            [64.0, 58.0],
            0.0,
            PI - 0.1,
            1.0,
            ChassisShape::HeavyTank,
            MoveDomain::Land,
            Some(PI - 0.06),
            MuzzleFlashStyle::Railgun,
        );
        push_unit(
            &mut units,
            &mut names,
            26,
            "gunship",
            1,
            [62.0, 65.5],
            1.8,
            PI + 0.22,
            0.95,
            ChassisShape::Gunship,
            MoveDomain::Air,
            Some(PI + 0.18),
            MuzzleFlashStyle::Missile,
        );
        let beams = vec![
            RenderBeam {
                start: [50.0, 58.2],
                end: [65.4, 60.0],
                width: 0.25,
                style: WeaponVisualStyle::LaserBeam,
                neon_glow: cyan,
                core_color: Rgba8::from_rgb(255, 255, 255),
                intensity: 0.96,
                is_laser_defense: false,
            },
            RenderBeam {
                start: [63.2, 58.0],
                end: [48.6, 61.4],
                width: 0.24,
                style: WeaponVisualStyle::IonArc,
                neon_glow: magenta,
                core_color: Rgba8::from_rgb(255, 235, 255),
                intensity: 0.92,
                is_laser_defense: false,
            },
        ];
        let shields = vec![RenderShield {
            unit_id: None,
            pos: [66.5, 60.2],
            radius: 2.05,
            strength_frac: 0.76,
            hit_flash: 0.72,
            hit_angle: PI,
            color: CYBERPUNK_HUD.shield_cyan,
        }];
        let explosions = vec![RenderExplosion {
            pos: [59.8, 59.8],
            radius: 1.9,
            progress: 0.28,
            kind: ExplosionKind::Medium,
            primary_color: amber,
            core_color: Rgba8::from_rgb(255, 252, 224),
        }];
        render_closeup_scene(
            map,
            center,
            28.0,
            units,
            &names,
            beams,
            shields,
            explosions,
            Vec::new(),
            &out_dir.join("hd_closeup_03_volcano_lava.png"),
        )?;
    }

    // 4. Snow Alpine Close-up: Two Cold Sides (2p) showing crisp snowfields, central alpine glacier ridges with drop shadows, ice spires & snow pines
    {
        let map = *by_id
            .get("two_cold_sides")
            .ok_or_else(|| String::from("missing two_cold_sides"))?;
        assert_eq!(
            map.biome,
            BiomeKind::ToxicHighlands,
            "snow alpine close-up must use a ToxicHighlands snow/alpine map"
        );
        let center = [60.0_f32, 60.0_f32];
        let mut units = Vec::new();
        let mut names = HashMap::new();
        push_unit(
            &mut units,
            &mut names,
            31,
            "heavy_tank",
            0,
            [48.5, 59.5],
            0.0,
            0.04,
            1.0,
            ChassisShape::HeavyTank,
            MoveDomain::Land,
            Some(0.02),
            MuzzleFlashStyle::Railgun,
        );
        push_unit(
            &mut units,
            &mut names,
            32,
            "experimental_spider",
            0,
            [44.5, 62.0],
            0.0,
            -0.08,
            1.45,
            ChassisShape::Spider,
            MoveDomain::Land,
            Some(-0.04),
            MuzzleFlashStyle::Laser,
        );
        push_unit(
            &mut units,
            &mut names,
            33,
            "heavy_hovertank",
            0,
            [53.5, 56.5],
            0.25,
            0.22,
            0.96,
            ChassisShape::Hovercraft,
            MoveDomain::Hover,
            Some(0.16),
            MuzzleFlashStyle::Cannon,
        );
        push_unit(
            &mut units,
            &mut names,
            34,
            "mammoth_tank",
            1,
            [72.0, 60.2],
            0.0,
            PI,
            1.45,
            ChassisShape::Experimental,
            MoveDomain::Land,
            Some(PI + 0.04),
            MuzzleFlashStyle::Cannon,
        );
        push_unit(
            &mut units,
            &mut names,
            35,
            "laser_tank",
            1,
            [68.0, 58.2],
            0.0,
            PI - 0.08,
            0.92,
            ChassisShape::Tank,
            MoveDomain::Land,
            Some(PI - 0.04),
            MuzzleFlashStyle::Laser,
        );
        push_unit(
            &mut units,
            &mut names,
            36,
            "gunship",
            1,
            [67.0, 64.5],
            1.8,
            PI + 0.2,
            0.95,
            ChassisShape::Gunship,
            MoveDomain::Air,
            Some(PI + 0.15),
            MuzzleFlashStyle::Missile,
        );
        let beams = vec![
            RenderBeam {
                start: [49.5, 59.5],
                end: [70.5, 60.2],
                width: 0.24,
                style: WeaponVisualStyle::LaserBeam,
                neon_glow: cyan,
                core_color: Rgba8::from_rgb(255, 255, 255),
                intensity: 0.95,
                is_laser_defense: false,
            },
            RenderBeam {
                start: [67.2, 58.2],
                end: [54.2, 56.8],
                width: 0.24,
                style: WeaponVisualStyle::IonArc,
                neon_glow: magenta,
                core_color: Rgba8::from_rgb(255, 235, 255),
                intensity: 0.90,
                is_laser_defense: false,
            },
        ];
        let shields = vec![RenderShield {
            unit_id: None,
            pos: [72.0, 60.2],
            radius: 2.0,
            strength_frac: 0.82,
            hit_flash: 0.62,
            hit_angle: PI,
            color: CYBERPUNK_HUD.shield_cyan,
        }];
        let explosions = vec![RenderExplosion {
            pos: [61.0, 59.8],
            radius: 1.8,
            progress: 0.30,
            kind: ExplosionKind::Medium,
            primary_color: amber,
            core_color: Rgba8::from_rgb(255, 252, 224),
        }];
        render_closeup_scene(
            map,
            center,
            28.0,
            units,
            &names,
            beams,
            shields,
            explosions,
            Vec::new(),
            &out_dir.join("hd_closeup_04_snow_alpine.png"),
        )?;
    }

    Ok(())
}

#[test]
fn render_all_48_maps_visual_contact_sheets() -> Result<(), String> {
    let root = repo_root();
    let roster_ids = parse_roster_ids(&root.join("tests/parity/specs/maps_roster.toml"))?;
    assert_eq!(
        roster_ids.len(),
        48,
        "expected exactly 48 maps in maps_roster.toml"
    );

    let maps_dir = root.join("maps");
    let mut disk_ids = BTreeSet::new();
    for entry in fs::read_dir(&maps_dir).map_err(|e| format!("read_dir maps/: {e}"))? {
        let path = entry.map_err(|e| format!("dir entry error: {e}"))?.path();
        if path.extension().and_then(|s| s.to_str()) == Some("tmx")
            && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
        {
            disk_ids.insert(stem.to_owned());
        }
    }
    let roster_set: BTreeSet<String> = roster_ids.iter().cloned().collect();
    assert_eq!(disk_ids, roster_set, "maps/*.tmx mismatch with roster");

    let mut parsed_maps = Vec::with_capacity(48);
    for id in &roster_ids {
        let tmx_path = maps_dir.join(format!("{id}.tmx"));
        let parsed = parse_tmx_file(&tmx_path)?;
        assert!(
            !parsed.elevation.is_empty(),
            "{id}: missing elevation layer in TMX"
        );
        assert!(
            !parsed.road_mask.is_empty(),
            "{id}: missing roads layer in TMX"
        );
        assert!(
            parsed.props.len() + parsed.trees.len() >= 10,
            "{id}: expected >= 10 landmarks+trees, found {} props + {} trees",
            parsed.props.len(),
            parsed.trees.len()
        );
        parsed_maps.push(parsed);
    }

    let out_dir_guard = output_dir();
    let out_dir = out_dir_guard.path();

    // Sheet 1: Maps 1..=25 (all 2p, 3p, 4p, and 6p official skirmish maps).
    let mut sheet1 = Canvas::new(SHEET_W, SHEET_H, [12, 15, 20, 255]);
    sheet1.draw_text(
        18,
        16,
        "RUSTY WARFARE HD - ALL 48 OFFICIAL SKIRMISH MAPS (SHEET 1 OF 2: MAPS 01-25 | 2P 3P 4P 6P)",
        2,
        [236, 244, 252, 255],
    );
    for (idx, map) in parsed_maps.iter().take(25).enumerate() {
        let cell_idx = u32::try_from(idx).map_err(|e| e.to_string())?;
        let stddev = render_map_cell(&mut sheet1, cell_idx, idx + 1, map);
        assert!(
            stddev >= 4.0,
            "map #{} '{}' rendered too flat (stddev={stddev:.2})",
            idx + 1,
            map.id
        );
    }
    let sheet1_path = out_dir.join("hd_maps_sheet_01_of_2.png");
    write_rgba_png(&sheet1.rgba, SHEET_W, SHEET_H, &sheet1_path)
        .map_err(|e| format!("write sheet 1 failed: {e}"))?;
    verify_png(&sheet1_path, SHEET_W, SHEET_H)?;

    // Sheet 2: Maps 26..=48 (all 8p and 10p official skirmish maps) + Legend card.
    let mut sheet2 = Canvas::new(SHEET_W, SHEET_H, [12, 15, 20, 255]);
    sheet2.draw_text(
        18,
        16,
        "RUSTY WARFARE HD - ALL 48 OFFICIAL SKIRMISH MAPS (SHEET 2 OF 2: MAPS 26-48 | 8P 10P)",
        2,
        [236, 244, 252, 255],
    );
    for (offset, map) in parsed_maps.iter().skip(25).enumerate() {
        let cell_idx = u32::try_from(offset).map_err(|e| e.to_string())?;
        let stddev = render_map_cell(&mut sheet2, cell_idx, 26 + offset, map);
        assert!(
            stddev >= 4.0,
            "map #{} '{}' rendered too flat (stddev={stddev:.2})",
            26 + offset,
            map.id
        );
    }
    draw_legend_cell(&mut sheet2, 24, parsed_maps.len());

    let sheet2_path = out_dir.join("hd_maps_sheet_02_of_2.png");
    write_rgba_png(&sheet2.rgba, SHEET_W, SHEET_H, &sheet2_path)
        .map_err(|e| format!("write sheet 2 failed: {e}"))?;
    verify_png(&sheet2_path, SHEET_W, SHEET_H)?;

    // Render all 4 zoomed-in 1280x720 HD biome & combat close-ups!
    let by_id: HashMap<&str, &ParsedTmxMap> =
        parsed_maps.iter().map(|m| (m.id.as_str(), m)).collect();
    render_four_hd_closeups(&by_id, out_dir)?;

    Ok(())
}
