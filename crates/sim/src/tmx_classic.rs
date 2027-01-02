//! Original-format Tiled `.tmx` + `.tsx` map decoder (`MAP-001`).
//!
//! Decodes base64 + gzip/zlib/uncompressed and CSV tile layers (`Ground`, `Items`, `Units`),
//! resolves inline and external `.tsx` tilesets with multi-component fallback paths, masks
//! Tiled GID flip flags (`0x1FFF_FFFF`), skips editor `set*` layers, recognizes automapping
//! editor rulesets cleanly, and compiles tile/object semantics into Rusty Warfare's
//! deterministic [`MapData`] + [`TmxMapMetadata`] representation.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use base64::Engine as _;
use flate2::read::{GzDecoder, ZlibDecoder};
use quick_xml::events::{BytesStart, Event};
use quick_xml::{Reader, XmlVersion};
use rw_types::{BiomeKind, Fixed, TerrainKind, TerrainVisualMaterial, TilePos, Vec2Fx};

use crate::map::{
    AuthoredStartingUnit, AuthoredUnitMeta, MapCategory, MapData, MapProp, MapPropKind,
    MapScenario, MapTreePlacement, default_elevation_for_terrain,
};
use crate::tmx::{
    LoadedMap, ResourcePoolMeta, SpawnPoint, TmxError, TmxMapMetadata,
    canonicalize_unit_marker_slug, parse_trigger_group_objects,
};

const TILED_GID_MASK: u32 = 0x1FFF_FFFF;

#[derive(Clone, Debug)]
struct TilesetDef {
    firstgid: u32,
    name: String,
    image_source: String,
    tiles: BTreeMap<u32, BTreeMap<String, String>>,
}

#[derive(Clone, Debug)]
struct ClassicLayer {
    name: String,
    encoding: String,
    compression: Option<String>,
    raw_data: String,
}

#[derive(Clone, Debug)]
pub(crate) struct RawTmxObject {
    pub(crate) group_name: String,
    pub(crate) name: String,
    pub(crate) obj_type: String,
    pub(crate) gid: Option<u32>,
    pub(crate) x_px: f64,
    pub(crate) y_px: f64,
    pub(crate) width_px: f64,
    pub(crate) height_px: f64,
    pub(crate) rotation_deg: Option<f64>,
    pub(crate) properties: BTreeMap<String, String>,
}

/// Checks if a layer name belongs to a Tiled automapping ruleset rather than a gameplay map.
#[must_use]
pub(crate) fn is_editor_ruleset_layer(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower.starts_with("input_")
        || lower.starts_with("inputnot_")
        || lower.starts_with("output")
        || lower.starts_with("rule")
        || lower == "regions"
        || lower.starts_with("regions_")
}

/// Checks if a layer name is an editor-only guide layer (`set`, `Set`, `set-disabled`, etc.).
#[must_use]
pub(crate) fn is_editor_skip_layer(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower == "set" || lower.starts_with("set-") || lower.starts_with("set_")
}

/// Maximum file size permitted for an external `.tsx` tileset XML (`4 MiB`, `P3SC-001`).
const MAX_EXTERNAL_TSX_BYTES: u64 = 4 * 1024 * 1024;

/// Decodes a Tiled `<data>` element (`base64` with `gzip`/`zlib`/raw, or `csv`) into masked GIDs.
///
/// # Errors
/// Returns [`TmxError`] on unsupported encoding/compression, corrupt payload, or tile count mismatch.
pub(crate) fn decode_layer_gids(
    raw: &str,
    encoding: &str,
    compression: Option<&str>,
    width: u16,
    height: u16,
) -> Result<Vec<u32>, TmxError> {
    if width == 0
        || height == 0
        || width > crate::tmx::MAX_TMX_MAP_DIM
        || height > crate::tmx::MAX_TMX_MAP_DIM
        || usize::from(width).saturating_mul(usize::from(height)) > crate::tmx::MAX_TMX_TILES
    {
        return Err(TmxError::InvalidMapDimensions { width, height });
    }
    let expected = usize::from(width).saturating_mul(usize::from(height));
    if encoding.eq_ignore_ascii_case("csv") {
        let mut out = Vec::with_capacity(expected.min(16_384));
        for token in raw.split([',', '\n', '\r', ' ', '\t']) {
            let trimmed = token.trim();
            if trimmed.is_empty() {
                continue;
            }
            let gid = trimmed
                .parse::<u32>()
                .map_err(|_| TmxError::InvalidAttribute {
                    element: "data",
                    attribute: "csv_gid",
                    value: trimmed.to_owned(),
                })?;
            out.push(gid & TILED_GID_MASK);
        }
        if out.len() != expected {
            return Err(TmxError::TileCountMismatch {
                expected,
                found: out.len(),
            });
        }
        return Ok(out);
    }

    if !encoding.eq_ignore_ascii_case("base64") {
        return Err(TmxError::UnsupportedEncoding {
            encoding: encoding.to_owned(),
        });
    }

    let cleaned: String = raw.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let compressed = base64::engine::general_purpose::STANDARD
        .decode(cleaned.as_bytes())
        .map_err(|err| TmxError::InvalidAttribute {
            element: "data",
            attribute: "base64",
            value: err.to_string(),
        })?;

    let expected_bytes = expected.saturating_mul(4);
    let max_read_bytes = expected_bytes
        .min(crate::tmx::MAX_TMX_DECOMPRESSED_BYTES)
        .saturating_add(1);
    let bytes = match compression.map(str::trim) {
        None | Some("") => compressed,
        Some(c) if c.eq_ignore_ascii_case("gzip") => {
            let mut decoder = GzDecoder::new(compressed.as_slice()).take(max_read_bytes as u64);
            let mut buf = Vec::with_capacity(expected_bytes.min(65_536));
            decoder
                .read_to_end(&mut buf)
                .map_err(|err| TmxError::InvalidAttribute {
                    element: "data",
                    attribute: "gzip",
                    value: err.to_string(),
                })?;
            buf
        }
        Some(c) if c.eq_ignore_ascii_case("zlib") => {
            let mut decoder = ZlibDecoder::new(compressed.as_slice()).take(max_read_bytes as u64);
            let mut buf = Vec::with_capacity(expected_bytes.min(65_536));
            decoder
                .read_to_end(&mut buf)
                .map_err(|err| TmxError::InvalidAttribute {
                    element: "data",
                    attribute: "zlib",
                    value: err.to_string(),
                })?;
            buf
        }
        Some(other) => {
            return Err(TmxError::UnsupportedEncoding {
                encoding: format!("{encoding}+{other}"),
            });
        }
    };

    if bytes.len() != expected_bytes {
        let found = if bytes.len() > expected_bytes {
            expected.saturating_add(1)
        } else {
            bytes.len() / 4
        };
        return Err(TmxError::TileCountMismatch { expected, found });
    }

    let mut out = Vec::with_capacity(expected);
    for chunk in bytes.as_chunks::<4>().0 {
        let raw_gid = u32::from_le_bytes(*chunk);
        out.push(raw_gid & TILED_GID_MASK);
    }
    Ok(out)
}

/// Parses an original-format Tiled `.tmx` XML document (`Ground` / `Items` / `Units` / `UnitObjects` / `Triggers`).
///
/// # Errors
/// Returns [`TmxError::EditorRuleset`] for automapping rulesets or other [`TmxError`] variants on parse failure.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass original TMX parser compiling tilesets, gzip/zlib layers, objects, and triggers"
)]
pub(crate) fn parse_classic_tmx_str(
    xml: &str,
    source_name: &str,
    base_dir: Option<&Path>,
) -> Result<LoadedMap, TmxError> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(false);

    let mut map_seen = false;
    let mut width: u16 = 0;
    let mut height: u16 = 0;
    let mut tile_width_px: u16 = 20;
    let mut tile_height_px: u16 = 20;
    let mut map_properties: BTreeMap<String, String> = BTreeMap::new();
    let mut tilesets: Vec<TilesetDef> = Vec::new();
    let mut layers: Vec<ClassicLayer> = Vec::new();
    let mut objects: Vec<RawTmxObject> = Vec::new();
    let mut seen_layer_ids: BTreeSet<u32> = BTreeSet::new();
    let mut validation_issues: Vec<String> = Vec::new();

    let mut element_depth: usize = 0;
    let mut in_map_props = false;
    let mut active_tileset: Option<TilesetDef> = None;
    let mut active_tile_id: Option<u32> = None;
    let mut active_layer: Option<ClassicLayer> = None;
    let mut in_layer_data = false;
    let mut active_group_name: Option<String> = None;
    let mut active_object: Option<RawTmxObject> = None;
    let mut pending_prop_text: Option<(String, String)> = None;

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                element_depth = element_depth.saturating_add(1);
                match e.name().as_ref() {
                    "map" => {
                        map_seen = true;
                        width = parse_req_u16(&e, "map", "width")?;
                        height = parse_req_u16(&e, "map", "height")?;
                        if width == 0
                            || height == 0
                            || width > crate::tmx::MAX_TMX_MAP_DIM
                            || height > crate::tmx::MAX_TMX_MAP_DIM
                            || usize::from(width).saturating_mul(usize::from(height))
                                > crate::tmx::MAX_TMX_TILES
                        {
                            return Err(TmxError::InvalidMapDimensions { width, height });
                        }
                        tile_width_px = parse_opt_u16(&e, "map", "tilewidth")?.unwrap_or(20);
                        tile_height_px = parse_opt_u16(&e, "map", "tileheight")?.unwrap_or(20);
                        if tile_width_px == 0 || tile_height_px == 0 {
                            return Err(TmxError::InvalidAttribute {
                                element: "map",
                                attribute: "tilewidth",
                                value: format!("{tile_width_px}x{tile_height_px}"),
                            });
                        }
                    }
                    "properties"
                        if element_depth == 2
                            && active_tileset.is_none()
                            && active_object.is_none() =>
                    {
                        in_map_props = true;
                    }
                    "tileset" => {
                        let firstgid = parse_opt_u32(&e, "tileset", "firstgid")?.unwrap_or(1);
                        let name = attr_str(&e, "name")?.unwrap_or_default();
                        if let Some(source) = attr_str(&e, "source")? {
                            if let Some(ts) = load_external_tsx(firstgid, &source, base_dir)? {
                                tilesets.push(ts);
                            } else {
                                return Err(TmxError::Io {
                                    path: base_dir.map_or_else(
                                        || PathBuf::from(&source),
                                        |d| d.join(&source),
                                    ),
                                    message: format!("missing external tileset: {source}"),
                                });
                            }
                            active_tileset = None;
                        } else {
                            active_tileset = Some(TilesetDef {
                                firstgid,
                                name,
                                image_source: String::new(),
                                tiles: BTreeMap::new(),
                            });
                        }
                    }
                    "image" if active_tileset.is_some() => {
                        if let Some(src) = attr_str(&e, "source")?
                            && let Some(ts) = active_tileset.as_mut()
                            && ts.image_source.is_empty()
                        {
                            ts.image_source = src;
                        }
                    }
                    "tile" if active_tileset.is_some() => {
                        active_tile_id = parse_opt_u32(&e, "tile", "id")?;
                    }
                    "layer" => {
                        let name = attr_str(&e, "name")?.unwrap_or_default();
                        if let Some(id) = parse_opt_u32(&e, "layer", "id")?
                            && !seen_layer_ids.insert(id)
                        {
                            validation_issues.push(format!(
                                "duplicate layer/objectgroup id {id} on layer '{name}'"
                            ));
                        }
                        active_layer = Some(ClassicLayer {
                            name,
                            encoding: String::new(),
                            compression: None,
                            raw_data: String::new(),
                        });
                    }
                    "data" if active_layer.is_some() => {
                        if let Some(layer) = active_layer.as_mut() {
                            layer.encoding = attr_str(&e, "encoding")?.unwrap_or_default();
                            layer.compression = attr_str(&e, "compression")?;
                        }
                        in_layer_data = true;
                    }
                    "objectgroup" => {
                        let name = attr_str(&e, "name")?.unwrap_or_default();
                        if let Some(id) = parse_opt_u32(&e, "objectgroup", "id")?
                            && !seen_layer_ids.insert(id)
                        {
                            validation_issues.push(format!(
                                "duplicate layer/objectgroup id {id} on objectgroup '{name}'"
                            ));
                        }
                        active_group_name = Some(name);
                    }
                    "object" if active_group_name.is_some() => {
                        let group_name = active_group_name.clone().unwrap_or_default();
                        active_object = Some(parse_raw_object(&e, group_name)?);
                    }
                    "property" => {
                        if let Some(name) = attr_str(&e, "name")? {
                            if let Some(val) = attr_str(&e, "value")? {
                                store_property(
                                    name,
                                    val,
                                    in_map_props && element_depth == 3,
                                    &mut map_properties,
                                    active_tileset.as_mut(),
                                    active_tile_id,
                                    active_object.as_mut(),
                                );
                            } else {
                                pending_prop_text = Some((name, String::new()));
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::Empty(e)) => match e.name().as_ref() {
                "tileset" => {
                    let firstgid = parse_opt_u32(&e, "tileset", "firstgid")?.unwrap_or(1);
                    if let Some(source) = attr_str(&e, "source")? {
                        if let Some(ts) = load_external_tsx(firstgid, &source, base_dir)? {
                            tilesets.push(ts);
                        } else {
                            return Err(TmxError::Io {
                                path: base_dir
                                    .map_or_else(|| PathBuf::from(&source), |d| d.join(&source)),
                                message: format!("missing external tileset: {source}"),
                            });
                        }
                    }
                }
                "image" if active_tileset.is_some() => {
                    if let Some(src) = attr_str(&e, "source")?
                        && let Some(ts) = active_tileset.as_mut()
                        && ts.image_source.is_empty()
                    {
                        ts.image_source = src;
                    }
                }
                "object" if active_group_name.is_some() => {
                    let group_name = active_group_name.clone().unwrap_or_default();
                    objects.push(parse_raw_object(&e, group_name)?);
                }
                "objectgroup" => {
                    let name = attr_str(&e, "name")?.unwrap_or_default();
                    if let Some(id) = parse_opt_u32(&e, "objectgroup", "id")?
                        && !seen_layer_ids.insert(id)
                    {
                        validation_issues.push(format!(
                            "duplicate layer/objectgroup id {id} on objectgroup '{name}'"
                        ));
                    }
                }
                "property" => {
                    if let Some(name) = attr_str(&e, "name")? {
                        let val = attr_str(&e, "value")?.unwrap_or_default();
                        store_property(
                            name,
                            val,
                            in_map_props && element_depth == 2,
                            &mut map_properties,
                            active_tileset.as_mut(),
                            active_tile_id,
                            active_object.as_mut(),
                        );
                    }
                }
                _ => {}
            },
            Ok(Event::Text(t)) => {
                let text = t.xml_content(XmlVersion::Implicit1_0);
                if let Some((_, ref mut buf)) = pending_prop_text {
                    buf.push_str(&text);
                } else if in_layer_data && let Some(layer) = active_layer.as_mut() {
                    layer.raw_data.push_str(&text);
                }
            }
            Ok(Event::CData(c)) => {
                if let Some((_, ref mut buf)) = pending_prop_text {
                    buf.push_str(c.as_ref());
                } else if in_layer_data && let Some(layer) = active_layer.as_mut() {
                    layer.raw_data.push_str(c.as_ref());
                }
            }
            Ok(Event::End(e)) => {
                let closing_depth = element_depth;
                element_depth = element_depth.saturating_sub(1);
                match e.name().as_ref() {
                    "property" => {
                        if let Some((name, val)) = pending_prop_text.take() {
                            store_property(
                                name,
                                val,
                                in_map_props && closing_depth == 3,
                                &mut map_properties,
                                active_tileset.as_mut(),
                                active_tile_id,
                                active_object.as_mut(),
                            );
                        }
                    }
                    "properties" if in_map_props && closing_depth == 2 => {
                        in_map_props = false;
                    }
                    "tile" => active_tile_id = None,
                    "tileset" => {
                        if let Some(ts) = active_tileset.take() {
                            tilesets.push(ts);
                        }
                        active_tile_id = None;
                    }
                    "data" => in_layer_data = false,
                    "layer" => {
                        in_layer_data = false;
                        if let Some(layer) = active_layer.take() {
                            layers.push(layer);
                        }
                    }
                    "object" => {
                        if let Some(obj) = active_object.take() {
                            objects.push(obj);
                        }
                    }
                    "objectgroup" => active_group_name = None,
                    _ => {}
                }
            }
            Ok(Event::Eof) => break,
            Err(err) => {
                return Err(TmxError::Xml {
                    source_name: source_name.to_owned(),
                    message: err.to_string(),
                });
            }
            _ => {}
        }
    }

    if !map_seen {
        return Err(TmxError::Xml {
            source_name: source_name.to_owned(),
            message: String::from("missing <map> root element"),
        });
    }

    let has_ground = layers.iter().any(|l| l.name.eq_ignore_ascii_case("ground"));
    let has_ruleset_layers = layers.iter().any(|l| is_editor_ruleset_layer(&l.name));
    if !has_ground {
        if has_ruleset_layers {
            return Err(TmxError::EditorRuleset {
                source_name: source_name.to_owned(),
            });
        }
        return Err(TmxError::MissingLayer { name: "terrain" });
    }

    tilesets.sort_by_key(|ts| ts.firstgid);
    compile_classic_map(
        source_name,
        width,
        height,
        tile_width_px,
        tile_height_px,
        map_properties,
        &tilesets,
        &layers,
        &objects,
        validation_issues,
    )
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "compiles decoded classic Ground, Items, Units, UnitObjects, and Triggers layers into MapData"
)]
fn compile_classic_map(
    source_name: &str,
    width: u16,
    height: u16,
    tile_width_px: u16,
    tile_height_px: u16,
    map_properties: BTreeMap<String, String>,
    tilesets: &[TilesetDef],
    layers: &[ClassicLayer],
    objects: &[RawTmxObject],
    validation_issues: Vec<String>,
) -> Result<LoadedMap, TmxError> {
    let w = usize::from(width);
    let h = usize::from(height);
    let total = w.saturating_mul(h);

    let mut validation_issues = validation_issues;
    let mut ground_gids: Option<Vec<u32>> = None;
    let mut items_gids: Option<Vec<u32>> = None;
    let mut units_gids: Option<Vec<u32>> = None;
    let mut pathing_override_gids: Option<Vec<u32>> = None;

    for layer in layers {
        if is_editor_skip_layer(&layer.name) || is_editor_ruleset_layer(&layer.name) {
            continue;
        }
        if layer.name.eq_ignore_ascii_case("ground") {
            ground_gids = Some(decode_layer_gids(
                &layer.raw_data,
                &layer.encoding,
                layer.compression.as_deref(),
                width,
                height,
            )?);
        } else if layer.name.eq_ignore_ascii_case("items")
            || layer.name.eq_ignore_ascii_case("objects")
        {
            items_gids = Some(decode_layer_gids(
                &layer.raw_data,
                &layer.encoding,
                layer.compression.as_deref(),
                width,
                height,
            )?);
        } else if layer.name.eq_ignore_ascii_case("units") {
            units_gids = Some(decode_layer_gids(
                &layer.raw_data,
                &layer.encoding,
                layer.compression.as_deref(),
                width,
                height,
            )?);
        } else if layer.name.eq_ignore_ascii_case("pathingoverride")
            || layer.name.eq_ignore_ascii_case("pathing_override")
        {
            pathing_override_gids = Some(decode_layer_gids(
                &layer.raw_data,
                &layer.encoding,
                layer.compression.as_deref(),
                width,
                height,
            )?);
        }
    }

    let ground = ground_gids.ok_or(TmxError::MissingLayer { name: "Ground" })?;
    let biome = infer_classic_biome(tilesets, &ground);

    let mut tiles = vec![TerrainKind::IndustrialFloor; total];
    let mut elevation = vec![default_elevation_for_terrain(TerrainKind::IndustrialFloor); total];
    let mut road_mask = vec![0_u8; total];
    let mut extra_move_cost = vec![0_i8; total];
    let mut block_buildings = vec![false; total];
    let mut has_block_buildings = false;
    let mut visual_material = vec![0_u8; total];
    let mut has_visual_override = false;

    let mut resource_pools: Vec<ResourcePoolMeta> = Vec::new();
    let mut landmark_props: Vec<MapProp> = Vec::new();
    let mut authored_starting_units: Vec<AuthoredStartingUnit> = Vec::new();
    let mut authored_unit_meta: Vec<AuthoredUnitMeta> = Vec::new();
    let mut trees: Vec<MapTreePlacement> = Vec::new();
    let mut tree_source_order: Vec<u32> = Vec::new();
    let mut reveal_tiles: Vec<TilePos> = Vec::new();
    let mut reveal_tile_radii: Vec<u8> = Vec::new();
    let mut next_source_order: u32 = 0;

    // 1. Decode Ground layer cell semantics & visual material hints.
    let mut empty_ground_count: usize = 0;
    for idx in 0..total {
        let gid = ground[idx];
        if gid == 0 {
            empty_ground_count = empty_ground_count.saturating_add(1);
            continue;
        }
        let (ts_opt, props_opt) = resolve_gid(tilesets, gid);
        let img = ts_opt
            .map(|ts| ts.image_source.as_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let props = props_opt;
        let has_prop =
            |key: &str| props.is_some_and(|p| p.iter().any(|(k, _)| k.eq_ignore_ascii_case(key)));

        if has_prop("lava") || has_prop("lava-cliff") {
            tiles[idx] = TerrainKind::MoltenSlag;
            elevation[idx] = 0;
            if img.contains("ice") || img.contains("snow") {
                visual_material[idx] = TerrainVisualMaterial::FrozenIceBarrier.as_u8();
                has_visual_override = true;
            }
        } else if has_prop("water-bridge") {
            tiles[idx] = TerrainKind::Bridge;
            elevation[idx] = 3;
        } else if has_prop("water") {
            if img.contains("deepwater") {
                tiles[idx] = TerrainKind::DeepWater;
                elevation[idx] = 0;
            } else {
                tiles[idx] = TerrainKind::ShallowWater;
                elevation[idx] = 1;
            }
        } else if has_prop("large-rock") || has_prop("block-land") {
            tiles[idx] = TerrainKind::MegastructureCliff;
            elevation[idx] = 5;
        } else if has_prop("large-cliff") {
            tiles[idx] = TerrainKind::MegastructureCliff;
            elevation[idx] = 4;
        } else if has_prop("cliff") || has_prop("cliff-soft") {
            tiles[idx] = TerrainKind::MegastructureCliff;
            elevation[idx] = 2;
        } else {
            if img.contains("sand") && img.contains("shallowwater") {
                tiles[idx] = TerrainKind::IndustrialFloor;
                elevation[idx] = 2;
                visual_material[idx] = TerrainVisualMaterial::CoastalSandTransition.as_u8();
                has_visual_override = true;
            } else if img.contains("sand") || img.contains("desert") || img.contains("dirt") {
                tiles[idx] = TerrainKind::AshSand;
                elevation[idx] = 2;
            } else {
                tiles[idx] = TerrainKind::IndustrialFloor;
                elevation[idx] = 3;
                if biome == BiomeKind::ToxicHighlands
                    && img.contains("grass")
                    && !img.contains("snow")
                    && !img.contains("ice")
                {
                    visual_material[idx] = TerrainVisualMaterial::TemperateGrass.as_u8();
                    has_visual_override = true;
                }
            }
            if has_prop("small-rock") {
                extra_move_cost[idx] = 40;
            }
            if img.contains("road") {
                road_mask[idx] = 2;
            }
        }
    }

    // 2. Decode Items layer (pools, obstacle overlays, cost precedence, showFog, item trees/units).
    if let Some(items) = &items_gids {
        for idx in 0..total {
            let gid = items[idx];
            if gid == 0 {
                continue;
            }
            let x = i32::try_from(idx % w).unwrap_or(0);
            let y = i32::try_from(idx / w).unwrap_or(0);
            let tile = TilePos::new(x, y);
            let (_, props_opt) = resolve_gid(tilesets, gid);
            let Some(props) = props_opt else {
                continue;
            };
            let has_prop = |key: &str| props.iter().any(|(k, _)| k.eq_ignore_ascii_case(key));

            if let Some(show_fog_val) = prop_ci_map(props, "showFog") {
                let radius = show_fog_val
                    .trim()
                    .parse::<u8>()
                    .ok()
                    .filter(|&r| r > 0)
                    .unwrap_or(10);
                reveal_tiles.push(tile);
                reveal_tile_radii.push(radius);
            }
            if has_prop("res_pool") {
                tiles[idx] = TerrainKind::ResourceNode;
                elevation[idx] = 3;
                resource_pools.push(ResourcePoolMeta {
                    tile,
                    x_tiles: f64::from(x),
                    y_tiles: f64::from(y),
                    tier: String::from("contested"),
                });
            } else if has_prop("large-rock") || has_prop("block-land") {
                tiles[idx] = TerrainKind::MegastructureCliff;
                elevation[idx] = 5;
            } else if has_prop("large-cliff") || has_prop("trees") {
                tiles[idx] = TerrainKind::MegastructureCliff;
                elevation[idx] = 4;
            } else if has_prop("lava") || has_prop("lava-cliff") {
                tiles[idx] = TerrainKind::MoltenSlag;
                elevation[idx] = 0;
            } else if has_prop("water") {
                tiles[idx] = TerrainKind::ShallowWater;
                elevation[idx] = 1;
            } else if has_prop("cliff") || has_prop("cliff-soft") || has_prop("small-cliff") {
                tiles[idx] = TerrainKind::MegastructureCliff;
                elevation[idx] = 2;
            }
            if has_prop("small-rock") {
                extra_move_cost[idx] = 40;
            }
            if has_prop("block-buildings") {
                block_buildings[idx] = true;
                has_block_buildings = true;
            }

            if let Some(unit_raw) = prop_ci_map(props, "unit")
                .or_else(|| prop_ci_map(props, "customUnit"))
                .filter(|s| !s.trim().is_empty())
            {
                let order = next_source_order;
                next_source_order = next_source_order.saturating_add(1);
                push_classic_tile_entity(
                    unit_raw,
                    props,
                    tile,
                    order,
                    &mut trees,
                    &mut tree_source_order,
                    &mut authored_starting_units,
                    &mut authored_unit_meta,
                );
            } else if has_prop("tree") {
                let kind = match biome {
                    BiomeKind::DarkArchipelago => MapPropKind::PalmTree,
                    BiomeKind::ToxicHighlands => MapPropKind::PineTree,
                    _ => MapPropKind::BroadleafTree,
                };
                landmark_props.push(MapProp {
                    tile,
                    offset_x_q8: 0,
                    offset_y_q8: 0,
                    kind,
                    scale_pct: 100,
                    variant: u8::try_from((idx) & 3).unwrap_or(0),
                });
            }
        }
    }

    // 3. Decode Units layer (row-major; never skipped when visible="0").
    if let Some(units) = &units_gids {
        for (idx, &gid) in units.iter().enumerate().take(total) {
            if gid == 0 {
                continue;
            }
            let x = i32::try_from(idx % w).unwrap_or(0);
            let y = i32::try_from(idx / w).unwrap_or(0);
            let tile = TilePos::new(x, y);
            let (_, props_opt) = resolve_gid(tilesets, gid);
            let Some(props) = props_opt else {
                continue;
            };
            if let Some(show_fog_val) = prop_ci_map(props, "showFog") {
                let radius = show_fog_val
                    .trim()
                    .parse::<u8>()
                    .ok()
                    .filter(|&r| r > 0)
                    .unwrap_or(10);
                reveal_tiles.push(tile);
                reveal_tile_radii.push(radius);
            }
            if let Some(unit_raw) = prop_ci_map(props, "unit")
                .or_else(|| prop_ci_map(props, "customUnit"))
                .filter(|s| !s.trim().is_empty())
            {
                let order = next_source_order;
                next_source_order = next_source_order.saturating_add(1);
                push_classic_tile_entity(
                    unit_raw,
                    props,
                    tile,
                    order,
                    &mut trees,
                    &mut tree_source_order,
                    &mut authored_starting_units,
                    &mut authored_unit_meta,
                );
            }
        }
    }

    // 3.5 Decode PathingOverride layer post-pass (`P2SC-023`).
    if empty_ground_count > 0 {
        validation_issues.push(format!(
            "Ground layer contains {empty_ground_count} empty tile(s) (GID 0)"
        ));
    }
    if let Some(overrides) = &pathing_override_gids {
        for (idx, &gid) in overrides.iter().enumerate().take(total) {
            if gid == 0 {
                continue;
            }
            let (_, Some(props)) = resolve_gid(tilesets, gid) else {
                continue;
            };
            let has_prop = |key: &str| props.iter().any(|(k, _)| k.eq_ignore_ascii_case(key));
            if has_prop("water-bridge") {
                tiles[idx] = TerrainKind::Bridge;
                elevation[idx] = 3;
                extra_move_cost[idx] = 0;
            } else if has_prop("water") {
                tiles[idx] = TerrainKind::ShallowWater;
                elevation[idx] = 1;
                extra_move_cost[idx] = 0;
            } else if has_prop("lava") || has_prop("lava-cliff") {
                tiles[idx] = TerrainKind::MoltenSlag;
                elevation[idx] = 0;
            } else if has_prop("large-rock") || has_prop("block-land") {
                tiles[idx] = TerrainKind::MegastructureCliff;
                elevation[idx] = 5;
            } else if has_prop("large-cliff") {
                tiles[idx] = TerrainKind::MegastructureCliff;
                elevation[idx] = 4;
            } else if has_prop("cliff") || has_prop("cliff-soft") || has_prop("small-cliff") {
                tiles[idx] = TerrainKind::MegastructureCliff;
                elevation[idx] = 2;
            } else if has_prop("passable") || has_prop("ground") || has_prop("none") {
                tiles[idx] = TerrainKind::IndustrialFloor;
                elevation[idx] = 3;
                extra_move_cost[idx] = 0;
            }
            if has_prop("small-rock") {
                extra_move_cost[idx] = 40;
            }
            if has_prop("block-buildings") {
                block_buildings[idx] = true;
                has_block_buildings = true;
            }
        }
    }

    // 4. Decode UnitObjects & Triggers objectgroups.
    let mut trigger_objects: Vec<&RawTmxObject> = Vec::new();
    for obj in objects {
        if obj.group_name.eq_ignore_ascii_case("triggers") {
            trigger_objects.push(obj);
            continue;
        }
        if obj.group_name.eq_ignore_ascii_case("unitobjects")
            || obj.group_name.eq_ignore_ascii_case("units")
        {
            let mut merged_props = BTreeMap::new();
            if let Some(gid) = obj.gid
                && let (_, Some(tprops)) = resolve_gid(tilesets, gid & TILED_GID_MASK)
            {
                merged_props.extend(tprops.clone());
            }
            merged_props.extend(obj.properties.clone());

            let unit_raw = prop_ci_map(&merged_props, "unit")
                .or_else(|| prop_ci_map(&merged_props, "customUnit"))
                .or_else(|| (!obj.obj_type.trim().is_empty()).then_some(obj.obj_type.as_str()))
                .or_else(|| (!obj.name.trim().is_empty()).then_some(obj.name.as_str()));
            let Some(unit_raw) = unit_raw.filter(|s| !s.trim().is_empty()) else {
                continue;
            };

            let horiz_tiles = (obj.x_px + obj.width_px * 0.5) / f64::from(tile_width_px);
            let vert_tiles = (obj.y_px + obj.height_px * 0.5) / f64::from(tile_height_px);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "map coordinates fit cleanly in f32"
            )]
            let exact_pos = Vec2Fx::new(
                crate::map::fixed_from_f32(horiz_tiles as f32),
                crate::map::fixed_from_f32(vert_tiles as f32),
            );
            #[expect(
                clippy::cast_possible_truncation,
                reason = "map coordinates are bounded by u16 dimensions"
            )]
            let tile = TilePos::new(horiz_tiles.floor() as i32, vert_tiles.floor() as i32);
            let order = next_source_order;
            next_source_order = next_source_order.saturating_add(1);

            if unit_raw.trim().eq_ignore_ascii_case("tree") {
                let (tree_type, sub_type) = parse_tree_type_prop(&merged_props);
                trees.push(MapTreePlacement {
                    pos: exact_pos,
                    tree_type,
                    sub_type,
                });
                tree_source_order.push(order);
            } else {
                let team_raw = prop_ci_map(&merged_props, "team").map_or(0, |v| {
                    let s = v.trim();
                    if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("neutral") {
                        -1
                    } else {
                        s.parse::<i32>().unwrap_or(0)
                    }
                });
                let neutral = team_raw < 0;
                let slot = if neutral {
                    0
                } else {
                    u8::try_from(team_raw).unwrap_or(0)
                };
                let canonical = canonicalize_unit_marker_slug(unit_raw);
                let is_builder_marker = canonical == "builder";
                let is_command_center_marker = canonical == "command_center";
                // P2SC-023: Convert Tiled clockwise rotation (0° = North) to world degrees (`rotation - 90.0`):
                // Tiled `0 deg` points North while simulation `0 deg` points East.
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "rotation degrees fit cleanly in i16"
                )]
                let rotation_deg = obj
                    .rotation_deg
                    .map(|r| (r - 90.0).round().clamp(-360.0, 360.0) as i16);
                let random_rotate = prop_ci_map(&merged_props, "randomRotate")
                    .is_some_and(|v| !v.trim().eq_ignore_ascii_case("false"));
                let (initial_submerged, initial_deployed, initial_landed) =
                    crate::tmx::infer_initial_unit_form(unit_raw);
                authored_starting_units.push(AuthoredStartingUnit {
                    slot,
                    unit_type: canonical,
                    tile,
                    is_builder_marker,
                    is_command_center_marker,
                });
                authored_unit_meta.push(AuthoredUnitMeta {
                    neutral,
                    rotation_deg,
                    exact_pos: Some(exact_pos),
                    source_order: order,
                    initial_submerged,
                    initial_deployed,
                    initial_landed,
                    random_rotate,
                });
            }
        }
    }

    let mut scenario = parse_trigger_group_objects(&trigger_objects);
    if !reveal_tiles.is_empty() {
        let sc = scenario.get_or_insert_with(MapScenario::default);
        sc.reveal_tiles = reveal_tiles;
        sc.reveal_tile_radii = reveal_tile_radii;
    }

    // Derive spawns from authored command centers (one per active slot, falling back to the
    // first land unit per slot or the nearest passable land tile if all units start on water).
    let is_land_tile = |tile: TilePos| -> bool {
        if tile.x < 0 || tile.y < 0 {
            return false;
        }
        let (Ok(ux), Ok(uy)) = (usize::try_from(tile.x), usize::try_from(tile.y)) else {
            return false;
        };
        if ux >= usize::from(width) || uy >= usize::from(height) {
            return false;
        }
        matches!(
            tiles[uy * usize::from(width) + ux],
            TerrainKind::IndustrialFloor
                | TerrainKind::AshSand
                | TerrainKind::AcidSwamp
                | TerrainKind::Bridge
                | TerrainKind::ResourceNode
        )
    };
    let nearest_land_tile = |origin: TilePos| -> TilePos {
        if is_land_tile(origin) {
            return origin;
        }
        let mut best: Option<(i64, i32, i32)> = None;
        for y in 0..i32::from(height) {
            for x in 0..i32::from(width) {
                let candidate = TilePos::new(x, y);
                if !is_land_tile(candidate) {
                    continue;
                }
                let dx = i64::from(x - origin.x);
                let dy = i64::from(y - origin.y);
                let dist_sq = dx * dx + dy * dy;
                if best.is_none_or(|b| (dist_sq, y, x) < b) {
                    best = Some((dist_sq, y, x));
                }
            }
        }
        best.map_or(origin, |(_, y, x)| TilePos::new(x, y))
    };
    let mut spawn_by_slot: BTreeMap<u8, TilePos> = BTreeMap::new();
    for (idx, au) in authored_starting_units.iter().enumerate() {
        if authored_unit_meta.get(idx).is_some_and(|m| m.neutral) {
            continue;
        }
        if au.is_command_center_marker {
            spawn_by_slot.entry(au.slot).or_insert(au.tile);
        }
    }
    if spawn_by_slot.is_empty() {
        // First prefer non-neutral units standing on valid land.
        for (idx, au) in authored_starting_units.iter().enumerate() {
            if authored_unit_meta.get(idx).is_some_and(|m| m.neutral) {
                continue;
            }
            if is_land_tile(au.tile) {
                spawn_by_slot.entry(au.slot).or_insert(au.tile);
            }
        }
        // For slots whose starting units are all on water/non-land (e.g. amphibious spider),
        // snap the fallback spawn point to the nearest land tile while preserving exact authored_starting_units.
        for (idx, au) in authored_starting_units.iter().enumerate() {
            if authored_unit_meta.get(idx).is_some_and(|m| m.neutral) {
                continue;
            }
            spawn_by_slot
                .entry(au.slot)
                .or_insert_with(|| nearest_land_tile(au.tile));
        }
    }
    let mut spawn_points: Vec<SpawnPoint> = Vec::with_capacity(spawn_by_slot.len());
    for (slot0, tile) in &spawn_by_slot {
        let slot1 = slot0.saturating_add(1);
        let team = scenario
            .as_ref()
            .and_then(|sc| sc.team_info.iter().find(|ti| ti.team == *slot0))
            .and_then(|ti| ti.ally_group)
            .map_or_else(|| (*slot0 % 2) + 1, |ag| ag.saturating_add(1));
        spawn_points.push(SpawnPoint {
            slot: slot1,
            team,
            tile: *tile,
            x_tiles: f64::from(tile.x),
            y_tiles: f64::from(tile.y),
        });
    }

    let category = scenario
        .as_ref()
        .and_then(|sc| sc.map_type.as_deref())
        .and_then(MapCategory::parse_name)
        .unwrap_or(MapCategory::Skirmish);

    let max_players = u8::try_from(spawn_points.len().max(1)).unwrap_or(u8::MAX);
    let naval_capable = tiles
        .iter()
        .any(|&t| matches!(t, TerrainKind::DeepWater | TerrainKind::ShallowWater));

    let map_id = map_properties
        .get("id")
        .cloned()
        .unwrap_or_else(|| source_name.to_owned());
    let map_name = map_properties
        .get("name")
        .cloned()
        .unwrap_or_else(|| source_name.to_owned());

    let mut map = MapData::new(width, height, TerrainKind::IndustrialFloor)
        .with_name(map_name.clone())
        .with_biome(biome);
    map.tiles = tiles;
    map.elevation = elevation;
    map.road_mask = road_mask;
    map.extra_move_cost = extra_move_cost;
    if has_visual_override {
        map.visual_material = visual_material;
    }
    map.spawns = spawn_points.iter().map(|s| s.tile).collect();
    map.rebuild_resource_nodes();
    map.authored_starting_units = authored_starting_units;
    map.authored_unit_meta = authored_unit_meta;
    map.trees = trees;
    map.tree_source_order = tree_source_order;
    map.scenario = scenario;
    if has_block_buildings {
        map.block_buildings = block_buildings;
    }
    map.validation_issues = validation_issues;
    if !landmark_props.is_empty() {
        map.props = landmark_props;
    }

    let content_hash = map.content_hash();
    let metadata = TmxMapMetadata {
        id: map_id,
        name: map_name,
        category,
        biome,
        max_players,
        symmetry_check: String::from("radial_center"),
        team_layout: if max_players <= 1 {
            String::from("solo")
        } else {
            format!("{max_players}p")
        },
        naval_capable,
        tile_width_px,
        tile_height_px,
        spawn_points,
        resource_pools,
        properties: map_properties,
    };

    Ok(LoadedMap {
        path: PathBuf::from(source_name),
        map,
        metadata,
        content_hash,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "records a decoded tile entity into tree or unit placement buffers with source order"
)]
fn push_classic_tile_entity(
    unit_raw: &str,
    props: &BTreeMap<String, String>,
    tile: TilePos,
    source_order: u32,
    trees: &mut Vec<MapTreePlacement>,
    tree_source_order: &mut Vec<u32>,
    authored_starting_units: &mut Vec<AuthoredStartingUnit>,
    authored_unit_meta: &mut Vec<AuthoredUnitMeta>,
) {
    if unit_raw.trim().eq_ignore_ascii_case("tree") {
        let (tree_type, sub_type) = parse_tree_type_prop(props);
        let pos = Vec2Fx::new(
            Fixed::from_i32_saturating(tile.x).saturating_add(Fixed::HALF),
            Fixed::from_i32_saturating(tile.y).saturating_add(Fixed::HALF),
        );
        trees.push(MapTreePlacement {
            pos,
            tree_type,
            sub_type,
        });
        tree_source_order.push(source_order);
        return;
    }

    let team_raw = prop_ci_map(props, "team").map_or(0, |v| {
        let s = v.trim();
        if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("neutral") {
            -1
        } else {
            s.parse::<i32>().unwrap_or(0)
        }
    });
    let neutral = team_raw < 0;
    let slot = if neutral {
        0
    } else {
        u8::try_from(team_raw).unwrap_or(0)
    };
    let canonical = canonicalize_unit_marker_slug(unit_raw);
    let is_builder_marker = canonical == "builder";
    let is_command_center_marker = canonical == "command_center";
    let random_rotate =
        prop_ci_map(props, "randomRotate").is_some_and(|v| !v.trim().eq_ignore_ascii_case("false"));
    let (initial_submerged, initial_deployed, initial_landed) =
        crate::tmx::infer_initial_unit_form(unit_raw);
    authored_starting_units.push(AuthoredStartingUnit {
        slot,
        unit_type: canonical,
        tile,
        is_builder_marker,
        is_command_center_marker,
    });
    authored_unit_meta.push(AuthoredUnitMeta {
        neutral,
        rotation_deg: None,
        exact_pos: None,
        source_order,
        initial_submerged,
        initial_deployed,
        initial_landed,
        random_rotate,
    });
}

fn parse_tree_type_prop(props: &BTreeMap<String, String>) -> (u8, Option<u8>) {
    let raw = prop_ci_map(props, "type")
        .or_else(|| prop_ci_map(props, "tree_type"))
        .unwrap_or("1");
    let (fam, sub) = raw
        .split_once('.')
        .map_or((raw, None), |(f, s)| (f, Some(s)));
    let tree_type = fam
        .trim()
        .parse::<u8>()
        .ok()
        .filter(|&v| v <= 2)
        .unwrap_or(1);
    let sub_type = sub.and_then(|s| s.trim().parse::<u8>().ok().filter(|&v| v <= 4));
    (tree_type, sub_type)
}

fn resolve_gid(
    tilesets: &[TilesetDef],
    masked_gid: u32,
) -> (Option<&TilesetDef>, Option<&BTreeMap<String, String>>) {
    if masked_gid == 0 {
        return (None, None);
    }
    let idx = tilesets.partition_point(|ts| ts.firstgid <= masked_gid);
    let Some(ts) = idx.checked_sub(1).and_then(|i| tilesets.get(i)) else {
        return (None, None);
    };
    let local_id = masked_gid.saturating_sub(ts.firstgid);
    (Some(ts), ts.tiles.get(&local_id))
}

fn infer_classic_biome(tilesets: &[TilesetDef], ground: &[u32]) -> BiomeKind {
    let mut snow = 0_u32;
    let mut lava = 0_u32;
    let mut desert = 0_u32;
    let mut swamp = 0_u32;
    let mut water = 0_u32;
    let mut grass = 0_u32;

    for &gid in ground {
        if gid == 0 {
            continue;
        }
        let (Some(ts), _) = resolve_gid(tilesets, gid) else {
            continue;
        };
        let img = ts.image_source.to_ascii_lowercase();
        if img.contains("snow") || img.contains("ice") {
            snow = snow.saturating_add(1);
        } else if img.contains("lava") || img.contains("volcano") {
            lava = lava.saturating_add(1);
        } else if img.contains("desert") || img.contains("dust") || img == "sand.png" {
            desert = desert.saturating_add(1);
        } else if img.contains("swamp") || img.contains("marsh") {
            swamp = swamp.saturating_add(1);
        } else if img.contains("water") {
            water = water.saturating_add(1);
        } else if img.contains("grass") {
            grass = grass.saturating_add(1);
        }
    }

    if snow > grass && snow > desert && snow > lava {
        BiomeKind::ToxicHighlands
    } else if lava > 1000 && lava > grass {
        BiomeKind::SlagCaldera
    } else if swamp > 200 {
        BiomeKind::AcidWetlands
    } else if desert > grass && desert > snow {
        BiomeKind::AshDesert
    } else if water > grass && water > 1000 {
        BiomeKind::DarkArchipelago
    } else {
        BiomeKind::NeonRidge
    }
}

fn read_bounded_tsx_file(path: &Path) -> Result<String, TmxError> {
    let file = fs::File::open(path).map_err(|e| TmxError::Io {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    let mut raw = Vec::new();
    file.take(MAX_EXTERNAL_TSX_BYTES.saturating_add(1))
        .read_to_end(&mut raw)
        .map_err(|e| TmxError::Io {
            path: path.to_path_buf(),
            message: e.to_string(),
        })?;
    if raw.len() as u64 > MAX_EXTERNAL_TSX_BYTES {
        return Err(TmxError::Io {
            path: path.to_path_buf(),
            message: format!("external tileset exceeds {MAX_EXTERNAL_TSX_BYTES} byte limit"),
        });
    }
    String::from_utf8(raw).map_err(|e| TmxError::Io {
        path: path.to_path_buf(),
        message: e.to_string(),
    })
}

fn load_external_tsx(
    firstgid: u32,
    source: &str,
    base_dir: Option<&Path>,
) -> Result<Option<TilesetDef>, TmxError> {
    let Some(path) = resolve_tsx_path(source, base_dir)? else {
        return Ok(None);
    };
    let xml = read_bounded_tsx_file(&path)?;
    let mut reader = Reader::from_str(&xml);
    reader.config_mut().trim_text(false);

    let mut ts = TilesetDef {
        firstgid,
        name: String::new(),
        image_source: String::new(),
        tiles: BTreeMap::new(),
    };
    let mut active_tile_id: Option<u32> = None;
    let mut pending_prop_text: Option<(String, String)> = None;

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => match e.name().as_ref() {
                "tileset" => {
                    if let Some(name) = attr_str(&e, "name")? {
                        ts.name = name;
                    }
                }
                "image" => {
                    if let Some(src) = attr_str(&e, "source")?
                        && ts.image_source.is_empty()
                    {
                        ts.image_source = src;
                    }
                }
                "tile" => {
                    active_tile_id = parse_opt_u32(&e, "tile", "id")?;
                }
                "property" => {
                    if let Some(name) = attr_str(&e, "name")? {
                        if let Some(val) = attr_str(&e, "value")? {
                            if let Some(tid) = active_tile_id {
                                ts.tiles.entry(tid).or_default().insert(name, val);
                            }
                        } else {
                            pending_prop_text = Some((name, String::new()));
                        }
                    }
                }
                _ => {}
            },
            Ok(Event::Empty(e)) => match e.name().as_ref() {
                "image" => {
                    if let Some(src) = attr_str(&e, "source")?
                        && ts.image_source.is_empty()
                    {
                        ts.image_source = src;
                    }
                }
                "property" => {
                    if let Some(tid) = active_tile_id
                        && let Some(name) = attr_str(&e, "name")?
                    {
                        let val = attr_str(&e, "value")?.unwrap_or_default();
                        ts.tiles.entry(tid).or_default().insert(name, val);
                    }
                }
                _ => {}
            },
            Ok(Event::Text(t)) => {
                if let Some((_, ref mut buf)) = pending_prop_text {
                    buf.push_str(&t.xml_content(XmlVersion::Implicit1_0));
                }
            }
            Ok(Event::End(e)) => match e.name().as_ref() {
                "tile" => active_tile_id = None,
                "property" => {
                    if let Some((name, val)) = pending_prop_text.take()
                        && let Some(tid) = active_tile_id
                    {
                        ts.tiles.entry(tid).or_default().insert(name, val);
                    }
                }
                _ => {}
            },
            Ok(Event::Eof) => break,
            Err(err) => {
                return Err(TmxError::Xml {
                    source_name: path.display().to_string(),
                    message: err.to_string(),
                });
            }
            _ => {}
        }
    }
    Ok(Some(ts))
}

fn resolve_tsx_path(source: &str, base_dir: Option<&Path>) -> Result<Option<PathBuf>, TmxError> {
    let normalized = source.trim().replace('\\', "/");
    let has_drive_prefix = normalized.len() >= 2
        && normalized.as_bytes()[0].is_ascii_alphabetic()
        && normalized.as_bytes()[1] == b':';
    let invalid = || TmxError::InvalidAttribute {
        element: "tileset",
        attribute: "source",
        value: source.to_owned(),
    };
    if normalized.is_empty()
        || normalized.contains('\0')
        || normalized.starts_with('/')
        || Path::new(source).is_absolute()
        || has_drive_prefix
    {
        return Err(invalid());
    }

    let has_parent_segment = normalized.split('/').any(|seg| seg == "..");
    if has_parent_segment && !normalized.to_ascii_lowercase().ends_with(".tsx") {
        return Err(invalid());
    }

    let Some(base) = base_dir else {
        return if has_parent_segment {
            Err(invalid())
        } else {
            Ok(None)
        };
    };
    let Ok(canon_base) = fs::canonicalize(base) else {
        return if has_parent_segment {
            Err(invalid())
        } else {
            Ok(None)
        };
    };

    let verify_within_base = |candidate: PathBuf| -> Option<PathBuf> {
        if !candidate.is_file() {
            return None;
        }
        let canon = fs::canonicalize(&candidate).ok()?;
        canon.starts_with(&canon_base).then_some(canon)
    };

    // Never probe direct `base.join(&normalized)` when `..` is present; route relative parent
    // references strictly through the `canon_base`-confined 3/2/1 tail lookup (`P4SC-005`).
    if !has_parent_segment && let Some(valid) = verify_within_base(base.join(&normalized)) {
        return Ok(Some(valid));
    }

    let parts: Vec<&str> = normalized
        .split('/')
        .filter(|s| !s.is_empty() && *s != "." && *s != "..")
        .collect();
    if parts.is_empty() {
        return if has_parent_segment {
            Err(invalid())
        } else {
            Ok(None)
        };
    }

    let roots = [
        base.to_path_buf(),
        base.join("tilesets"),
        base.join("tilesets/bitmaps"),
        base.join("maps/tilesets"),
        base.join("maps/tilesets/bitmaps"),
    ];

    for tail_len in [3_usize, 2, 1] {
        let start = parts.len().saturating_sub(tail_len);
        let tail = parts[start..].join("/");
        for root in &roots {
            if let Some(valid) = verify_within_base(root.join(&tail)) {
                return Ok(Some(valid));
            }
        }
    }
    if has_parent_segment {
        Err(invalid())
    } else {
        Ok(None)
    }
}

fn store_property(
    name: String,
    value: String,
    is_map_prop: bool,
    map_properties: &mut BTreeMap<String, String>,
    active_tileset: Option<&mut TilesetDef>,
    active_tile_id: Option<u32>,
    active_object: Option<&mut RawTmxObject>,
) {
    if let Some(obj) = active_object {
        obj.properties.insert(name, value);
    } else if let (Some(ts), Some(tid)) = (active_tileset, active_tile_id) {
        ts.tiles.entry(tid).or_default().insert(name, value);
    } else if is_map_prop {
        map_properties.insert(name, value);
    }
}

fn parse_raw_object(e: &BytesStart<'_>, group_name: String) -> Result<RawTmxObject, TmxError> {
    let name = attr_str(e, "name")?.unwrap_or_default();
    let obj_type = attr_str(e, "type")?
        .or(attr_str(e, "class")?)
        .unwrap_or_default();
    let gid = parse_opt_u32(e, "object", "gid")?;
    let x_px = parse_opt_f64(e, "object", "x")?.unwrap_or(0.0);
    let y_px = parse_opt_f64(e, "object", "y")?.unwrap_or(0.0);
    let width_px = parse_opt_f64(e, "object", "width")?.unwrap_or(0.0);
    let height_px = parse_opt_f64(e, "object", "height")?.unwrap_or(0.0);
    let rotation_deg = parse_opt_f64(e, "object", "rotation")?;
    Ok(RawTmxObject {
        group_name,
        name,
        obj_type,
        gid,
        x_px,
        y_px,
        width_px,
        height_px,
        rotation_deg,
        properties: BTreeMap::new(),
    })
}

fn prop_ci_map<'a>(props: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    props.get(key).map(String::as_str).or_else(|| {
        props
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.as_str())
    })
}

fn attr_str(e: &BytesStart<'_>, target: &'static str) -> Result<Option<String>, TmxError> {
    for attr_res in e.attributes() {
        let attr = attr_res.map_err(|err| TmxError::Xml {
            source_name: String::from("tmx_classic_attr"),
            message: err.to_string(),
        })?;
        if attr.key.as_ref() == target {
            let val = attr
                .normalized_value(XmlVersion::Implicit1_0)
                .map_err(|err| TmxError::Xml {
                    source_name: String::from("tmx_classic_attr"),
                    message: err.to_string(),
                })?;
            return Ok(Some(val.into_owned()));
        }
    }
    Ok(None)
}

fn parse_req_u16(
    e: &BytesStart<'_>,
    element: &'static str,
    attribute: &'static str,
) -> Result<u16, TmxError> {
    let raw = attr_str(e, attribute)?.ok_or(TmxError::MissingAttribute { element, attribute })?;
    raw.trim()
        .parse::<u16>()
        .map_err(|_| TmxError::InvalidAttribute {
            element,
            attribute,
            value: raw,
        })
}

fn parse_opt_u16(
    e: &BytesStart<'_>,
    element: &'static str,
    attribute: &'static str,
) -> Result<Option<u16>, TmxError> {
    let Some(raw) = attr_str(e, attribute)? else {
        return Ok(None);
    };
    raw.trim()
        .parse::<u16>()
        .map(Some)
        .map_err(|_| TmxError::InvalidAttribute {
            element,
            attribute,
            value: raw,
        })
}

fn parse_opt_u32(
    e: &BytesStart<'_>,
    element: &'static str,
    attribute: &'static str,
) -> Result<Option<u32>, TmxError> {
    let Some(raw) = attr_str(e, attribute)? else {
        return Ok(None);
    };
    raw.trim()
        .parse::<u32>()
        .map(Some)
        .map_err(|_| TmxError::InvalidAttribute {
            element,
            attribute,
            value: raw,
        })
}

fn parse_opt_f64(
    e: &BytesStart<'_>,
    element: &'static str,
    attribute: &'static str,
) -> Result<Option<f64>, TmxError> {
    let Some(raw) = attr_str(e, attribute)? else {
        return Ok(None);
    };
    let val = raw
        .trim()
        .parse::<f64>()
        .map_err(|_| TmxError::InvalidAttribute {
            element,
            attribute,
            value: raw.clone(),
        })?;
    if !val.is_finite() {
        return Err(TmxError::InvalidAttribute {
            element,
            attribute,
            value: raw,
        });
    }
    Ok(Some(val))
}
