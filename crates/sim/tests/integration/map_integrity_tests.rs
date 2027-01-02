//! Automated map integrity, elevation-tier, and multi-domain pathfinding tests
//! dynamically loading `tests/parity/specs/maps_roster.toml` and verifying 100% of
//! all 48 skirmish `.tmx` maps in `maps/`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

use rw_sim::map::MapTreePlacement;
use rw_sim::pathing::PathingEngine;
use rw_sim::tmx::{
    LoadedMap, TmxError, load_all_maps, load_tmx_map, parse_biome_kind, parse_tmx_str,
    validate_loaded_map,
};
use rw_sim::{MAX_ELEVATION_TIER, MAX_ROAD_MASK, MapData, MapPropKind};
use rw_types::{BiomeKind, Fixed, MoveDomain, RoutePolicy, TeamId, TerrainKind, TilePos, Vec2Fx};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[derive(Debug)]
struct RosterSpec {
    total_maps: usize,
    maps: Vec<RosterMapSpec>,
}

#[derive(Debug)]
struct RosterMapSpec {
    id: String,
    name: String,
    rw_display_name: String,
    player_count: u8,
    biome: BiomeKind,
    width: u16,
    height: u16,
    symmetry_check: String,
    naval_capable: bool,
    naval_all_connected: bool,
    air_only_divide: bool,
    expected_land_groups: usize,
    expected_hover_groups: usize,
    expected_overcliff_groups: usize,
    primary_domains: Vec<String>,
    starting_units: Option<String>,
    spawn_count: usize,
    resource_pool_count: usize,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum Section {
    None,
    Meta,
    Map,
    MapSubtable,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum ListKind {
    None,
    Spawns,
    ResourcePools,
}

#[derive(Default)]
struct PartialMapSpec {
    id: Option<String>,
    name: Option<String>,
    rw_display_name: Option<String>,
    player_count: Option<u8>,
    biome: Option<BiomeKind>,
    width: Option<u16>,
    height: Option<u16>,
    symmetry_check: Option<String>,
    naval_capable: Option<bool>,
    naval_all_connected: Option<bool>,
    air_only_divide: Option<bool>,
    expected_land_groups: Option<usize>,
    expected_hover_groups: Option<usize>,
    expected_overcliff_groups: Option<usize>,
    primary_domains: Vec<String>,
    starting_units: Option<String>,
    spawn_count: usize,
    resource_pool_count: usize,
}

impl PartialMapSpec {
    fn finish(self) -> Result<RosterMapSpec, String> {
        let id = self
            .id
            .ok_or_else(|| String::from("[[maps]] entry missing id"))?;
        Ok(RosterMapSpec {
            name: self.name.unwrap_or_else(|| id.clone()),
            rw_display_name: self.rw_display_name.unwrap_or_else(|| id.clone()),
            player_count: self
                .player_count
                .ok_or_else(|| format!("{id}: missing player_count"))?,
            biome: self.biome.ok_or_else(|| format!("{id}: missing biome"))?,
            width: self
                .width
                .ok_or_else(|| format!("{id}: missing size_tiles width"))?,
            height: self
                .height
                .ok_or_else(|| format!("{id}: missing size_tiles height"))?,
            symmetry_check: self
                .symmetry_check
                .ok_or_else(|| format!("{id}: missing symmetry_check"))?,
            naval_capable: self
                .naval_capable
                .ok_or_else(|| format!("{id}: missing naval_capable"))?,
            naval_all_connected: self.naval_all_connected.unwrap_or(false),
            air_only_divide: self.air_only_divide.unwrap_or(false),
            expected_land_groups: self.expected_land_groups.unwrap_or(1),
            expected_hover_groups: self.expected_hover_groups.unwrap_or(1),
            expected_overcliff_groups: self.expected_overcliff_groups.unwrap_or(1),
            primary_domains: self.primary_domains,
            starting_units: self.starting_units,
            spawn_count: self.spawn_count,
            resource_pool_count: self.resource_pool_count,
            id,
        })
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn parse_quoted_str(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        inner.replace("\\\"", "\"")
    } else {
        trimmed.to_owned()
    }
}

fn parse_string_list(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(parse_quoted_str)
        .collect()
}

fn parse_u16_pair(raw: &str) -> Result<(u16, u16), String> {
    let trimmed = raw.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    let mut parts = inner.split(',').map(|p| p.trim().parse::<u16>());
    let w = parts
        .next()
        .ok_or_else(|| String::from("size_tiles missing width"))?
        .map_err(|e| format!("invalid size_tiles width: {e}"))?;
    let h = parts
        .next()
        .ok_or_else(|| String::from("size_tiles missing height"))?
        .map_err(|e| format!("invalid size_tiles height: {e}"))?;
    Ok((w, h))
}

fn apply_map_kv(
    cur: &mut PartialMapSpec,
    key: &str,
    val: &str,
    list_kind: &mut ListKind,
) -> Result<(), String> {
    match key {
        "id" => cur.id = Some(parse_quoted_str(val)),
        "name" => cur.name = Some(parse_quoted_str(val)),
        "rw_display_name" => cur.rw_display_name = Some(parse_quoted_str(val)),
        "player_count" => {
            cur.player_count = Some(
                val.parse::<u8>()
                    .map_err(|e| format!("invalid player_count: {e}"))?,
            );
        }
        "biome" => {
            let b = parse_quoted_str(val);
            cur.biome =
                Some(parse_biome_kind(&b).map_err(|e| format!("invalid biome '{b}': {e}"))?);
        }
        "size_tiles" => {
            let (w, h) = parse_u16_pair(val)?;
            cur.width = Some(w);
            cur.height = Some(h);
        }
        "symmetry_check" => cur.symmetry_check = Some(parse_quoted_str(val)),
        "naval_capable" => {
            cur.naval_capable = Some(
                val.parse::<bool>()
                    .map_err(|e| format!("invalid naval_capable: {e}"))?,
            );
        }
        "naval_all_connected" => {
            cur.naval_all_connected = Some(
                val.parse::<bool>()
                    .map_err(|e| format!("invalid naval_all_connected: {e}"))?,
            );
        }
        "air_only_divide" => {
            cur.air_only_divide = Some(
                val.parse::<bool>()
                    .map_err(|e| format!("invalid air_only_divide: {e}"))?,
            );
        }
        "expected_land_groups" => {
            cur.expected_land_groups = Some(
                val.parse::<usize>()
                    .map_err(|e| format!("invalid expected_land_groups: {e}"))?,
            );
        }
        "expected_hover_groups" => {
            cur.expected_hover_groups = Some(
                val.parse::<usize>()
                    .map_err(|e| format!("invalid expected_hover_groups: {e}"))?,
            );
        }
        "expected_overcliff_groups" => {
            cur.expected_overcliff_groups = Some(
                val.parse::<usize>()
                    .map_err(|e| format!("invalid expected_overcliff_groups: {e}"))?,
            );
        }
        "primary_domains" => cur.primary_domains = parse_string_list(val),
        "starting_units" => cur.starting_units = Some(parse_quoted_str(val)),
        "spawns" if val == "[" => *list_kind = ListKind::Spawns,
        "resource_pools" if val == "[" => *list_kind = ListKind::ResourcePools,
        _ => {}
    }
    Ok(())
}

fn load_maps_roster(path: &Path) -> Result<RosterSpec, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;

    let mut section = Section::None;
    let mut list_kind = ListKind::None;
    let mut total_maps: Option<usize> = None;
    let mut maps = Vec::new();
    let mut current: Option<PartialMapSpec> = None;

    for raw_line in text.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if list_kind != ListKind::None {
            if line.starts_with('{')
                && let Some(cur) = current.as_mut()
            {
                match list_kind {
                    ListKind::Spawns => cur.spawn_count += 1,
                    ListKind::ResourcePools => cur.resource_pool_count += 1,
                    ListKind::None => {}
                }
            }
            if line.ends_with(']') {
                list_kind = ListKind::None;
            }
            continue;
        }
        if line == "[meta]" {
            section = Section::Meta;
            continue;
        }
        if line == "[[maps]]" {
            if let Some(prev) = current.take() {
                maps.push(prev.finish()?);
            }
            current = Some(PartialMapSpec::default());
            section = Section::Map;
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = Section::MapSubtable;
            continue;
        }
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        let (key, val) = (key.trim(), val.trim());
        match section {
            Section::Meta if key == "total_maps" => {
                total_maps = Some(
                    val.parse::<usize>()
                        .map_err(|e| format!("invalid meta.total_maps: {e}"))?,
                );
            }
            Section::Map => {
                if let Some(cur) = current.as_mut() {
                    apply_map_kv(cur, key, val, &mut list_kind)?;
                }
            }
            _ => {}
        }
    }

    if let Some(prev) = current.take() {
        maps.push(prev.finish()?);
    }

    let total_maps = total_maps.unwrap_or(maps.len());
    if maps.len() != total_maps {
        return Err(format!(
            "maps_roster.toml meta.total_maps ({total_maps}) != parsed [[maps]] count ({})",
            maps.len()
        ));
    }
    Ok(RosterSpec { total_maps, maps })
}

fn count_spawn_components<F>(loaded: &LoadedMap, passable: F) -> usize
where
    F: Fn(TerrainKind, u8) -> bool,
{
    let w = usize::from(loaded.map.width);
    let h = usize::from(loaded.map.height);
    let mut comp = vec![usize::MAX; w.saturating_mul(h)];
    let mut next_cid = 0_usize;
    let mut groups = BTreeSet::new();
    let mut queue = VecDeque::new();

    for (sidx, &sp) in loaded.map.spawns.iter().enumerate() {
        let Ok(sx) = usize::try_from(sp.x) else {
            groups.insert(usize::MAX - sidx);
            continue;
        };
        let Ok(sy) = usize::try_from(sp.y) else {
            groups.insert(usize::MAX - sidx);
            continue;
        };
        let start = sy * w + sx;
        if !passable(loaded.map.tiles[start], loaded.map.elevation[start]) {
            groups.insert(usize::MAX - sidx);
            continue;
        }
        if comp[start] == usize::MAX {
            let cid = next_cid;
            next_cid += 1;
            comp[start] = cid;
            queue.push_back((sx, sy));
            while let Some((cx, cy)) = queue.pop_front() {
                for (dx, dy) in [(1_isize, 0_isize), (-1, 0), (0, 1), (0, -1)] {
                    let Some(nx) = cx.checked_add_signed(dx) else {
                        continue;
                    };
                    let Some(ny) = cy.checked_add_signed(dy) else {
                        continue;
                    };
                    if nx >= w || ny >= h {
                        continue;
                    }
                    let ni = ny * w + nx;
                    if comp[ni] == usize::MAX
                        && passable(loaded.map.tiles[ni], loaded.map.elevation[ni])
                    {
                        comp[ni] = cid;
                        queue.push_back((nx, ny));
                    }
                }
            }
        }
        groups.insert(comp[start]);
    }
    groups.len()
}

fn verify_map_metadata(spec: &RosterMapSpec, loaded: &LoadedMap) -> Result<(), String> {
    assert_eq!(
        loaded.metadata.name, spec.name,
        "{}: name mismatch",
        spec.id
    );
    assert_eq!(
        loaded
            .metadata
            .properties
            .get("rw_display_name")
            .map(String::as_str),
        Some(spec.rw_display_name.as_str()),
        "{}: rw_display_name property mismatch",
        spec.id
    );
    assert_eq!(loaded.map.width, spec.width, "{}: width mismatch", spec.id);
    assert_eq!(
        loaded.map.height, spec.height,
        "{}: height mismatch",
        spec.id
    );
    assert_eq!(loaded.map.biome, spec.biome, "{}: biome mismatch", spec.id);
    assert_eq!(
        loaded.metadata.max_players, spec.player_count,
        "{}: players mismatch",
        spec.id
    );
    assert_eq!(
        loaded.map.spawns.len(),
        spec.spawn_count,
        "{}: spawn count mismatch",
        spec.id
    );
    assert_eq!(
        loaded.map.spawns.len(),
        usize::from(spec.player_count),
        "{}: spawn count != player_count",
        spec.id
    );
    assert_eq!(
        loaded.metadata.symmetry_check, spec.symmetry_check,
        "{}: symmetry_check mismatch",
        spec.id
    );
    assert_eq!(
        loaded.metadata.naval_capable, spec.naval_capable,
        "{}: naval_capable mismatch",
        spec.id
    );
    assert_eq!(
        loaded.map.resource_nodes.len(),
        spec.resource_pool_count,
        "{}: resource node count mismatch",
        spec.id
    );
    if let Some(expected_units) = &spec.starting_units {
        assert_eq!(
            loaded
                .metadata
                .properties
                .get("starting_units")
                .map(String::as_str),
            Some(expected_units.as_str()),
            "{}: starting_units property mismatch",
            spec.id
        );
        assert!(
            loaded
                .metadata
                .properties
                .contains_key("extra_starting_units"),
            "{}: missing extra_starting_units property",
            spec.id
        );
    }

    let distinct_terrain: BTreeSet<TerrainKind> = loaded.map.tiles.iter().copied().collect();
    assert!(
        distinct_terrain.len() >= 4,
        "{}: map must contain rich tactical terrain variety (>= 4 kinds), got {:?}",
        spec.id,
        distinct_terrain
    );
    verify_terrain_quality(spec, loaded, &distinct_terrain)?;
    Ok(())
}

fn verify_hd_layers_and_landmarks(spec: &RosterMapSpec, loaded: &LoadedMap) -> Result<(), String> {
    let expected_tiles = usize::from(loaded.map.width) * usize::from(loaded.map.height);
    assert_eq!(
        loaded.map.elevation.len(),
        expected_tiles,
        "{}: elevation layer length mismatch",
        spec.id
    );
    let mut elev_tiers = BTreeSet::new();
    for (&tile, &e) in loaded.map.tiles.iter().zip(loaded.map.elevation.iter()) {
        assert!(
            e <= MAX_ELEVATION_TIER,
            "{}: elevation tier {e} exceeds MAX_ELEVATION_TIER ({MAX_ELEVATION_TIER})",
            spec.id
        );
        if tile == TerrainKind::MegastructureCliff {
            assert!(
                e == 2 || e == 4 || e == 5,
                "{}: MegastructureCliff must use elev=2 (Hover-passable cliff), elev=4 (tall OverCliff-only obstacle), or elev=5 (unclimbable large-rock), got {e}",
                spec.id
            );
        }
        elev_tiers.insert(e);
    }
    assert!(
        elev_tiers.len() >= 3,
        "{}: map must have non-trivial multi-tier elevation (>= 3 distinct tiers), got {elev_tiers:?}",
        spec.id
    );

    assert_eq!(
        loaded.map.road_mask.len(),
        expected_tiles,
        "{}: road_mask layer length mismatch",
        spec.id
    );
    let mut road_count = 0_usize;
    for (&road, &tile) in loaded.map.road_mask.iter().zip(loaded.map.tiles.iter()) {
        assert!(
            road <= MAX_ROAD_MASK,
            "{}: road_mask value {road} exceeds MAX_ROAD_MASK ({MAX_ROAD_MASK})",
            spec.id
        );
        if road > 0 {
            road_count += 1;
            assert!(
                matches!(
                    tile,
                    TerrainKind::IndustrialFloor | TerrainKind::AshSand | TerrainKind::AcidSwamp
                ),
                "{}: road_mask={road} placed on non-land tile {tile:?}",
                spec.id
            );
        }
    }
    assert!(
        road_count >= 25,
        "{}: map must include authored roads & spawn concrete pads (>= 25 tiles), got {road_count}",
        spec.id
    );
    verify_landmarks_and_raw_tmx(spec, loaded)
}

fn verify_landmarks_and_raw_tmx(spec: &RosterMapSpec, loaded: &LoadedMap) -> Result<(), String> {
    assert!(
        loaded.map.props.len() + loaded.map.trees.len() >= 10,
        "{}: map must contain >= 10 visual landmark props or live destructible trees, got props={} trees={}",
        spec.id,
        loaded.map.props.len(),
        loaded.map.trees.len()
    );
    for (pidx, prop) in loaded.map.props.iter().enumerate() {
        assert!(
            loaded.map.in_bounds(prop.tile),
            "{}: landmark prop {pidx} ({:?}) out of bounds at ({}, {})",
            spec.id,
            prop.kind,
            prop.tile.x,
            prop.tile.y
        );
        for (sidx, &spawn) in loaded.map.spawns.iter().enumerate() {
            let dx = prop.tile.x - spawn.x;
            let dy = prop.tile.y - spawn.y;
            assert!(
                dx * dx + dy * dy >= 9,
                "{}: landmark prop {pidx} ({:?}) at ({}, {}) intrudes on spawn {sidx} ({}, {}) clearing",
                spec.id,
                prop.kind,
                prop.tile.x,
                prop.tile.y,
                spawn.x,
                spawn.y
            );
        }
        for (ridx, &res) in loaded.map.resource_nodes.iter().enumerate() {
            let dx = prop.tile.x - res.x;
            let dy = prop.tile.y - res.y;
            assert!(
                dx * dx + dy * dy >= 4,
                "{}: landmark prop {pidx} ({:?}) at ({}, {}) intrudes on resource node {ridx} ({}, {})",
                spec.id,
                prop.kind,
                prop.tile.x,
                prop.tile.y,
                res.x,
                res.y
            );
        }
    }

    let tmx_raw = fs::read_to_string(&loaded.path).map_err(|e| {
        format!(
            "{}: failed to read raw TMX {}: {e}",
            spec.id,
            loaded.path.display()
        )
    })?;
    assert!(
        tmx_raw.contains("name=\"elevation\""),
        "{}: TMX file missing explicit <layer name=\"elevation\">",
        spec.id
    );
    assert!(
        tmx_raw.contains("name=\"roads\""),
        "{}: TMX file missing explicit <layer name=\"roads\">",
        spec.id
    );
    assert!(
        tmx_raw.contains("name=\"landmarks\""),
        "{}: TMX file missing explicit <objectgroup name=\"landmarks\">",
        spec.id
    );
    // Self-contained invariant: zero external tileset/image references in any map file.
    assert!(
        !tmx_raw.contains(".tsx") && !tmx_raw.contains(".png"),
        "{}: TMX file must be 100% self-contained (zero .tsx/.png references)",
        spec.id
    );
    Ok(())
}

fn verify_terrain_quality(
    spec: &RosterMapSpec,
    loaded: &LoadedMap,
    distinct_terrain: &BTreeSet<TerrainKind>,
) -> Result<(), String> {
    if spec.biome != BiomeKind::AcidWetlands {
        assert!(
            !distinct_terrain.contains(&TerrainKind::AcidSwamp),
            "{}: {:?} map must not contain out-of-place AcidSwamp tiles",
            spec.id,
            spec.biome
        );
    }
    verify_hd_layers_and_landmarks(spec, loaded)?;

    // Coastal shoreline transition check: DeepWater must NEVER orthogonally touch dry land
    // without an intervening ShallowWater shoreline buffer.
    let w = i32::from(loaded.map.width);
    let h = i32::from(loaded.map.height);
    let mut raw_coast_violations = 0_usize;
    for y in 0..h {
        for x in 0..w {
            if loaded.map.tile_at(TilePos::new(x, y)) == Some(TerrainKind::DeepWater) {
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    if let Some(adj) = loaded.map.tile_at(TilePos::new(x + dx, y + dy))
                        && matches!(
                            adj,
                            TerrainKind::IndustrialFloor
                                | TerrainKind::AshSand
                                | TerrainKind::MegastructureCliff
                                | TerrainKind::MoltenSlag
                                | TerrainKind::AcidSwamp
                                | TerrainKind::ResourceNode
                        )
                    {
                        raw_coast_violations += 1;
                        break;
                    }
                }
            }
        }
    }
    assert_eq!(
        raw_coast_violations, 0,
        "{}: found {raw_coast_violations} DeepWater tiles directly touching dry land without ShallowWater transition",
        spec.id
    );

    // Every spawn must have a clean 3x3 walkable land clearing around its Command Center tile.
    for (idx, &spawn) in loaded.map.spawns.iter().enumerate() {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let pos = TilePos::new(spawn.x + dx, spawn.y + dy);
                let tile = loaded.map.tile_at(pos);
                assert!(
                    matches!(
                        tile,
                        Some(
                            TerrainKind::IndustrialFloor
                                | TerrainKind::AshSand
                                | TerrainKind::Bridge
                                | TerrainKind::AcidSwamp
                                | TerrainKind::ResourceNode
                        )
                    ),
                    "{}: spawn {idx} 3x3 clearing blocked at ({}, {}) by {tile:?}",
                    spec.id,
                    pos.x,
                    pos.y
                );
            }
        }
    }

    // Every resource node must sit cleanly on TerrainKind::ResourceNode (never water/lava/cliff).
    for (idx, &res) in loaded.map.resource_nodes.iter().enumerate() {
        assert_eq!(
            loaded.map.tile_at(res),
            Some(TerrainKind::ResourceNode),
            "{}: resource node {idx} at ({}, {}) is not TerrainKind::ResourceNode",
            spec.id,
            res.x,
            res.y
        );
    }
    Ok(())
}

fn verify_multi_domain_connectivity(
    spec: &RosterMapSpec,
    loaded: &LoadedMap,
) -> Result<(), String> {
    let report = validate_loaded_map(loaded)
        .map_err(|e| format!("{}: validate_loaded_map error: {e}", spec.id))?;
    assert!(
        report.passed,
        "{}: validate_loaded_map failed (issues={:?})",
        spec.id, report.issues
    );
    assert!(
        report.all_spawns_passable,
        "{}: trapped/impassable spawn (issues={:?})",
        spec.id, report.issues
    );
    assert!(
        report.all_resources_in_bounds,
        "{}: out-of-bounds resource node",
        spec.id
    );
    assert!(report.air_connected, "{}: air disconnected", spec.id);

    let land_groups = count_spawn_components(loaded, |terrain, _| {
        rw_sim::pathing::is_passable(terrain, MoveDomain::Land)
    });
    assert_eq!(
        land_groups, spec.expected_land_groups,
        "{}: Land spawn component count mismatch (got {land_groups}, expected {})",
        spec.id, spec.expected_land_groups
    );
    assert_eq!(
        report.land_connected,
        spec.expected_land_groups == 1,
        "{}: PathingEngine land_connected ({}) disagrees with expected_land_groups={}",
        spec.id,
        report.land_connected,
        spec.expected_land_groups
    );

    let hover_groups = count_spawn_components(loaded, |t, e| {
        t != TerrainKind::MoltenSlag && !(t == TerrainKind::MegastructureCliff && e >= 4)
    });
    assert_eq!(
        hover_groups, spec.expected_hover_groups,
        "{}: Hover spawn component count mismatch (got {hover_groups}, expected {})",
        spec.id, spec.expected_hover_groups
    );
    assert_eq!(
        report.hover_connected,
        spec.expected_hover_groups == 1,
        "{}: PathingEngine hover_connected ({}) disagrees with expected_hover_groups={}",
        spec.id,
        report.hover_connected,
        spec.expected_hover_groups
    );

    let overcliff_groups = count_spawn_components(loaded, |t, _| {
        !matches!(
            t,
            TerrainKind::MoltenSlag | TerrainKind::DeepWater | TerrainKind::ShallowWater
        )
    });
    assert_eq!(
        overcliff_groups, spec.expected_overcliff_groups,
        "{}: OverCliff spawn component count mismatch (got {overcliff_groups}, expected {})",
        spec.id, spec.expected_overcliff_groups
    );

    if spec.air_only_divide {
        assert!(
            !report.land_connected && !report.hover_connected,
            "{}: Air-only lava divide map must NOT be Land or Hover connected across lava walls",
            spec.id
        );
    }
    if spec.naval_all_connected {
        assert!(
            report.naval_connected,
            "{}: single-sea naval map must be mutually Naval-connected across all spawns",
            spec.id
        );
    }
    if spec.id == "hercules_bastion" {
        assert_eq!(report.min_extractors_per_spawn, 1);
        assert_eq!(report.max_extractors_per_spawn, 4);
    } else if spec.id == "sandstorm_basin" {
        assert_eq!(report.min_extractors_per_spawn, 0);
        assert_eq!(report.max_extractors_per_spawn, 0);
    }
    Ok(())
}

fn verify_single_map(spec: &RosterMapSpec, loaded: &LoadedMap) -> Result<(), String> {
    verify_map_metadata(spec, loaded)?;
    verify_multi_domain_connectivity(spec, loaded)?;

    if !spec.air_only_divide && spec.expected_land_groups == 1 {
        let mut pathing = PathingEngine::new(&loaded.map);
        let anchor = loaded.map.spawns[0];
        for (idx, &other) in loaded.map.spawns.iter().enumerate().skip(1) {
            let routes =
                pathing.score_candidate_routes(MoveDomain::Amphibious, TeamId(0), anchor, other);
            let reachable = routes
                .iter()
                .find(|r| r.policy == RoutePolicy::Direct)
                .is_some_and(|r| r.reachable);
            assert!(
                reachable,
                "{}: spawns 0 and {idx} must be Amphibious-connected (primary_domains={:?})",
                spec.id, spec.primary_domains
            );
        }
    }

    Ok(())
}

#[test]
fn maps_dir_matches_roster_1_to_1_across_all_biomes_and_player_tiers() -> Result<(), String> {
    let root = repo_root();
    let roster = load_maps_roster(&root.join("tests/parity/specs/maps_roster.toml"))?;
    let maps_dir = root.join("maps");
    let loaded_maps =
        load_all_maps(&maps_dir).map_err(|e| format!("load_all_maps(maps/) failed: {e}"))?;

    assert_eq!(
        roster.total_maps, 48,
        "expected complete 48-map skirmish roster"
    );
    assert_eq!(
        loaded_maps.len(),
        roster.total_maps,
        "expected exact 1-to-1 count between maps/*.tmx ({}) and maps_roster.toml ({})",
        loaded_maps.len(),
        roster.total_maps
    );

    let roster_ids: BTreeSet<&str> = roster.maps.iter().map(|m| m.id.as_str()).collect();
    let disk_ids: BTreeSet<&str> = loaded_maps.iter().map(|m| m.metadata.id.as_str()).collect();
    assert_eq!(
        roster_ids.len(),
        roster.total_maps,
        "duplicate map ids found in maps_roster.toml"
    );
    assert_eq!(
        disk_ids, roster_ids,
        "maps/*.tmx ids must match maps_roster.toml 1-to-1 with zero stale/orphan files"
    );
    assert!(
        !disk_ids.contains("quad_divide"),
        "quad_divide.tmx must be absent from 48-map skirmish roster"
    );

    let mut biomes_seen = BTreeSet::new();
    let mut player_tier_counts: BTreeMap<u8, usize> = BTreeMap::new();
    for loaded in &loaded_maps {
        biomes_seen.insert(loaded.metadata.biome);
        *player_tier_counts
            .entry(loaded.metadata.max_players)
            .or_insert(0) += 1;
    }

    for biome in [
        BiomeKind::NeonRidge,
        BiomeKind::AshDesert,
        BiomeKind::SlagCaldera,
        BiomeKind::AcidWetlands,
        BiomeKind::DarkArchipelago,
        BiomeKind::ToxicHighlands,
    ] {
        assert!(
            biomes_seen.contains(&biome),
            "biome {biome:?} missing from 48-map roster"
        );
    }

    assert_eq!(player_tier_counts.get(&2).copied(), Some(9));
    assert_eq!(player_tier_counts.get(&3).copied(), Some(2));
    assert_eq!(player_tier_counts.get(&4).copied(), Some(10));
    assert_eq!(player_tier_counts.get(&6).copied(), Some(3));
    assert_eq!(player_tier_counts.get(&8).copied(), Some(15));
    assert_eq!(player_tier_counts.get(&10).copied(), Some(9));

    let reloaded = load_all_maps(&maps_dir).map_err(|e| format!("reload maps failed: {e}"))?;
    for (a, b) in loaded_maps.iter().zip(reloaded.iter()) {
        assert_eq!(a.metadata.id, b.metadata.id);
        assert_eq!(a.content_hash, b.content_hash);
    }
    Ok(())
}

#[test]
fn all_48_skirmish_maps_pass_integrity_elevation_and_multi_domain_pathing() -> Result<(), String> {
    let root = repo_root();
    let roster = load_maps_roster(&root.join("tests/parity/specs/maps_roster.toml"))?;
    let maps_dir = root.join("maps");
    let loaded_maps =
        load_all_maps(&maps_dir).map_err(|e| format!("load_all_maps(maps/) failed: {e}"))?;
    let by_id: BTreeMap<&str, &LoadedMap> = loaded_maps
        .iter()
        .map(|m| (m.metadata.id.as_str(), m))
        .collect();

    // Verify extreme map dimensions & fixed biomes are intact.
    for (id, exp_w, exp_h) in [
        ("many_islands_large", 350_u16, 350_u16),
        ("enclosed_island", 330, 330),
        ("six_way_straits", 270, 80),
        ("coastline_eight", 270, 110),
    ] {
        let loaded = *by_id.get(id).ok_or_else(|| format!("missing map '{id}'"))?;
        assert_eq!((loaded.map.width, loaded.map.height), (exp_w, exp_h));
    }
    for (id, exp_biome) in [
        ("dune_arena", BiomeKind::DarkArchipelago),
        ("central_lake", BiomeKind::AshDesert),
        ("small_island", BiomeKind::ToxicHighlands),
        ("depth_charges", BiomeKind::ToxicHighlands),
        ("four_atolls", BiomeKind::ToxicHighlands),
        ("tornado_eye", BiomeKind::ToxicHighlands),
    ] {
        let loaded = *by_id.get(id).ok_or_else(|| format!("missing map '{id}'"))?;
        assert_eq!(loaded.map.biome, exp_biome);
    }

    // Verify custom starting army deltas parse cleanly into `MapData::extra_starting_units`
    // (additive on top of the canonical `Default` preset 1 CC + 1 builder -> 3 builders on dune_arena, 2 on nuclear_war).
    let beach = *by_id
        .get("dune_arena")
        .ok_or_else(|| String::from("missing dune_arena"))?;
    assert_eq!(
        beach.map.extra_starting_units,
        vec![
            (String::from("builder"), 2),
            (String::from("landing_craft"), 2),
            (String::from("sea_factory_t1"), 1),
        ]
    );
    let nuke_war = *by_id
        .get("nuclear_war")
        .ok_or_else(|| String::from("missing nuclear_war"))?;
    assert_eq!(
        nuke_war.map.extra_starting_units,
        vec![(String::from("builder"), 1)]
    );

    let mut air_only_ids = BTreeSet::new();
    for spec in &roster.maps {
        let loaded = *by_id
            .get(spec.id.as_str())
            .ok_or_else(|| format!("missing map '{}.tmx'", spec.id))?;
        verify_single_map(spec, loaded)?;
        if spec.air_only_divide {
            air_only_ids.insert(spec.id.as_str());
        }
    }

    let expected_air_only: BTreeSet<&str> = [
        "interlocked_large",
        "enclosed_island",
        "huge_subdivide",
        "lava_bio_grid",
        "lava_divide",
        "magma_rift",
    ]
    .into_iter()
    .collect();
    assert_eq!(
        air_only_ids, expected_air_only,
        "exact 6 Air-only lava divide maps must match expected roster"
    );
    Ok(())
}

#[test]
fn all_48_skirmish_maps_authored_starting_units_match_roster() -> Result<(), String> {
    let loaded_maps = load_all_maps(&repo_root().join("maps"))
        .map_err(|e| format!("failed to load maps/: {e}"))?;
    assert_eq!(loaded_maps.len(), 48);

    let mut total_authored = 0_usize;
    let mut by_id: BTreeMap<&str, &LoadedMap> = BTreeMap::new();
    for lm in &loaded_maps {
        by_id.insert(lm.metadata.id.as_str(), lm);
        let units = &lm.map.authored_starting_units;
        assert!(
            !units.is_empty(),
            "{}: missing <objectgroup name=\"starting_units\">",
            lm.metadata.id
        );
        total_authored += units.len();

        let mut cc_seen = vec![false; lm.map.spawns.len()];
        for u in units {
            let slot_idx = usize::from(u.slot);
            assert!(
                slot_idx < lm.map.spawns.len(),
                "{}: authored starting unit slot {} out of range (spawns={})",
                lm.metadata.id,
                u.slot,
                lm.map.spawns.len()
            );
            assert!(
                u.tile.x >= 0
                    && u.tile.y >= 0
                    && u16::try_from(u.tile.x).unwrap_or(u16::MAX) < lm.map.width
                    && u16::try_from(u.tile.y).unwrap_or(u16::MAX) < lm.map.height,
                "{}: authored unit '{}' tile {:?} out of map bounds",
                lm.metadata.id,
                u.unit_type,
                u.tile
            );
            if u.is_command_center_marker {
                assert_eq!(
                    u.tile, lm.map.spawns[slot_idx],
                    "{}: CC marker for slot {} must match map.spawns[slot]",
                    lm.metadata.id, u.slot
                );
                cc_seen[slot_idx] = true;
            }
        }
        assert!(
            cc_seen.iter().all(|&seen| seen),
            "{}: every spawn slot must have an authored command_center marker",
            lm.metadata.id
        );
    }
    assert_eq!(
        total_authored, 598,
        "all 48 skirmish maps must contain the exact 598 authored starting units"
    );

    // Spot-check exact authored opening placements on representative maps.
    let crossing = by_id["crossing_six"];
    let slot0_builder = crossing
        .map
        .authored_starting_units
        .iter()
        .find(|u| u.slot == 0 && u.is_builder_marker)
        .expect("crossing_six slot 0 builder");
    assert_eq!(slot0_builder.tile, TilePos::new(122, 69));

    let dune = by_id["dune_arena"];
    let dune_slot0: Vec<&str> = dune
        .map
        .authored_starting_units
        .iter()
        .filter(|u| u.slot == 0)
        .map(|u| u.unit_type.as_str())
        .collect();
    assert!(dune_slot0.contains(&"command_center"));
    assert!(dune_slot0.contains(&"sea_factory_t1"));
    assert_eq!(
        dune_slot0.iter().filter(|&&t| t == "landing_craft").count(),
        2
    );
    assert_eq!(dune_slot0.iter().filter(|&&t| t == "builder").count(), 3);
    Ok(())
}

#[test]
fn all_48_skirmish_maps_authored_trees_match_roster() -> Result<(), TmxError> {
    let expected = BTreeMap::from([
        ("archipelago_eight", 48),
        ("central_atoll", 196),
        ("central_lake", 20),
        ("coastline_eight", 196),
        ("crossing_six", 136),
        ("dune_arena", 477),
        ("enclosed_island", 85),
        ("fire_bridge", 213),
        ("grand_bridgehead", 206),
        ("hercules_bastion", 250),
        ("highland_chokes", 286),
        ("huge_subdivide", 18),
        ("isle_ring", 62),
        ("king_of_the_middle", 129),
        ("kingdoms_realm", 128),
        ("lava_bio_grid", 36),
        ("lava_divide", 40),
        ("magma_island", 158),
        ("magma_rift", 141),
        ("manipulation_basin", 153),
        ("many_islands_large", 120),
        ("random_islands", 55),
        ("sandstorm_basin", 4),
        ("six_way_straits", 163),
        ("sunken_marsh", 349),
        ("tornado_eye", 140),
        ("twin_bridges", 252),
        ("twin_continents", 9),
        ("twin_super_islands", 231),
        ("two_sides_remake", 18),
        ("valley_arena", 423),
        ("volcano_island", 116),
    ]);
    let maps = load_all_maps(&repo_root().join("maps"))?;
    assert_eq!(maps.len(), 48);
    let mut counts = BTreeMap::new();
    let mut variants = BTreeMap::new();
    let mut placements = blake3::Hasher::new();
    for loaded in &maps {
        let id = loaded.metadata.id.as_str();
        let map = &loaded.map;
        if map.trees.is_empty() {
            continue;
        }
        counts.insert(id, map.trees.len());
        assert_eq!(map.trees, load_tmx_map(&loaded.path)?.map.trees, "{id}");
        assert_eq!(
            (
                loaded.metadata.tile_width_px,
                loaded.metadata.tile_height_px
            ),
            (20, 20)
        );

        // Pin every location and variant in spawn order, including maps whose
        // markers span multiple layers. Unspecified variants use 255 here.
        placements.update(id.as_bytes());
        placements.update(&[0]);
        let mut occupied = BTreeSet::new();
        for tree in &map.trees {
            let tile = map.world_to_tile(tree.pos);
            assert!(map.in_bounds(tile), "{id} tree outside map at {tile:?}");
            assert!(occupied.insert(tile), "{id} duplicate tree at {tile:?}");
            assert_eq!(tree.pos, map.tile_to_world_center(tile), "{id} at {tile:?}");
            assert_eq!(tree.tree_type, 1, "{id} at {tile:?}");
            *variants.entry(tree.sub_type).or_insert(0) += 1;
            placements.update(&tile.x.to_le_bytes());
            placements.update(&tile.y.to_le_bytes());
            placements.update(&[tree.tree_type, tree.sub_type.unwrap_or(u8::MAX)]);
        }
    }
    assert_eq!(counts.len(), 32);
    assert_eq!(counts.values().sum::<usize>(), 4_858);
    assert_eq!(counts, expected);
    assert_eq!(
        variants,
        BTreeMap::from([
            (None, 4_030),
            (Some(0), 326),
            (Some(1), 61),
            (Some(2), 294),
            (Some(3), 60),
            (Some(4), 87),
        ])
    );
    assert_eq!(
        placements.finalize().to_hex().as_str(),
        "35db624bafe4fd015925866274ed3613be22c07c4394f64456cb2fd45d38d70c"
    );
    Ok(())
}

fn tree_fixture(groups: &str) -> Result<LoadedMap, TmxError> {
    parse_tmx_str(
        &format!(
            r#"<map width="2" height="2" tilewidth="32" tileheight="16">
                <layer name="terrain"><data encoding="csv">1,1,1,1</data></layer>
                <objectgroup name="landmarks"><object type="tree" x="16" y="8"/></objectgroup>
                {groups}
            </map>"#
        ),
        "tree_fixture",
    )
}

#[test]
fn tree_points_keep_subtile_positions_separate_from_units_and_props() -> Result<(), TmxError> {
    let empty = tree_fixture("")?;
    assert_eq!(empty.map.trees, []);
    assert_eq!(empty.map.props[0].kind, MapPropKind::BroadleafTree);

    let mut loaded = tree_fixture(
        r#"<objectgroup name="trees">
            <object x="48" y="24"/>
            <object x="8" y="12"><properties>
                <property name="tree_type" type="int" value="2"/>
                <property name="sub_type" type="int" value="3"/>
            </properties></object>
        </objectgroup>
        <objectgroup name="units">
            <object x="16" y="8"><properties>
                <property name="unit" value="tree"/>
                <property name="type" value="1.0"/>
            </properties></object>
        </objectgroup>
        <objectgroup name="starting_units">
            <object type="tree" x="32" y="16"/>
            <object type="builder" x="0" y="0"/>
        </objectgroup>"#,
    )?;
    assert_eq!(loaded.map.props, empty.map.props);
    assert_eq!(loaded.map.authored_starting_units.len(), 1);
    assert_eq!(loaded.map.authored_starting_units[0].unit_type, "builder");
    assert_eq!(
        loaded.map.trees,
        [
            MapTreePlacement {
                pos: Vec2Fx::new(Fixed::from_ratio(3, 2), Fixed::from_ratio(3, 2)),
                tree_type: 1,
                sub_type: None,
            },
            MapTreePlacement {
                pos: Vec2Fx::new(Fixed::from_ratio(1, 4), Fixed::from_ratio(3, 4)),
                tree_type: 2,
                sub_type: Some(3),
            },
            MapTreePlacement {
                pos: Vec2Fx::new(Fixed::HALF, Fixed::HALF),
                tree_type: 1,
                sub_type: Some(0),
            },
            MapTreePlacement {
                pos: Vec2Fx::from_ints(1, 1),
                tree_type: 1,
                sub_type: None,
            },
        ]
    );
    assert_eq!(loaded.map.content_hash(), loaded.content_hash);
    loaded.map.trees[2].sub_type = None;
    assert_ne!(loaded.map.content_hash(), loaded.content_hash);
    Ok(())
}

#[test]
fn invalid_tree_families_and_variants_are_rejected() {
    for kind in ["3", "1.5", "1.x", "1.2.3"] {
        let groups = format!(
            r#"<objectgroup name="trees"><object x="16" y="8">
                <properties><property name="type" value="{kind}"/></properties>
            </object></objectgroup>"#
        );
        assert!(
            matches!(tree_fixture(&groups), Err(TmxError::InvalidProperty { .. })),
            "{kind}"
        );
    }
}

#[test]
fn programmatic_and_legacy_maps_default_to_no_trees() {
    let map = MapData::flat_industrial(2, 2);
    assert_eq!(map.trees, []);
    let mut legacy = toml::Value::try_from(&map).unwrap();
    legacy.as_table_mut().unwrap().remove("trees");
    assert_eq!(legacy.try_into::<MapData>().unwrap(), map);
}
