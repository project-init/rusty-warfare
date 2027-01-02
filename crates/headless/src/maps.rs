//! Shared headless map identities, selection and validation.
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use rw_modding::LoadedModPack;
use rw_net::hex32;
use rw_sim::tmx::{LoadedMap, MapValidationReport, TmxError, load_tmx_map};
use rw_sim::{MapData, PathingEngine};
use rw_types::{MoveDomain, TerrainKind, TilePos};
use serde_json::{Value, json};

use crate::paths;

pub(crate) struct Entry {
    pub id: String,
    pub mod_id: Option<String>,
    pub loaded: Result<LoadedMap, String>,
    path: PathBuf,
}

fn valid_map_segment(part: &str) -> bool {
    !part.trim().is_empty()
        && !part.starts_with('.')
        && !part.contains("..")
        && !part
            .chars()
            .any(|c| c == '\0' || c.is_control() || matches!(c, '/' | '\\' | ':'))
}

fn valid_mod_subpath(path: &str) -> bool {
    !path.is_empty()
        && !path.starts_with('/')
        && !path.ends_with('/')
        && path.split('/').all(valid_map_segment)
}

/// Validates an already-canonical map catalog ID WITHOUT stripping `.tmx` suffixes or folding
/// ASCII case, preserving distinct paths like `pack:a/arena` vs `pack:a/arena.tmx` (`P1-28`).
pub(crate) fn validate_canonical_id(id: &str) -> Result<&str, String> {
    let valid = match id.split_once(':') {
        Some((package, name)) => valid_map_segment(package) && valid_mod_subpath(name),
        None => valid_map_segment(id),
    };
    if !valid {
        return Err(format!(
            "invalid map_id '{id}': expected a map name or package:name"
        ));
    }
    Ok(id)
}

fn strip_tmx_suffix(id: &str) -> Option<&str> {
    let prefix_len = id.len().checked_sub(4)?;
    id.is_char_boundary(prefix_len)
        .then(|| id.split_at(prefix_len))
        .filter(|(_, ext)| ext.eq_ignore_ascii_case(".tmx"))
        .map(|(stem, _)| stem)
}

// Names are lookup keys only. Resolve paths exclusively from directory entries.
pub(crate) fn normalize_id(id: &str) -> Result<&str, String> {
    let slug = strip_tmx_suffix(id).unwrap_or(id);
    validate_canonical_id(slug)
}

impl Entry {
    fn new(
        id: String,
        mod_id: Option<String>,
        path: PathBuf,
        loaded: Result<LoadedMap, String>,
    ) -> Self {
        let canonical = validate_canonical_id(&id).and_then(|key| {
            if key.contains(':') != mod_id.is_some() {
                return Err(format!("unexpected map namespace in '{key}'"));
            }
            Ok(key.to_owned())
        });
        let (id, loaded) = match canonical {
            Ok(key) => (key, loaded),
            Err(err) => (id, Err(err)),
        };
        Self {
            id,
            mod_id,
            loaded,
            path,
        }
    }

    pub fn source(&self) -> String {
        self.mod_id
            .as_ref()
            .map_or_else(|| "maps".into(), |id| format!("mod:{id}"))
    }
}

#[derive(Default)]
pub(crate) struct MapIndex {
    entries: Vec<Entry>,
    errors: Vec<String>,
}

fn load(path: &Path) -> Result<LoadedMap, String> {
    let meta = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err("expected a regular TMX file".into());
    }
    load_tmx_map(path).map_err(|e| e.to_string())
}

impl MapIndex {
    pub fn installed(dir: Option<&Path>, pack: Option<&LoadedModPack>) -> Self {
        let mut index = Self::default();
        if let Some(dir) = dir
            .map(Path::to_owned)
            .or_else(paths::env_maps_dir)
            .or_else(|| paths::discover_maps_dir(None))
        {
            index.stock(&dir);
        }
        if let Some(pack) = pack {
            index.bundled(pack);
        }
        index
    }

    pub fn stock(&mut self, dir: &Path) {
        self.scan_stock_dir(dir, None);
        for (subdir, fallback_cat) in [
            ("survival", rw_sim::MapCategory::Survival),
            ("challenge", rw_sim::MapCategory::Challenge),
            ("campaign", rw_sim::MapCategory::Campaign),
        ] {
            let sub_path = dir.join(subdir);
            match fs::symlink_metadata(&sub_path) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    self.errors.push(format!(
                        "{}: refusing to follow symlinked scenario directory",
                        sub_path.display()
                    ));
                }
                Ok(meta) if meta.is_dir() => {
                    self.scan_stock_dir(&sub_path, Some(fallback_cat));
                }
                Ok(_) | Err(_) => {}
            }
        }
    }

    fn scan_stock_dir(&mut self, dir: &Path, fallback_category: Option<rw_sim::MapCategory>) {
        let mut files = Vec::new();
        match fs::read_dir(dir) {
            Ok(items) => {
                for item in items {
                    match item {
                        Ok(f)
                            if f.path()
                                .extension()
                                .is_some_and(|e| e.eq_ignore_ascii_case("tmx")) =>
                        {
                            files.push(f.path());
                        }
                        Ok(_) => {}
                        Err(err) => self.errors.push(format!("{}: {err}", dir.display())),
                    }
                }
            }
            Err(err) => self.errors.push(format!("{}: {err}", dir.display())),
        }
        files.sort();
        for path in files {
            let mut loaded = load(&path);
            if let (Ok(lm), Some(cat)) = (&mut loaded, fallback_category)
                && lm.metadata.category == rw_sim::MapCategory::Skirmish
            {
                lm.metadata.category = cat;
            }
            let id = match &loaded {
                Ok(lm) => lm.metadata.id.clone(),
                Err(_) => path
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
            };
            self.entries.push(Entry::new(id, None, path, loaded));
        }
    }

    pub fn bundled(&mut self, pack: &LoadedModPack) {
        for m in &pack.mod_maps {
            self.entries.push(Entry::new(
                m.map_id.clone(),
                Some(m.mod_id.clone()),
                m.path.clone(),
                load(&m.path),
            ));
        }
    }

    fn duplicates(&self) -> BTreeSet<String> {
        let mut seen = BTreeSet::new();
        self.entries
            .iter()
            .map(|e| e.id.clone())
            .filter(|id| !seen.insert(id.clone()))
            .collect()
    }

    fn unique_entries(self) -> Result<Vec<Entry>, String> {
        if !self.errors.is_empty() {
            return Err(self.errors.join("; "));
        }
        if let Some(id) = self.duplicates().first() {
            return Err(format!("duplicate map id '{id}'"));
        }
        Ok(self.entries)
    }

    pub fn entries_for_hash_lookup(self) -> Vec<Entry> {
        self.entries
    }

    pub fn catalog(self) -> Result<Vec<Value>, String> {
        let mut entries = self.unique_entries()?;
        entries.sort_by(|a, b| a.id.cmp(&b.id));
        let mut out = Vec::with_capacity(entries.len());
        for entry in entries {
            let source = entry.source();
            match entry.loaded {
                Ok(lm) => {
                    let scenario = lm.map.scenario.as_ref();
                    let objective_count = scenario.map_or(0, |sc| {
                        sc.triggers
                            .iter()
                            .filter(|t| {
                                matches!(t.kind, rw_sim::ScenarioTriggerKind::Objective { .. })
                            })
                            .count()
                    });
                    out.push(json!({
                        "id": entry.id,
                        "name": lm.metadata.name,
                        "category": lm.metadata.category.as_str(),
                        "source": source,
                        "width": lm.map.width,
                        "height": lm.map.height,
                        "biome": lm.map.biome,
                        "max_players": lm.metadata.max_players,
                        "resource_node_count": lm.map.resource_nodes.len(),
                        "scenario_type": scenario.and_then(|s| s.map_type.as_deref()),
                        "intro_text": scenario.and_then(|s| s.intro_text.as_deref()),
                        "has_triggers": scenario.is_some_and(|s| !s.triggers.is_empty()),
                        "objective_count": objective_count,
                        "map_hash_hex": hex32(&lm.content_hash)
                    }));
                }
                Err(err) => {
                    tracing::warn!(
                        map_id = %entry.id,
                        path = %entry.path.display(),
                        error = %err,
                        "skipping invalid TMX map during catalog discovery"
                    );
                }
            }
        }
        Ok(out)
    }

    // Exact canonical IDs always outrank filename `.tmx` suffix aliases, case-folded aliases,
    // and bare package/file stems. A failed or ambiguous lookup must never enable synthetic terrain.
    pub fn resolve(self, id: &str) -> Result<Option<Entry>, String> {
        if !self.errors.is_empty() {
            return Err(self.errors.join("; "));
        }
        let duplicates = self.duplicates();
        let finish = |matches: Vec<Entry>| -> Result<Option<Entry>, String> {
            if matches.len() > 1 || matches.first().is_some_and(|e| duplicates.contains(&e.id)) {
                return Err(format!("ambiguous map id '{id}'"));
            }
            Ok(matches.into_iter().next())
        };

        // 1. Exact canonical case-sensitive ID match (preserves `pack:a/arena.tmx` vs `pack:a/arena`).
        if self.entries.iter().any(|e| e.id == id) {
            let matches: Vec<Entry> = self.entries.into_iter().filter(|e| e.id == id).collect();
            return finish(matches);
        }

        // 2. Exact match after stripping one user-supplied `.tmx` filename suffix alias.
        let stripped = strip_tmx_suffix(id);
        if let Some(alias) = stripped
            && self.entries.iter().any(|e| e.id == alias)
        {
            let matches: Vec<Entry> = self.entries.into_iter().filter(|e| e.id == alias).collect();
            return finish(matches);
        }

        // 3. Case-insensitive ID match (preferring raw `id`, then suffix-stripped alias).
        if self.entries.iter().any(|e| e.id.eq_ignore_ascii_case(id)) {
            let matches: Vec<Entry> = self
                .entries
                .into_iter()
                .filter(|e| e.id.eq_ignore_ascii_case(id))
                .collect();
            return finish(matches);
        }
        if let Some(alias) = stripped
            && self
                .entries
                .iter()
                .any(|e| e.id.eq_ignore_ascii_case(alias))
        {
            let matches: Vec<Entry> = self
                .entries
                .into_iter()
                .filter(|e| e.id.eq_ignore_ascii_case(alias))
                .collect();
            return finish(matches);
        }

        // 4. Bare filename stem / mod-relative suffix aliases (rejecting ambiguous matches).
        let lookup = stripped.unwrap_or(id);
        let matches: Vec<Entry> = self
            .entries
            .into_iter()
            .filter(|e| {
                if e.mod_id.is_none() {
                    e.path
                        .file_stem()
                        .is_some_and(|stem| stem.eq_ignore_ascii_case(lookup))
                } else {
                    e.id.split_once(':')
                        .is_some_and(|(_, stem)| stem.eq_ignore_ascii_case(lookup))
                }
            })
            .collect();
        finish(matches)
    }

    pub fn checks(
        &self,
    ) -> impl Iterator<Item = (&Entry, Option<MapValidationReport>, Vec<String>)> {
        let duplicates = self.duplicates();
        self.entries.iter().map(move |entry| {
            let mut issues = Vec::new();
            if duplicates.contains(&entry.id) {
                issues.push(format!("duplicate map id '{}'", entry.id));
            }
            let report = match &entry.loaded {
                Ok(lm) => match validate_loaded_map(lm) {
                    Ok(r) => {
                        issues.extend(r.issues.clone());
                        Some(r)
                    }
                    Err(err) => {
                        issues.push(err.to_string());
                        None
                    }
                },
                Err(err) => {
                    issues.push(err.clone());
                    None
                }
            };
            (entry, report, issues)
        })
    }

    pub fn validate(&self, dir: &Path, require_maps: bool) -> (bool, Value, Vec<String>) {
        let mut errors = self.errors.clone();
        if require_maps && self.entries.is_empty() {
            errors.push(format!("no TMX maps found in '{}'", dir.display()));
        }
        let mut passed = 0;
        let mut reports = Vec::new();
        for (entry, report, issues) in self.checks() {
            if issues.is_empty() && report.as_ref().is_some_and(|r| r.passed) {
                passed += 1;
            }
            errors.extend(
                issues
                    .iter()
                    .map(|issue| format!("{} ({}): {issue}", entry.id, entry.path.display())),
            );
            reports.push(json!({
                "id": entry.id, "path": entry.path, "source": entry.source(),
                "content_hash_hex": entry.loaded.as_ref().ok().map(|lm|hex32(&lm.content_hash)),
                "report": report, "errors": issues
            }));
        }
        let valid = errors.is_empty() && passed == reports.len();
        let report = json!({
            "maps_dir": dir, "valid": valid, "map_count": reports.len(),
            "passed_count": passed, "failed_count": reports.len()-passed,
            "maps": reports, "errors": errors
        });
        (valid, report, errors)
    }
}

fn validate_loaded_map(loaded: &LoadedMap) -> Result<MapValidationReport, TmxError> {
    let mut report = rw_sim::tmx::validate_loaded_map(loaded)?;
    if loaded.map.tiles.contains(&TerrainKind::Bridge) {
        report.naval_connected = shared_sea(&loaded.map);
    }
    Ok(report)
}

// Use the same square coast window as the TMX validator. Four-neighbor
// flood fill exactly matches naval routing, which forbids cutting corners.
// Check each sea separately so an isolated pond cannot hide a shared coast.
fn shared_sea(map: &MapData) -> bool {
    const COAST_RADIUS: i32 = 48;
    if map.spawns.len() < 2 {
        return false;
    }
    let pathing = PathingEngine::new(map);
    let mut visited = vec![false; map.tiles.len()];
    let mut stack = Vec::new();
    let mut reached = vec![false; map.spawns.len()];
    for y in 0..i32::from(map.height) {
        for x in 0..i32::from(map.width) {
            let start = TilePos::new(x, y);
            let mut visit = |tile: TilePos| {
                let idx = map.tile_index(tile)?;
                if std::mem::replace(&mut visited[idx], true) {
                    return None;
                }
                pathing
                    .is_terrain_passable_ext(tile, MoveDomain::Naval, false)
                    .then_some(tile)
            };
            let Some(start) = visit(start) else {
                continue;
            };
            reached.fill(false);
            stack.push(start);
            while let Some(tile) = stack.pop() {
                for (flag, spawn) in reached.iter_mut().zip(&map.spawns) {
                    *flag |= (tile.x - spawn.x).abs() <= COAST_RADIUS
                        && (tile.y - spawn.y).abs() <= COAST_RADIUS;
                }
                if reached.iter().all(|&hit| hit) {
                    return true;
                }
                for (dx, dy) in [(0, 1), (0, -1), (1, 0), (-1, 0)] {
                    if let Some(next) = visit(TilePos::new(tile.x + dx, tile.y + dy)) {
                        stack.push(next);
                    }
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn naval_coasts_share_water_under_bridges_but_not_dry_banks() {
        let mut map = MapData::flat_industrial(180, 180);
        map.spawns = vec![TilePos::new(15, 44), TilePos::new(164, 135)];
        for (width, kind, connected) in [
            (0, TerrainKind::DeepWater, true),
            (1, TerrainKind::Bridge, true),
            (3, TerrainKind::Bridge, true),
            (7, TerrainKind::Bridge, true),
            (3, TerrainKind::IndustrialFloor, false),
        ] {
            for y in 56..124 {
                for x in 0..180 {
                    let terrain = if (x - 90_i32).abs() * 2 < width {
                        kind
                    } else {
                        TerrainKind::DeepWater
                    };
                    assert!(map.set_tile(TilePos::new(x, y), terrain));
                }
            }
            assert_eq!(shared_sea(&map), connected, "{width} {kind:?}");
        }
    }

    #[test]
    fn a0158_mod_map_ids_preserve_sibling_folders_and_reject_traversal() {
        assert_eq!(normalize_id("pack:arena").unwrap(), "pack:arena");
        assert_eq!(
            normalize_id("pack:folder_a/arena.tmx").unwrap(),
            "pack:folder_a/arena"
        );
        assert_eq!(
            normalize_id("pack:folder_b/arena").unwrap(),
            "pack:folder_b/arena"
        );
        assert!(normalize_id("pack:../arena").is_err());
        assert!(normalize_id("pack:/arena").is_err());
        assert!(normalize_id("pack:folder//arena").is_err());
        assert!(normalize_id("stock/arena").is_err());
    }

    #[test]
    fn p1_28_m14_canonical_ids_preserve_tmx_case_unicode_and_catalog_isolates_corrupt_maps() {
        // Canonical validation preserves already-canonical `.tmx` suffix (e.g. from `arena.tmx.tmx`),
        // preserves subpath case, and supports non-ASCII folder names while rejecting traversal.
        assert_eq!(
            validate_canonical_id("pack:a/arena.tmx").unwrap(),
            "pack:a/arena.tmx"
        );
        assert_eq!(
            validate_canonical_id("pack:a/arena").unwrap(),
            "pack:a/arena"
        );
        assert_eq!(
            validate_canonical_id("pack:Alpha/Arena").unwrap(),
            "pack:Alpha/Arena"
        );
        assert_eq!(
            validate_canonical_id("pack:café/戦場").unwrap(),
            "pack:café/戦場"
        );
        assert!(validate_canonical_id("pack:../escape").is_err());
        assert!(validate_canonical_id("pack:a\\b").is_err());

        // Create a temporary maps directory containing one valid TMX and one corrupt TMX.
        let dir = std::env::temp_dir().join(format!("rw_maps_p1_28_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let valid_src = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .unwrap()
            .join("maps/central_lake.tmx");
        std::fs::copy(&valid_src, dir.join("valid_arena.tmx")).unwrap();
        std::fs::write(dir.join("broken_corrupt.tmx"), b"<map><unclosed").unwrap();

        // MapIndex::catalog() must isolate the corrupt map instead of aborting the entire catalog.
        let mut idx = MapIndex::default();
        idx.stock(&dir);
        let entries = idx
            .catalog()
            .expect("catalog must isolate individual corrupt TMX files");
        assert!(
            entries.iter().any(|e| e["id"] == "central_lake"),
            "valid map must still appear in catalog"
        );
        assert!(
            !entries.iter().any(|e| e["id"] == "broken_corrupt"),
            "corrupt map must be skipped from catalog"
        );

        // Exact canonical key resolution prefers exact ID over suffix-stripped alias, and keeps
        // `pack:a/arena.tmx` distinct from `pack:a/arena` plus case-distinct subpaths.
        let make_mod_idx = || {
            let mut idx = MapIndex::default();
            for id in [
                "pack:a/arena.tmx",
                "pack:a/arena",
                "pack:Alpha/Map",
                "pack:alpha/Map",
            ] {
                idx.entries.push(Entry::new(
                    String::from(id),
                    Some(String::from("pack")),
                    valid_src.clone(),
                    load(&valid_src),
                ));
            }
            idx
        };

        assert!(
            make_mod_idx().duplicates().is_empty(),
            "case-distinct and .tmx-distinct canonical IDs must not collide"
        );

        let exact_tmx = make_mod_idx()
            .resolve("pack:a/arena.tmx")
            .unwrap()
            .expect("exact .tmx key must resolve");
        assert_eq!(exact_tmx.id, "pack:a/arena.tmx");

        let exact_plain = make_mod_idx()
            .resolve("pack:a/arena")
            .unwrap()
            .expect("exact plain key must resolve");
        assert_eq!(exact_plain.id, "pack:a/arena");

        let upper = make_mod_idx()
            .resolve("pack:Alpha/Map")
            .unwrap()
            .expect("upper case subpath must resolve");
        assert_eq!(upper.id, "pack:Alpha/Map");

        let lower = make_mod_idx()
            .resolve("pack:alpha/Map")
            .unwrap()
            .expect("lower case subpath must resolve");
        assert_eq!(lower.id, "pack:alpha/Map");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
