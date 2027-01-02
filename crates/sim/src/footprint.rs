//! Placement commands name an anchor cell. The unit position, solid cells and
//! reserved construction space can have different centers.
use rw_types::{Fixed, TeamId, TerrainKind, TilePos, UnitTypeId, Vec2Fx};

use crate::{FogState, SimWorld};

/// Extractor resource-deposit snap search radius in tiles
/// (3-tile fog-fair resource-deposit search radius).
pub const EXTRACTOR_SNAP_RADIUS_TILES: i32 = 3;

/// Inclusive axis-aligned tile bounds of a proposed or existing building.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StructureFootprint {
    /// Minimum occupied coordinates.
    pub min: TilePos,
    /// Maximum occupied coordinates.
    pub max: TilePos,
}

/// Grid coordinates shared by construction, hit testing, AI and tooling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StructureLayout {
    /// Width and height of the occupied cells.
    pub size: [u8; 2],
    /// Column and row of the command tile inside the occupied rectangle.
    pub anchor: [u8; 2],
    /// Offset of the unit's world position from the command tile's upper-left corner.
    pub origin_half_tiles: [u8; 2],
    /// Extra cells reserved for construction, ordered left, top, right, bottom.
    pub padding: [u8; 4],
}

impl StructureLayout {
    /// Default centered layout for a custom building.
    #[must_use]
    pub fn centered(size: [u8; 2]) -> Self {
        let size = size.map(|n| n.clamp(1, 32));
        Self {
            size,
            anchor: size.map(|n| n / 2),
            origin_half_tiles: size.map(|n| n % 2),
            padding: [0; 4],
        }
    }

    /// Resolve once from the unit pack. Resource sites always own one deposit.
    #[must_use]
    pub fn for_unit(proto: &rw_types::UnitProto, requires_node: bool) -> Self {
        if requires_node {
            return Self::centered([1; 2]);
        }
        let tr = &proto.traits;
        let mut layout = Self::centered(tr.footprint_tiles.unwrap_or([1; 2]));
        if let Some(anchor) = tr.footprint_anchor {
            layout.anchor = anchor;
        }
        if let Some(origin) = tr.origin_half_tiles {
            layout.origin_half_tiles = origin;
        }
        if let Some(padding) = tr.construction_padding {
            layout.padding = padding;
        }
        layout
    }

    /// Solid cells for selection, work and physical obstruction.
    #[must_use]
    pub fn occupied(self, tile: TilePos) -> StructureFootprint {
        let [x, y] = self.anchor.map(i32::from);
        let [w, h] = self.size.map(i32::from);
        StructureFootprint {
            min: TilePos::new(tile.x.saturating_sub(x), tile.y.saturating_sub(y)),
            max: TilePos::new(
                tile.x.saturating_add(w - x - 1),
                tile.y.saturating_add(h - y - 1),
            ),
        }
    }

    /// The entire site must remain available, including factory exits.
    #[must_use]
    pub fn construction(self, tile: TilePos) -> StructureFootprint {
        let [l, t, r, b] = self.padding.map(i32::from);
        let area = self.occupied(tile);
        StructureFootprint {
            min: TilePos::new(area.min.x.saturating_sub(l), area.min.y.saturating_sub(t)),
            max: TilePos::new(area.max.x.saturating_add(r), area.max.y.saturating_add(b)),
        }
    }

    /// Existing buildings reserve `constructionFootprint` only for incoming
    /// `Land` structures (land construction-clearance check).
    /// Incoming `Naval`, `Hover` and `Amphibious`
    /// structures check existing solid `occupied` cells only.
    #[must_use]
    pub fn blocking(self, tile: TilePos, incoming: rw_types::MoveDomain) -> StructureFootprint {
        if incoming == rw_types::MoveDomain::Land {
            self.construction(tile)
        } else {
            self.occupied(tile)
        }
    }

    /// Spawn position and center of the preview range indicator.
    #[must_use]
    pub fn position(self, tile: TilePos, tile_size: Fixed) -> Vec2Fx {
        let coord = |cell: i32, offset: u8| {
            let base = Fixed::from_i32_saturating(cell).saturating_mul(tile_size);
            match offset {
                0 => base,
                2 => base.saturating_add(tile_size),
                _ => base.saturating_add(Fixed::from_raw(tile_size.to_raw() >> 1)),
            }
        };
        Vec2Fx::new(
            coord(tile.x, self.origin_half_tiles[0]),
            coord(tile.y, self.origin_half_tiles[1]),
        )
    }

    /// Recover the original build tile even for a turret centered on a grid intersection
    /// or a grid-line-anchored structure (`laboratory`, `turret`) with sub-pixel drift.
    ///
    /// Adds a `+tile_size / 20` (`+1 px`) boundary epsilon on grid-line axes
    /// (`origin_half_tiles % 2 == 0`, even-footprint snapping) while keeping
    /// half-tile-centered buildings anchored to their containing cell even if spawned on an
    /// integer tile corner.
    #[must_use]
    pub fn anchor_at(self, pos: Vec2Fx, tile_size: Fixed) -> TilePos {
        let eps = tile_size.saturating_div(Fixed::from_int(20));
        let coord = |p: Fixed, offset: u8| {
            let adjusted = if offset.is_multiple_of(2) {
                p.saturating_add(eps)
            } else {
                p
            };
            let cell = TilePos::from_world(Vec2Fx::new(adjusted, Fixed::ZERO), tile_size).x;
            cell.saturating_sub(i32::from(offset / 2))
        };
        TilePos::new(
            coord(pos.x, self.origin_half_tiles[0]),
            coord(pos.y, self.origin_half_tiles[1]),
        )
    }
}

impl StructureFootprint {
    /// Place a centered rectangle with no additional construction clearance.
    #[must_use]
    pub fn at(anchor: TilePos, size: [u8; 2]) -> Self {
        StructureLayout::centered(size).occupied(anchor)
    }

    /// Cells in stable row-major order.
    pub fn tiles(self) -> impl Iterator<Item = TilePos> {
        (self.min.y..=self.max.y)
            .flat_map(move |y| (self.min.x..=self.max.x).map(move |x| TilePos::new(x, y)))
    }

    /// Whether the tile lies inside the occupied rectangle.
    #[must_use]
    pub const fn contains(self, tile: TilePos) -> bool {
        tile.x >= self.min.x && tile.x <= self.max.x && tile.y >= self.min.y && tile.y <= self.max.y
    }

    /// True for shared cells. Edge contact is permitted.
    #[must_use]
    pub const fn overlaps(self, other: Self) -> bool {
        self.min.x <= other.max.x
            && other.min.x <= self.max.x
            && self.min.y <= other.max.y
            && other.min.y <= self.max.y
    }

    /// Width and height in whole tiles.
    #[must_use]
    pub const fn size(self) -> [i32; 2] {
        [self.max.x - self.min.x + 1, self.max.y - self.min.y + 1]
    }

    /// The four faces of the exit. A diagonal alone cannot breach a solid wall.
    pub(crate) fn adjacent(self, tile: TilePos) -> bool {
        let nearest = TilePos::new(
            tile.x.clamp(self.min.x, self.max.x),
            tile.y.clamp(self.min.y, self.max.y),
        );
        tile.manhattan_distance(nearest) == 1
    }

    /// Include the reserved lane, one step onto each face's first open
    /// tile, and the hull radius beyond that tile for adjacent obstacles.
    pub(crate) fn exit_bounds(self, lane: TilePos, radius: Fixed, tile_size: Fixed) -> Self {
        let reach = radius
            .to_raw()
            .max(0)
            .cast_unsigned()
            .div_ceil(tile_size.to_raw().max(1).cast_unsigned());
        let reach = i32::try_from(reach).unwrap_or(i32::MAX).saturating_add(1);
        Self {
            min: TilePos::new(
                self.min.x.saturating_sub(reach).min(lane.x),
                self.min.y.saturating_sub(reach).min(lane.y),
            ),
            max: TilePos::new(
                self.max.x.saturating_add(reach).max(lane.x),
                self.max.y.saturating_add(reach).max(lane.y),
            ),
        }
    }

    /// Distance to the nearest point on or inside the occupied rectangle.
    /// A builder on the long edge of a wall can work anywhere along that edge.
    #[must_use]
    pub fn distance_to(self, point: Vec2Fx, tile_size: Fixed) -> Fixed {
        let half = tile_size.saturating_mul(Fixed::HALF);
        let lo = self.min.to_world_center(tile_size);
        let hi = self.max.to_world_center(tile_size);
        let nearest = Vec2Fx::new(
            point
                .x
                .clamp(lo.x.saturating_sub(half), hi.x.saturating_add(half)),
            point
                .y
                .clamp(lo.y.saturating_sub(half), hi.y.saturating_add(half)),
        );
        point.distance(nearest)
    }

    /// Center of the occupied cells for previews, construction and navigation.
    #[must_use]
    pub fn center(self, tile_size: Fixed) -> Vec2Fx {
        let lo = self.min.to_world_center(tile_size);
        let hi = self.max.to_world_center(tile_size);
        lo + (hi - lo).scale(Fixed::HALF)
    }
}

impl SimWorld {
    /// Building layout, independent of the unit's physical radius.
    #[must_use]
    pub fn structure_layout(&self, ty: UnitTypeId) -> StructureLayout {
        self.registry().unit(ty).map_or_else(
            || StructureLayout::centered([1; 2]),
            |p| StructureLayout::for_unit(p, self.unit_profile(ty).requires_resource_node),
        )
    }

    /// Solid area for an existing or proposed building.
    #[must_use]
    pub fn structure_footprint(&self, ty: UnitTypeId, tile: TilePos) -> StructureFootprint {
        self.structure_layout(ty).occupied(tile)
    }

    /// Cells checked for construction, including the space kept clear at an exit.
    #[must_use]
    pub fn construction_footprint(&self, ty: UnitTypeId, tile: TilePos) -> StructureFootprint {
        self.structure_layout(ty).construction(tile)
    }

    /// Unit position for a build command at this anchor.
    #[must_use]
    pub fn structure_position(&self, ty: UnitTypeId, tile: TilePos) -> Vec2Fx {
        self.structure_layout(ty)
            .position(tile, self.map().tile_size)
    }

    /// Original construction anchor, including for structures centered between cells.
    #[must_use]
    pub fn structure_anchor(&self, building: &crate::UnitState) -> TilePos {
        building.resource_tile.unwrap_or_else(|| {
            self.structure_layout(building.unit_type)
                .anchor_at(building.pos, self.map().tile_size)
        })
    }

    /// Only placed buildings and explicitly fortified mobile units reserve grid cells.
    #[must_use]
    pub fn occupies_grid(&self, unit: &crate::UnitState) -> bool {
        !unit.is_embarked()
            && (unit.is_structure
                || (unit.is_deployed
                    && self
                        .registry()
                        .unit(unit.unit_type)
                        .is_some_and(|p| p.traits.footprint_tiles.is_some())))
    }

    /// Resolve the occupied cells of an existing structure.
    #[must_use]
    pub fn occupied_cells(&self, building: &crate::UnitState) -> StructureFootprint {
        self.structure_footprint(building.unit_type, self.structure_anchor(building))
    }

    /// The least explored cell limits how much information placement can reveal.
    #[must_use]
    pub fn placement_fog(&self, team: TeamId, ty: UnitTypeId, tile: TilePos) -> FogState {
        let area = self.construction_footprint(ty, tile);
        let mut state = FogState::Visible;
        if !self.fog().is_reveal_all(team) {
            for t in area.tiles() {
                match self.fog().tile_state(team, t) {
                    FogState::Unexplored => return FogState::Unexplored,
                    FogState::Explored => state = FogState::Explored,
                    FogState::Visible => {}
                }
            }
        }
        state
    }

    /// Returns `true` if any friendly builder on `team` already has an active or queued
    /// [`crate::UnitOrder::BuildBlueprint`] whose blocking footprint overlaps `candidate`
    /// for an incoming placement of `(domain, requires_resource_node)` (`SC-043`).
    #[must_use]
    pub fn has_overlapping_queued_blueprint_for(
        &self,
        team: TeamId,
        candidate: StructureFootprint,
        domain: rw_types::MoveDomain,
        requires_resource_node: bool,
    ) -> bool {
        let bp_blocks = |bp_type: UnitTypeId, bp_tile: TilePos| -> bool {
            let bp_area = if self.unit_profile(bp_type).is_structure {
                let layout = self.structure_layout(bp_type);
                if requires_resource_node {
                    layout.occupied(bp_tile)
                } else {
                    layout.blocking(bp_tile, domain)
                }
            } else {
                self.construction_footprint(bp_type, bp_tile)
            };
            candidate.overlaps(bp_area)
        };
        self.units.dense_slice().iter().any(|u| {
            if u.team != team || u.is_embarked() {
                return false;
            }
            let active_hit = matches!(
                u.order,
                crate::UnitOrder::BuildBlueprint {
                    structure_type,
                    tile,
                    ..
                } if bp_blocks(structure_type, tile)
            );
            active_hit
                || u.order_queue.iter().any(|ord| {
                    matches!(
                        *ord,
                        crate::UnitOrder::BuildBlueprint {
                            structure_type,
                            tile,
                            ..
                        } if bp_blocks(structure_type, tile)
                    )
                })
        })
    }

    /// Returns `true` if any friendly builder on `team` already has an active or queued
    /// [`crate::UnitOrder::BuildBlueprint`] whose `construction_footprint` overlaps `candidate`.
    ///
    /// Matches queued-blueprint clearance checks (same-team
    /// queued blueprints block overlapping placements without leaking enemy queues).
    #[must_use]
    pub fn has_overlapping_queued_blueprint(
        &self,
        team: TeamId,
        candidate: StructureFootprint,
    ) -> bool {
        self.has_overlapping_queued_blueprint_for(
            team,
            candidate,
            rw_types::MoveDomain::Land,
            false,
        )
    }

    /// Returns a deterministic, deduplicated list of `(structure_type, anchor_tile)` for all
    /// active and queued [`crate::UnitOrder::BuildBlueprint`] orders owned by `team`.
    #[must_use]
    pub fn queued_blueprint_sites(&self, team: TeamId) -> Vec<(UnitTypeId, TilePos)> {
        let mut sites: Vec<(UnitTypeId, TilePos)> = Vec::new();
        for u in self.units.dense_slice() {
            if u.team != team || u.is_embarked() {
                continue;
            }
            if let crate::UnitOrder::BuildBlueprint {
                structure_type,
                tile,
                ..
            } = u.order
            {
                let key = (structure_type, tile);
                if !sites.contains(&key) {
                    sites.push(key);
                }
            }
            for ord in &u.order_queue {
                if let crate::UnitOrder::BuildBlueprint {
                    structure_type,
                    tile,
                    ..
                } = *ord
                {
                    let key = (structure_type, tile);
                    if !sites.contains(&key) {
                        sites.push(key);
                    }
                }
            }
        }
        sites
    }

    /// Per-tile fog-fair placement check for rendering
    /// exact green/red footprint cells in build previews (`SC-036`, `SC-040`, `SC-043`).
    ///
    /// Evaluates map bounds, fog unexplored state, terrain/resource-node permission, visible or
    /// friendly blocking structures, and friendly queued blueprints for a single `cell`.
    #[must_use]
    pub fn can_place_structure_tile(
        &self,
        team: TeamId,
        structure_type: UnitTypeId,
        cell: TilePos,
    ) -> bool {
        self.can_place_structure_tile_for_player(None, team, structure_type, cell)
    }

    /// Player-scoped per-tile placement preview check (scopes HQ uniqueness to `player` when
    /// provided; `SC-040`).
    #[must_use]
    pub fn can_place_structure_tile_for_player(
        &self,
        player: Option<rw_types::PlayerId>,
        team: TeamId,
        structure_type: UnitTypeId,
        cell: TilePos,
    ) -> bool {
        let Some((domain, requires_node)) =
            self.can_place_structure_header_rules(player, team, structure_type)
        else {
            return false;
        };
        if !self.fog().is_reveal_all(team)
            && self.fog().tile_state(team, cell) == FogState::Unexplored
        {
            return false;
        }
        if !self.can_place_structure_cell_terrain(cell, domain, requires_node) {
            return false;
        }
        let cell_fp = StructureFootprint {
            min: cell,
            max: cell,
        };
        if self.has_overlapping_queued_blueprint_for(team, cell_fp, domain, requires_node) {
            return false;
        }
        !self.units.dense_slice().iter().any(|u| {
            if !self.occupies_grid(u) {
                return false;
            }
            if u.team != team && self.unit_visibility(team, u.id) != crate::UnitVisibility::Visible
            {
                return false;
            }
            let layout = self.structure_layout(u.unit_type);
            let anchor = self.structure_anchor(u);
            let blocked = if requires_node {
                layout.occupied(anchor)
            } else {
                layout.blocking(anchor, domain)
            };
            blocked.contains(cell)
        })
    }

    /// Snaps a resource-extractor placement anchor to the nearest fog-fair, unoccupied
    /// [`TerrainKind::ResourceNode`] within [`EXTRACTOR_SNAP_RADIUS_TILES`] (`3` tiles, matching
    /// 3-tile Extractor snap radius).
    ///
    /// Ranks candidates by squared Euclidean tile distance (`dx^2 + dy^2`), breaking exact ties
    /// deterministically by ascending `(x, y)` (matching RW's outer `x` / inner `y` scan order).
    /// Never probes `FogState::Unexplored` tiles.
    #[must_use]
    pub fn snap_resource_node_tile(
        &self,
        team: TeamId,
        structure_type: UnitTypeId,
        tile: TilePos,
    ) -> Option<TilePos> {
        if !self.unit_profile(structure_type).requires_resource_node {
            return None;
        }
        if self.can_place_structure_for_team(team, structure_type, tile) {
            return Some(tile);
        }
        let reveal_all = self.fog().is_reveal_all(team);
        let mut best: Option<(TilePos, i32)> = None;
        for dx in -EXTRACTOR_SNAP_RADIUS_TILES..=EXTRACTOR_SNAP_RADIUS_TILES {
            for dy in -EXTRACTOR_SNAP_RADIUS_TILES..=EXTRACTOR_SNAP_RADIUS_TILES {
                let cand = TilePos::new(tile.x.saturating_add(dx), tile.y.saturating_add(dy));
                if self.map().tile_at(cand) != Some(TerrainKind::ResourceNode) {
                    continue;
                }
                if !reveal_all && self.fog().tile_state(team, cand) == FogState::Unexplored {
                    continue;
                }
                if !self.can_place_structure_for_team(team, structure_type, cand) {
                    continue;
                }
                let dist_sq = dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy));
                if best.is_none_or(|(_, prev_sq)| dist_sq < prev_sq) {
                    best = Some((cand, dist_sq));
                }
            }
        }
        best.map(|(t, _)| t)
    }
}
