//! Deterministic grid-based spatial index using flat CSR slices and per-cell bitmasks.
//!
//! Zero `HashMap`/`HashSet` usage and zero per-tick heap allocations once warmed up.
//! Rebuilding for `5,000` active units packs every cell contiguously in memory with per-cell
//! team/domain bitmasks and compact air & surface separation arrays for cache-friendly,
//! early-skipping neighborhood queries.

use rw_types::{Fixed, MoveDomain, TeamId, UnitId, Vec2Fx};

use crate::unit::UnitState;

const EMPTY_HEAD: u32 = u32::MAX;

/// Domain-mask bit set on a cell when it contains at least one submerged unit
/// (so anti-sub weapons never miss submerged amphibious aircraft).
pub(crate) const SUBMERGED_MASK_BIT: u8 = 1 << 5;

/// Compact spatial entry mirrored from a live unit for fast neighborhood queries.
#[derive(Copy, Clone, Debug)]
pub struct SpatialNode {
    /// Generational unit handle.
    pub unit_id: UnitId,
    /// Index in `UnitArena::dense_slice()`.
    pub dense_idx: u32,
    /// Owning team.
    pub team: TeamId,
    /// Unit locomotion domain.
    pub domain: MoveDomain,
    /// World-space position.
    pub pos: Vec2Fx,
    /// Collision radius.
    pub radius: Fixed,
    /// Whether this unit is currently stealth-cloaked.
    pub is_stealth: bool,
    /// Whether this unit is currently submerged.
    pub is_submerged: bool,
    /// Whether this unit is a structure.
    pub is_structure: bool,
    /// Packed separation metadata bits (`bit 0`: air separation layer, `bit 1`: pushable).
    sep_flags: u8,
    /// Intrusive linked-list pointer for incremental [`SpatialGrid::insert`] mode (`u32::MAX` = end).
    next: u32,
}

const SEP_FLAG_AIR: u8 = 1 << 0;
const SEP_FLAG_PUSHABLE: u8 = 1 << 1;

/// Returns `true` when `u` participates in the airborne separation layer (`bU = 3`),
/// shared identically across [`SpatialGrid`] and `movement.rs` separation passes.
#[inline]
pub(crate) fn unit_is_air_sep(u: &UnitState) -> bool {
    u.move_domain == MoveDomain::Air && (!u.is_submerged || u.altitude > Fixed::ONE)
}

const SEP_DENSE_MASK: u64 = (1_u64 << 19) - 1;
const SEP_SEQ_SHIFT: u32 = 19;
pub(crate) const SEP_SEQ_MAX: u32 = (1_u32 << 22) - 1;
const SEP_RADIUS_SHIFT: u32 = 41;
const SEP_RADIUS_MASK: u64 = (1_u64 << 20) - 1;
const SEP_RADIUS_LIMIT: u32 = 1_u32 << 20;
const SEP_PUSHABLE_BIT: u64 = 1_u64 << 61;
const SEP_SUBMERGED_BIT: u64 = 1_u64 << 62;
const SEP_LANDED_AIR_BIT: u64 = 1_u64 << 63;
/// Normal mobile units (including `mammoth_tank` at ~1.15 tiles) sit at `<= 1.5` tiles;
/// only rare giant units (e.g., `modular_spider`) mark `large_surface_rows`.
const LARGE_SURFACE_RADIUS_THRESHOLD: Fixed = Fixed::from_raw(98_304);

/// Ultra-compact `16`-byte surface-only separation node (4 nodes per cache line) packing live
/// effective position `(eff_x, eff_y)` alongside exact `dense_idx`, `radius_raw`,
/// `creation_seq_22`, and flags so separation queries reject non-overlaps in L2 cache without
/// touching `ContactScratch`.
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub(crate) struct SepSurfaceNode {
    pub(crate) eff_x: i32,
    pub(crate) eff_y: i32,
    packed: u64,
}

impl SepSurfaceNode {
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "packs 8 primitive fields into a single 16-byte separation node"
    )]
    const fn new(
        eff_x: i32,
        eff_y: i32,
        dense_idx: u32,
        radius_raw: u32,
        creation_seq_22: u32,
        is_submerged: bool,
        pushable: bool,
        is_landed_air: bool,
    ) -> Self {
        let packed = (dense_idx as u64 & SEP_DENSE_MASK)
            | (((creation_seq_22 & SEP_SEQ_MAX) as u64) << SEP_SEQ_SHIFT)
            | (((radius_raw as u64) & SEP_RADIUS_MASK) << SEP_RADIUS_SHIFT)
            | if pushable { SEP_PUSHABLE_BIT } else { 0 }
            | if is_submerged { SEP_SUBMERGED_BIT } else { 0 }
            | if is_landed_air { SEP_LANDED_AIR_BIT } else { 0 };
        Self {
            eff_x,
            eff_y,
            packed,
        }
    }

    #[inline]
    pub(crate) const fn dense_idx(self) -> u32 {
        (self.packed & SEP_DENSE_MASK) as u32
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "masked to 22-bit SEP_SEQ_MAX after shifting"
    )]
    pub(crate) const fn creation_seq_22(self) -> u32 {
        ((self.packed >> SEP_SEQ_SHIFT) as u32) & SEP_SEQ_MAX
    }

    #[inline]
    pub(crate) const fn radius_raw(self) -> u32 {
        ((self.packed >> SEP_RADIUS_SHIFT) & SEP_RADIUS_MASK) as u32
    }

    #[inline]
    pub(crate) const fn pushable(self) -> bool {
        (self.packed & SEP_PUSHABLE_BIT) != 0
    }

    #[inline]
    pub(crate) const fn is_submerged(self) -> bool {
        (self.packed & SEP_SUBMERGED_BIT) != 0
    }

    #[inline]
    pub(crate) const fn is_landed_air(self) -> bool {
        (self.packed & SEP_LANDED_AIR_BIT) != 0
    }

    #[inline]
    pub(crate) const fn has_exact_seq(self) -> bool {
        self.creation_seq_22() != SEP_SEQ_MAX
    }
}

/// Compact `32`-byte contiguous airborne separation node storing both base position `(x, y)`
/// (for pre-contact steering separation) and live effective position `(eff_x, eff_y)` (for
/// exact zero-false-positive contact queries).
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub(crate) struct AirSepNode {
    pub(crate) x: i32,
    pub(crate) y: i32,
    pub(crate) eff_x: i32,
    pub(crate) eff_y: i32,
    pub(crate) unit_id: UnitId,
    packed: u64,
}

impl AirSepNode {
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "packs 10 primitive fields into a single 32-byte airborne separation node"
    )]
    const fn new(
        x: i32,
        y: i32,
        eff_x: i32,
        eff_y: i32,
        unit_id: UnitId,
        dense_idx: u32,
        radius_raw: u32,
        creation_seq_22: u32,
        pushable: bool,
        is_landed: bool,
    ) -> Self {
        let packed = (dense_idx as u64 & SEP_DENSE_MASK)
            | (((creation_seq_22 & SEP_SEQ_MAX) as u64) << SEP_SEQ_SHIFT)
            | (((radius_raw as u64) & SEP_RADIUS_MASK) << SEP_RADIUS_SHIFT)
            | if pushable { SEP_PUSHABLE_BIT } else { 0 }
            | if is_landed { SEP_LANDED_AIR_BIT } else { 0 };
        Self {
            x,
            y,
            eff_x,
            eff_y,
            unit_id,
            packed,
        }
    }

    #[inline]
    pub(crate) const fn dense_idx(self) -> u32 {
        (self.packed & SEP_DENSE_MASK) as u32
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "masked to 22-bit SEP_SEQ_MAX after shifting"
    )]
    pub(crate) const fn creation_seq_22(self) -> u32 {
        ((self.packed >> SEP_SEQ_SHIFT) as u32) & SEP_SEQ_MAX
    }

    #[inline]
    pub(crate) const fn radius_raw(self) -> u32 {
        ((self.packed >> SEP_RADIUS_SHIFT) & SEP_RADIUS_MASK) as u32
    }

    #[inline]
    pub(crate) const fn pushable(self) -> bool {
        (self.packed & SEP_PUSHABLE_BIT) != 0
    }

    #[inline]
    pub(crate) const fn is_landed(self) -> bool {
        (self.packed & SEP_LANDED_AIR_BIT) != 0
    }

    #[inline]
    pub(crate) const fn has_exact_seq(self) -> bool {
        self.creation_seq_22() != SEP_SEQ_MAX
    }
}

/// Compact `8`-byte per-cell header for the airborne separation table (`128 KB` on 128x128).
#[derive(Copy, Clone, Debug, Default)]
#[repr(C)]
struct AirCellMeta {
    start: u16,
    end: u16,
    max_seq: u32,
}

const SEP_CELL_SEQ_SHIFT: u32 = 32;
const SEP_CELL_SEQ_MAX: u32 = (1_u32 << 18) - 1;
const SEP_CELL_PENDING_SHIFT: u32 = 50;
pub(crate) const SEP_CELL_PENDING_SAT: u16 = 511;
const SEP_CELL_R_SHIFT: u32 = 59;
const SEP_CELL_R_SAT: u8 = 31;

/// Quantizes a raw `Q16.16` pending-displacement L1 bound to `1/128`-tile ceiling units
/// (`0..=510` up to `3.98` tiles, `511` = unbounded sentinel).
#[inline]
pub(crate) const fn pending_l1_to_q7(l1_raw: u32) -> u16 {
    let q = l1_raw.saturating_add(511).wrapping_shr(9);
    if q >= SEP_CELL_PENDING_SAT as u32 {
        SEP_CELL_PENDING_SAT
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "checked < SEP_CELL_PENDING_SAT (511) before u16 cast"
        )]
        {
            q as u16
        }
    }
}

/// Ultra-compact `8`-byte per-cell header (`128 KB` on 128x128, 8 cells per cache line) packing
/// CSR bounds and pruning metadata:
/// - bits  0..16: `start: u16`
/// - bits 16..32: `end: u16`
/// - bits 32..50: `max_seq_18` (`0x3_FFFF` = non-pushable or >= 262,143 sentinel)
/// - bits 50..59: `max_pending_q7` (`0..=510`, `511` = unbounded sentinel)
/// - bits 59..64: `max_r_q2` (`0..=30` in `1/4`-tile ceiling units, `31` = unbounded sentinel)
#[derive(Copy, Clone, Debug, Default)]
#[repr(transparent)]
struct SepCellMeta(u64);

impl SepCellMeta {
    #[inline]
    const fn start(self) -> usize {
        (self.0 & 0xFFFF) as usize
    }

    #[inline]
    const fn end(self) -> usize {
        ((self.0 >> 16) & 0xFFFF) as usize
    }

    #[inline]
    const fn max_seq_18(self) -> u32 {
        ((self.0 >> SEP_CELL_SEQ_SHIFT) as u32) & SEP_CELL_SEQ_MAX
    }

    #[inline]
    const fn max_pending_q7(self) -> u16 {
        ((self.0 >> SEP_CELL_PENDING_SHIFT) as u16) & SEP_CELL_PENDING_SAT
    }

    #[inline]
    const fn max_r_q2(self) -> u8 {
        ((self.0 >> SEP_CELL_R_SHIFT) as u8) & SEP_CELL_R_SAT
    }

    #[inline]
    fn inc_end(&mut self) {
        let end = (((self.0 >> 16) & 0xFFFF) as u16).wrapping_add(1);
        self.0 = (self.0 & !0xFFFF_0000) | (u64::from(end) << 16);
    }

    #[inline]
    fn set_start_end(&mut self, start: u16, end: u16) {
        self.0 = (self.0 & !0xFFFF_FFFF) | u64::from(start) | (u64::from(end) << 16);
    }

    #[inline]
    fn dec_start(&mut self) -> usize {
        let start = ((self.0 & 0xFFFF) as u16).saturating_sub(1);
        self.0 = (self.0 & !0xFFFF) | u64::from(start);
        start as usize
    }

    #[inline]
    fn raise_max_r_q2(&mut self, r_q2: u8) {
        if r_q2 > self.max_r_q2() {
            self.0 = (self.0 & !(u64::from(SEP_CELL_R_SAT) << SEP_CELL_R_SHIFT))
                | (u64::from(r_q2) << SEP_CELL_R_SHIFT);
        }
    }

    #[inline]
    fn raise_max_seq_18(&mut self, seq_18: u32) {
        if seq_18 > self.max_seq_18() {
            self.0 = (self.0 & !(u64::from(SEP_CELL_SEQ_MAX) << SEP_CELL_SEQ_SHIFT))
                | (u64::from(seq_18) << SEP_CELL_SEQ_SHIFT);
        }
    }

    #[inline]
    fn set_max_pending_q7(&mut self, q7: u16) {
        self.0 = (self.0 & !(u64::from(SEP_CELL_PENDING_SAT) << SEP_CELL_PENDING_SHIFT))
            | (u64::from(q7) << SEP_CELL_PENDING_SHIFT);
    }
}

/// Single `64`-byte cache-line-aligned per-row summary covering all 8 `16`-column bands (`8 KB`
/// total on 128x128 maps, L1D-resident).
#[derive(Copy, Clone, Debug)]
#[repr(C, align(64))]
struct SepRowBands {
    max_seq: [u32; 8],
    max_pending_q7: [u16; 8],
    /// `0` = empty band, `1..=254` = `((val - 1) << 12)` raw radius bound, `255` = unbounded.
    max_r_q4_p1: [u8; 8],
    _pad: [u8; 8],
}

impl SepRowBands {
    const EMPTY: Self = Self {
        max_seq: [0; 8],
        max_pending_q7: [0; 8],
        max_r_q4_p1: [0; 8],
        _pad: [0; 8],
    };
}

const EMPTY_NODE: SpatialNode = SpatialNode {
    unit_id: UnitId::new(0, 0),
    dense_idx: 0,
    team: TeamId(0),
    domain: MoveDomain::Land,
    pos: Vec2Fx::ZERO,
    radius: Fixed::ZERO,
    is_stealth: false,
    is_submerged: false,
    is_structure: false,
    sep_flags: 0,
    next: EMPTY_HEAD,
};

const EMPTY_SEP_NODE: SepSurfaceNode = SepSurfaceNode {
    eff_x: 0,
    eff_y: 0,
    packed: 0,
};

const EMPTY_AIR_NODE: AirSepNode = AirSepNode {
    x: 0,
    y: 0,
    eff_x: 0,
    eff_y: 0,
    unit_id: UnitId::new(0, 0),
    packed: 0,
};

#[inline]
const fn team_mask_bit(team: TeamId) -> u64 {
    let shift = if team.0 < 63 { team.0 } else { 63 };
    1_u64 << shift
}

#[inline]
const fn enemy_team_mask(exclude_team: TeamId) -> u64 {
    if exclude_team.0 < 63 {
        !(1_u64 << exclude_team.0)
    } else {
        u64::MAX
    }
}

#[inline]
const fn node_domain_bits(domain: MoveDomain, is_submerged: bool) -> u8 {
    let bit = 1_u8 << (domain as u8);
    if is_submerged {
        bit | SUBMERGED_MASK_BIT
    } else {
        bit
    }
}

#[inline]
const fn row_col_mask(col_min: usize, col_max: usize) -> [u64; 2] {
    let lo_mask = if col_min < 64 {
        let hi = if col_max < 64 { col_max } else { 63 };
        (!0_u64 << col_min) & (!0_u64 >> (63 - hi))
    } else {
        0
    };
    let hi_mask = if col_max >= 64 {
        let lo = col_min.saturating_sub(64);
        let hi = col_max - 64;
        (!0_u64 << lo) & (!0_u64 >> (63 - hi))
    } else {
        0
    };
    [lo_mask, hi_mask]
}

#[inline]
const fn row_bits_set(bits: &mut [u64; 2], col: usize) {
    if col < 64 {
        bits[0] |= 1_u64 << col;
    } else if col < 128 {
        bits[1] |= 1_u64 << (col - 64);
    }
}

#[inline]
const fn row_bits_and(a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
    [a[0] & b[0], a[1] & b[1]]
}

#[inline]
const fn row_bits_or(a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
    [a[0] | b[0], a[1] | b[1]]
}

#[inline]
const fn row_bits_any(a: [u64; 2]) -> bool {
    (a[0] | a[1]) != 0
}

#[inline]
fn within_radius_sq(
    center_raw_x: i32,
    center_raw_y: i32,
    pos: Vec2Fx,
    r_u32: u32,
    r_sq_u64: Option<u64>,
    r_sq_u128: u128,
) -> bool {
    let dx = center_raw_x.abs_diff(pos.x.to_raw());
    if dx > r_u32 {
        return false;
    }
    let dy = center_raw_y.abs_diff(pos.y.to_raw());
    if dy > r_u32 {
        return false;
    }
    if let Some(r_sq) = r_sq_u64 {
        u64::from(dx) * u64::from(dx) + u64::from(dy) * u64::from(dy) <= r_sq
    } else {
        u128::from(dx) * u128::from(dx) + u128::from(dy) * u128::from(dy) <= r_sq_u128
    }
}

/// Sentinel stored in `SpatialGrid::sep_row_max_r` for empty separation rows so
/// non-empty rows containing zero-radius units (`r_raw == 0`) are never falsely skipped.
const EMPTY_ROW_MAX_R: u32 = u32::MAX;

/// Pre-intersected 32x32 (`4x4`-tile) visible-enemy cell mask for 128x128 maps.
///
/// Built once per tick per team in ~10 ns by intersecting `SpatialGrid::enemy_row_bits` with the
/// team's `FogOfWar` 4x4 visibility mask, letting units outside visible-enemy bounds reject
/// aggro and primary-target scans in O(1) without touching `SpatialNode`s.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct VisibleEnemyMask {
    pub(crate) row_bits: [u32; 32],
    pub(crate) col_min: u8,
    pub(crate) col_max: u8,
    pub(crate) row_min: u8,
    pub(crate) row_max: u8,
    pub(crate) any: bool,
}

/// Deterministic uniform-grid spatial index backed exclusively by flat `Vec`s.
#[derive(Clone, Debug)]
pub struct SpatialGrid {
    cols: usize,
    rows: usize,
    cell_size: Fixed,
    cell_shift: Option<u32>,
    cell_heads: Vec<u32>,
    cell_offsets: Vec<u32>,
    cell_team_mask: Vec<u64>,
    cell_domain_mask: Vec<u8>,
    team_row_bits: Vec<[u64; 2]>,
    enemy_row_bits: Vec<[u64; 2]>,
    /// Per-team bounding box `(min_col, max_col, min_row, max_row)` of all enemy cells (`u16::MAX` = none).
    enemy_bounds: [(u16, u16, u16, u16); 8],
    air_cells: Vec<AirCellMeta>,
    air_nodes: Vec<AirSepNode>,
    air_slot_by_dense: Vec<u16>,
    air_row_bits: Vec<[u64; 2]>,
    air_row_band_max_seq: Vec<[u32; 8]>,
    max_air_radius: Fixed,
    max_surface_radius: Fixed,
    /// Maximum collision radius among surface units with `radius <= 1.5`.
    max_normal_surface_radius: Fixed,
    /// Bitmask of separation rows (`0..128`) containing at least one large surface unit (`radius > 1.5`).
    large_surface_rows: [u64; 2],
    sep_cols: usize,
    sep_rows: usize,
    sep_shift: Option<u32>,
    sep_cells: Vec<SepCellMeta>,
    dirty_pending_cells: Vec<u32>,
    dirty_pending_rows: [u64; 2],
    sep_nodes: Vec<SepSurfaceNode>,
    sep_slot_by_dense: Vec<u16>,
    sep_row_bits: Vec<[u64; 2]>,
    sep_row_max_r: Vec<u32>,
    sep_row_max_pending: Vec<u32>,
    sep_row_bands: Vec<SepRowBands>,
    packed: bool,
    has_air_table: bool,
    has_sep_tables: bool,
    nodes: Vec<SpatialNode>,
    scratch_unit_cells: Vec<(u32, u32, u32, MoveDomain, bool)>,
    scratch_write_cursors: Vec<u32>,
}

impl SpatialGrid {
    /// Creates a new [`SpatialGrid`] covering `[0, world_width) x [0, world_height)`.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "initializes coarse and fine separation CSR buffers from world bounds"
    )]
    pub fn new(world_width: Fixed, world_height: Fixed, cell_size: Fixed) -> Self {
        let effective_cell = if cell_size > Fixed::ZERO {
            cell_size
        } else {
            Fixed::from_int(8)
        };
        let cell_raw = effective_cell.to_raw();
        let cols_i = if world_width.to_raw() > 0 {
            ((i64::from(world_width.to_raw()) - 1) / i64::from(cell_raw) + 1).max(1)
        } else {
            1
        };
        let rows_i = if world_height.to_raw() > 0 {
            ((i64::from(world_height.to_raw()) - 1) / i64::from(cell_raw) + 1).max(1)
        } else {
            1
        };
        #[expect(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "cols_i and rows_i are clamped to [1, 512]"
        )]
        let cols = (cols_i.min(512)) as usize;
        #[expect(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "cols_i and rows_i are clamped to [1, 512]"
        )]
        let rows = (rows_i.min(512)) as usize;
        let total_cells = cols.saturating_mul(rows);
        let cell_shift = if cell_raw > 0 && (cell_raw & (cell_raw - 1)) == 0 {
            Some(cell_raw.trailing_zeros())
        } else {
            None
        };
        // Use a fine separation sub-grid: prefer 1x1-tile cells (`shift = 16`) whenever the map
        // fits inside `128x128` row bitmasks (cutting dense-front separation candidates ~3x), else
        // fall back to 2x2-tile cells (`s - 1`) for larger maps.
        let (sep_cols, sep_rows, sep_shift) = if let Some(s) = cell_shift
            && s >= 16
        {
            let tile_raw = 1_i64 << 16;
            let tile_cols = if world_width.to_raw() > 0 {
                ((i64::from(world_width.to_raw()) - 1) / tile_raw + 1).max(1)
            } else {
                1
            };
            let tile_rows = if world_height.to_raw() > 0 {
                ((i64::from(world_height.to_raw()) - 1) / tile_raw + 1).max(1)
            } else {
                1
            };
            if tile_cols <= 128 && tile_rows <= 128 {
                #[expect(
                    clippy::cast_sign_loss,
                    clippy::cast_possible_truncation,
                    reason = "tile_cols and tile_rows are checked in [1, 128]"
                )]
                (tile_cols as usize, tile_rows as usize, Some(16))
            } else if s >= 17 {
                let fine_shift = s - 1;
                let fine_raw = 1_i64 << fine_shift;
                let fine_cols = if world_width.to_raw() > 0 {
                    ((i64::from(world_width.to_raw()) - 1) / fine_raw + 1).max(1)
                } else {
                    1
                };
                let fine_rows = if world_height.to_raw() > 0 {
                    ((i64::from(world_height.to_raw()) - 1) / fine_raw + 1).max(1)
                } else {
                    1
                };
                if fine_cols <= 1024 && fine_rows <= 1024 {
                    #[expect(
                        clippy::cast_sign_loss,
                        clippy::cast_possible_truncation,
                        reason = "fine_cols and fine_rows are checked in [1, 1024]"
                    )]
                    (fine_cols as usize, fine_rows as usize, Some(fine_shift))
                } else {
                    (cols, rows, cell_shift)
                }
            } else {
                (cols, rows, cell_shift)
            }
        } else {
            (cols, rows, cell_shift)
        };
        let sep_total_cells = sep_cols.saturating_mul(sep_rows);
        Self {
            cols,
            rows,
            cell_size: effective_cell,
            cell_shift,
            cell_heads: vec![EMPTY_HEAD; total_cells],
            cell_offsets: vec![0; total_cells + 1],
            cell_team_mask: vec![0; total_cells],
            cell_domain_mask: vec![0; total_cells],
            team_row_bits: if cols <= 128 {
                vec![[0; 2]; 9 * rows]
            } else {
                Vec::new()
            },
            enemy_row_bits: if cols <= 128 {
                vec![[0; 2]; 8 * rows]
            } else {
                Vec::new()
            },
            enemy_bounds: [(u16::MAX, 0, u16::MAX, 0); 8],
            air_cells: vec![AirCellMeta::default(); sep_total_cells],
            air_nodes: Vec::with_capacity(256),
            air_slot_by_dense: Vec::with_capacity(1024),
            air_row_bits: if sep_cols <= 128 {
                vec![[0; 2]; sep_rows]
            } else {
                Vec::new()
            },
            air_row_band_max_seq: if sep_cols <= 128 {
                vec![[0; 8]; sep_rows]
            } else {
                Vec::new()
            },
            max_air_radius: Fixed::ZERO,
            max_surface_radius: Fixed::ZERO,
            max_normal_surface_radius: Fixed::ZERO,
            large_surface_rows: [0; 2],
            sep_cols,
            sep_rows,
            sep_shift,
            sep_cells: vec![SepCellMeta::default(); sep_total_cells],
            dirty_pending_cells: Vec::with_capacity(512),
            dirty_pending_rows: [0; 2],
            sep_nodes: Vec::with_capacity(1024),
            sep_slot_by_dense: Vec::with_capacity(1024),
            sep_row_bits: if sep_cols <= 128 {
                vec![[0; 2]; sep_rows]
            } else {
                Vec::new()
            },
            sep_row_max_r: vec![EMPTY_ROW_MAX_R; sep_rows],
            sep_row_max_pending: vec![0; sep_rows],
            sep_row_bands: if sep_cols <= 128 {
                vec![SepRowBands::EMPTY; sep_rows]
            } else {
                Vec::new()
            },
            packed: false,
            has_air_table: false,
            has_sep_tables: false,
            nodes: Vec::with_capacity(1024),
            scratch_unit_cells: Vec::with_capacity(1024),
            scratch_write_cursors: vec![0; total_cells],
        }
    }

    /// Clears all cell heads and nodes without freeing heap capacity.
    pub fn clear(&mut self) {
        self.cell_heads.fill(EMPTY_HEAD);
        self.cell_team_mask.fill(0);
        self.cell_domain_mask.fill(0);
        self.team_row_bits.fill([0; 2]);
        self.enemy_row_bits.fill([0; 2]);
        self.enemy_bounds = [(u16::MAX, 0, u16::MAX, 0); 8];
        self.sep_row_bits.fill([0; 2]);
        self.air_row_bits.fill([0; 2]);
        self.air_row_band_max_seq.fill([0; 8]);
        self.sep_row_max_r.fill(EMPTY_ROW_MAX_R);
        self.sep_row_max_pending.fill(0);
        self.sep_row_bands.fill(SepRowBands::EMPTY);
        self.sep_cells.fill(SepCellMeta::default());
        self.dirty_pending_cells.clear();
        self.dirty_pending_rows = [0; 2];
        self.air_cells.fill(AirCellMeta::default());
        self.packed = false;
        self.has_air_table = false;
        self.has_sep_tables = false;
        self.nodes.clear();
        self.air_nodes.clear();
        self.air_slot_by_dense.clear();
        self.max_air_radius = Fixed::ZERO;
        self.max_surface_radius = Fixed::ZERO;
        self.max_normal_surface_radius = Fixed::ZERO;
        self.large_surface_rows = [0; 2];
        self.sep_nodes.clear();
        self.sep_slot_by_dense.clear();
    }

    /// Rebuilds the spatial grid directly into contiguous CSR cell slices from `units`,
    /// preserving the exact per-cell reverse-`dense_idx` iteration order of [`Self::insert`],
    /// using a caller-supplied live combat-layer classifier `(spatial_domain, spatial_is_underwater)`.
    ///
    /// When `build_sep_tables` is `true`, also builds the compact air-only and surface-only
    /// separation tables consumed by `tick_movement`; combat-only rebuilds pass `false` to skip
    /// unnecessary scatter work.
    pub(crate) fn rebuild_from_units_classified(
        &mut self,
        units: &[UnitState],
        build_sep_tables: bool,
        classify: impl FnMut(&UnitState) -> (MoveDomain, bool),
    ) {
        self.rebuild_from_units_classified_with_landed(units, build_sep_tables, classify, |u| {
            u.move_domain == MoveDomain::Air
                && u.altitude < Fixed::from_ratio(1, 5)
                && !u.is_submerged
        });
    }

    #[expect(
        clippy::too_many_lines,
        reason = "two-pass zero-allocation CSR counting sort for full, air, and surface separation tables"
    )]
    pub(crate) fn rebuild_from_units_classified_with_landed(
        &mut self,
        units: &[UnitState],
        build_sep_tables: bool,
        mut classify: impl FnMut(&UnitState) -> (MoveDomain, bool),
        mut is_landed_air: impl FnMut(&UnitState) -> bool,
    ) {
        let total_cells = self.cols.saturating_mul(self.rows);
        let has_row_bits = self.cols <= 128;
        let has_sep_row_bits = self.sep_cols <= 128;
        let sep_cols = self.sep_cols;
        let sep_rows = self.sep_rows;
        self.cell_offsets.fill(0);
        self.cell_team_mask.fill(0);
        self.cell_domain_mask.fill(0);
        if has_row_bits {
            self.team_row_bits.fill([0; 2]);
            self.enemy_bounds = [(u16::MAX, 0, u16::MAX, 0); 8];
        }
        let build_air = units.len() < usize::from(u16::MAX);
        let build_sep = build_sep_tables && units.len() < usize::from(u16::MAX);
        // Sparse reset of previously occupied airborne cells via `air_row_bits` avoids
        // zeroing 16,384 empty cells on 128x128 maps every tick.
        if has_sep_row_bits {
            for (row, bits) in self.air_row_bits.iter_mut().enumerate() {
                if !row_bits_any(*bits) {
                    continue;
                }
                let row_offset = row.saturating_mul(sep_cols);
                let mut w0 = bits[0];
                while w0 != 0 {
                    let col = w0.trailing_zeros() as usize;
                    w0 &= w0 - 1;
                    if let Some(meta) = self.air_cells.get_mut(row_offset.saturating_add(col)) {
                        *meta = AirCellMeta::default();
                    }
                }
                let mut w1 = bits[1];
                while w1 != 0 {
                    let col = 64 + (w1.trailing_zeros() as usize);
                    w1 &= w1 - 1;
                    if let Some(meta) = self.air_cells.get_mut(row_offset.saturating_add(col)) {
                        *meta = AirCellMeta::default();
                    }
                }
                *bits = [0; 2];
                if let Some(bands) = self.air_row_band_max_seq.get_mut(row) {
                    *bands = [0; 8];
                }
            }
        } else {
            self.air_cells.fill(AirCellMeta::default());
        }
        self.max_air_radius = Fixed::ZERO;
        if build_sep {
            self.max_surface_radius = Fixed::ZERO;
            self.max_normal_surface_radius = Fixed::ZERO;
            self.large_surface_rows = [0; 2];
            for &c in &self.dirty_pending_cells {
                if let Some(meta) = self.sep_cells.get_mut(c as usize) {
                    meta.set_max_pending_q7(0);
                }
            }
            self.dirty_pending_cells.clear();
            self.dirty_pending_rows = [0; 2];
            if has_sep_row_bits {
                for (row, bits) in self.sep_row_bits.iter_mut().enumerate() {
                    if !row_bits_any(*bits) {
                        continue;
                    }
                    let row_offset = row.saturating_mul(sep_cols);
                    let mut w0 = bits[0];
                    while w0 != 0 {
                        let col = w0.trailing_zeros() as usize;
                        w0 &= w0 - 1;
                        if let Some(meta) = self.sep_cells.get_mut(row_offset.saturating_add(col)) {
                            *meta = SepCellMeta::default();
                        }
                    }
                    let mut w1 = bits[1];
                    while w1 != 0 {
                        let col = 64 + (w1.trailing_zeros() as usize);
                        w1 &= w1 - 1;
                        if let Some(meta) = self.sep_cells.get_mut(row_offset.saturating_add(col)) {
                            *meta = SepCellMeta::default();
                        }
                    }
                    *bits = [0; 2];
                }
                self.sep_row_bands.fill(SepRowBands::EMPTY);
            } else {
                self.sep_cells.fill(SepCellMeta::default());
                self.sep_row_max_r.fill(EMPTY_ROW_MAX_R);
                self.sep_row_max_pending.fill(0);
            }
        }
        self.scratch_unit_cells.clear();
        self.packed = true;
        self.has_air_table = build_air;
        self.has_sep_tables = build_sep;

        if units.is_empty() || total_cells == 0 {
            if has_row_bits {
                self.enemy_row_bits.fill([0; 2]);
            }
            self.nodes.clear();
            self.air_nodes.clear();
            self.air_slot_by_dense.clear();
            if build_sep {
                self.sep_nodes.clear();
                self.sep_slot_by_dense.clear();
            }
            return;
        }

        // Pass 1: count nodes per cell and compute bitmasks (+ air & optional surface sep counts).
        let cols = self.cols;
        let rows = self.rows;
        let mut any_air = false;
        let mut sep_radius_overflow = false;
        let mut air_radius_overflow = false;
        for (dense_idx, u) in units.iter().enumerate() {
            if u.is_embarked() {
                continue;
            }
            let Ok(idx_u32) = u32::try_from(dense_idx) else {
                continue;
            };
            let cx = self.cell_coord(u.pos.x, cols);
            let cy = self.cell_coord(u.pos.y, rows);
            let cell = cy.saturating_mul(cols).saturating_add(cx);
            let Ok(cell_u32) = u32::try_from(cell) else {
                continue;
            };
            if let Some(cnt) = self.cell_offsets.get_mut(cell + 1) {
                *cnt = cnt.saturating_add(1);
            }
            if has_row_bits {
                let bucket = usize::from(u.team.0).min(8);
                row_bits_set(&mut self.team_row_bits[bucket * rows + cy], cx);
            }
            let is_air_sep = unit_is_air_sep(u);
            let mut sep_cell_u32 = 0_u32;
            if is_air_sep && build_air {
                any_air = true;
                let r_raw = u.radius.to_raw().unsigned_abs();
                if r_raw >= SEP_RADIUS_LIMIT {
                    air_radius_overflow = true;
                }
                let scx = self.sep_cell_coord(u.pos.x, sep_cols);
                let scy = self.sep_cell_coord(u.pos.y, sep_rows);
                let air_cell = scy.saturating_mul(sep_cols).saturating_add(scx);
                sep_cell_u32 = u32::try_from(air_cell).unwrap_or(0);
                if let Some(meta) = self.air_cells.get_mut(air_cell) {
                    meta.end = meta.end.wrapping_add(1);
                }
                if has_sep_row_bits {
                    row_bits_set(&mut self.air_row_bits[scy], scx);
                }
                if u.radius > self.max_air_radius {
                    self.max_air_radius = u.radius;
                }
            }
            if build_sep {
                let unpushable_landed_air = is_air_sep
                    && !u.is_structure
                    && is_landed_air(u)
                    && !crate::movement::can_be_pushed(u);
                if (!is_air_sep && !u.is_structure) || unpushable_landed_air {
                    // Buildings block grid cells. Unpushable landed aircraft also participate in
                    // surface separation so ground units collide against immobilized craft (`SC-012`).
                    let scx = self.sep_cell_coord(u.pos.x, sep_cols);
                    let scy = self.sep_cell_coord(u.pos.y, sep_rows);
                    let sep_cell = scy.saturating_mul(sep_cols).saturating_add(scx);
                    sep_cell_u32 = u32::try_from(sep_cell).unwrap_or(0);
                    let r_raw = u.radius.to_raw().unsigned_abs();
                    if r_raw >= SEP_RADIUS_LIMIT {
                        sep_radius_overflow = true;
                    }
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "clamped to SEP_CELL_R_SAT (31) before u8 cast"
                    )]
                    let r_q2 = r_raw
                        .saturating_add(16_383)
                        .wrapping_shr(14)
                        .min(u32::from(SEP_CELL_R_SAT)) as u8;
                    if let Some(meta) = self.sep_cells.get_mut(sep_cell) {
                        meta.inc_end();
                        meta.raise_max_r_q2(r_q2);
                    }
                    if has_sep_row_bits {
                        row_bits_set(&mut self.sep_row_bits[scy], scx);
                        let band = (scx >> 4).min(7);
                        let r_q4_p1 = (r_raw.saturating_add(4_095).wrapping_shr(12).min(254) as u8)
                            .saturating_add(1);
                        if let Some(bands) = self.sep_row_bands.get_mut(scy)
                            && r_q4_p1 > bands.max_r_q4_p1[band]
                        {
                            bands.max_r_q4_p1[band] = r_q4_p1;
                        }
                    } else if let Some(row_r) = self.sep_row_max_r.get_mut(scy)
                        && (*row_r == EMPTY_ROW_MAX_R || r_raw > *row_r)
                    {
                        *row_r = r_raw;
                    }
                    if u.radius > self.max_surface_radius {
                        self.max_surface_radius = u.radius;
                    }
                    if u.radius <= LARGE_SURFACE_RADIUS_THRESHOLD {
                        if u.radius > self.max_normal_surface_radius {
                            self.max_normal_surface_radius = u.radius;
                        }
                    } else if scy < 128 {
                        row_bits_set(&mut self.large_surface_rows, scy);
                    }
                }
            }
            if let Some(tm) = self.cell_team_mask.get_mut(cell) {
                *tm |= team_mask_bit(u.team);
            }
            let (combat_domain, combat_sub) = classify(u);
            if let Some(dm) = self.cell_domain_mask.get_mut(cell) {
                *dm |= node_domain_bits(combat_domain, combat_sub);
            }
            self.scratch_unit_cells.push((
                idx_u32,
                cell_u32,
                sep_cell_u32,
                combat_domain,
                combat_sub,
            ));
        }

        if has_row_bits {
            let mut team_bounds = [(u16::MAX, 0_u16, u16::MAX, 0_u16); 8];
            for row in 0..rows {
                let mut p = [[0_u64; 2]; 9];
                for (b, slot) in p.iter_mut().enumerate() {
                    *slot = self.team_row_bits[b * rows + row];
                }
                let mut pref = [[0_u64; 2]; 9];
                let mut acc = [0_u64; 2];
                for b in 0..9 {
                    pref[b] = acc;
                    acc = row_bits_or(acc, p[b]);
                }
                let mut suff = [0_u64; 2];
                #[expect(clippy::cast_possible_truncation, reason = "rows <= 512 fits in u16")]
                let row_u16 = row as u16;
                for b in (0..9).rev() {
                    if b < 8 {
                        let eb = row_bits_or(pref[b], suff);
                        self.enemy_row_bits[b * rows + row] = eb;
                        if row_bits_any(eb) {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "bit indices are <= 127 and fit in u16"
                            )]
                            let min_c = if eb[0] != 0 {
                                eb[0].trailing_zeros() as u16
                            } else {
                                64 + eb[1].trailing_zeros() as u16
                            };
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "bit indices are <= 127 and fit in u16"
                            )]
                            let max_c = if eb[1] != 0 {
                                127 - eb[1].leading_zeros() as u16
                            } else {
                                63 - eb[0].leading_zeros() as u16
                            };
                            let tb = &mut team_bounds[b];
                            if min_c < tb.0 {
                                tb.0 = min_c;
                            }
                            if max_c > tb.1 {
                                tb.1 = max_c;
                            }
                            if row_u16 < tb.2 {
                                tb.2 = row_u16;
                            }
                            if row_u16 > tb.3 {
                                tb.3 = row_u16;
                            }
                        }
                    }
                    suff = row_bits_or(suff, p[b]);
                }
            }
            self.enemy_bounds = team_bounds;
        }

        let live_count = self.scratch_unit_cells.len();
        if live_count == 0 {
            self.nodes.clear();
            self.air_nodes.clear();
            self.air_slot_by_dense.clear();
            if build_sep {
                self.sep_nodes.clear();
                self.sep_slot_by_dense.clear();
            }
            return;
        }
        let build_air = build_air && !air_radius_overflow;
        let build_sep = build_sep && !sep_radius_overflow;
        self.has_air_table = build_air;
        self.has_sep_tables = build_sep;

        // Prefix sum for coarse combat cells (1,024 cells on 128x128).
        let mut acc = 0_u32;
        for c in 0..total_cells {
            if let Some(slot) = self.cell_offsets.get_mut(c + 1) {
                acc = acc.saturating_add(*slot);
                *slot = acc;
            }
            if let Some(cur) = self.scratch_write_cursors.get_mut(c) {
                *cur = acc;
            }
        }

        // Bitmask-sparse prefix sum for airborne cells: `meta.start` initializes to `end` and
        // decrements during Pass 2 scatter so it lands on the exact cell start with zero
        // `scratch_air_cursors` buffer and zero empty-cell iteration.
        let mut acc_air = 0_u16;
        if any_air && build_air {
            if has_sep_row_bits {
                for (row, &bits) in self.air_row_bits.iter().enumerate() {
                    if !row_bits_any(bits) {
                        continue;
                    }
                    let row_offset = row.saturating_mul(sep_cols);
                    let mut w0 = bits[0];
                    while w0 != 0 {
                        let col = w0.trailing_zeros() as usize;
                        w0 &= w0 - 1;
                        if let Some(meta) = self.air_cells.get_mut(row_offset.saturating_add(col)) {
                            let end = acc_air.wrapping_add(meta.end);
                            meta.start = end;
                            meta.end = end;
                            acc_air = end;
                        }
                    }
                    let mut w1 = bits[1];
                    while w1 != 0 {
                        let col = 64 + (w1.trailing_zeros() as usize);
                        w1 &= w1 - 1;
                        if let Some(meta) = self.air_cells.get_mut(row_offset.saturating_add(col)) {
                            let end = acc_air.wrapping_add(meta.end);
                            meta.start = end;
                            meta.end = end;
                            acc_air = end;
                        }
                    }
                }
            } else {
                for meta in &mut self.air_cells {
                    if meta.end != 0 {
                        let end = acc_air.wrapping_add(meta.end);
                        meta.start = end;
                        meta.end = end;
                        acc_air = end;
                    }
                }
            }
        }

        if self.nodes.len() < live_count {
            self.nodes.resize(live_count, EMPTY_NODE);
        } else {
            self.nodes.truncate(live_count);
        }
        let air_count = usize::from(acc_air);
        if self.air_nodes.len() < air_count {
            self.air_nodes.resize(air_count, EMPTY_AIR_NODE);
        } else {
            self.air_nodes.truncate(air_count);
        }
        if build_sep && any_air && build_air {
            if self.air_slot_by_dense.len() < units.len() {
                self.air_slot_by_dense.resize(units.len(), u16::MAX);
            }
            self.air_slot_by_dense[..units.len()].fill(u16::MAX);
        } else {
            self.air_slot_by_dense.clear();
        }

        if build_sep {
            let mut acc_sep = 0_u16;
            if has_sep_row_bits {
                for (row, &bits) in self.sep_row_bits.iter().enumerate() {
                    if !row_bits_any(bits) {
                        continue;
                    }
                    let row_offset = row.saturating_mul(sep_cols);
                    let mut w0 = bits[0];
                    while w0 != 0 {
                        let col = w0.trailing_zeros() as usize;
                        w0 &= w0 - 1;
                        if let Some(meta) = self.sep_cells.get_mut(row_offset.saturating_add(col)) {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "guarded units.len() < u16::MAX"
                            )]
                            let end = acc_sep.wrapping_add(meta.end() as u16);
                            meta.set_start_end(end, end);
                            acc_sep = end;
                        }
                    }
                    let mut w1 = bits[1];
                    while w1 != 0 {
                        let col = 64 + (w1.trailing_zeros() as usize);
                        w1 &= w1 - 1;
                        if let Some(meta) = self.sep_cells.get_mut(row_offset.saturating_add(col)) {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "guarded units.len() < u16::MAX"
                            )]
                            let end = acc_sep.wrapping_add(meta.end() as u16);
                            meta.set_start_end(end, end);
                            acc_sep = end;
                        }
                    }
                }
            } else {
                for meta in &mut self.sep_cells {
                    let cnt = meta.end();
                    if cnt != 0 {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "guarded units.len() < u16::MAX"
                        )]
                        let end = acc_sep.wrapping_add(cnt as u16);
                        meta.set_start_end(end, end);
                        acc_sep = end;
                    }
                }
            }

            let sep_count = usize::from(acc_sep);
            if self.sep_nodes.len() < sep_count {
                self.sep_nodes.resize(sep_count, EMPTY_SEP_NODE);
            } else {
                self.sep_nodes.truncate(sep_count);
            }

            for &(dense_idx, cell_u32, sep_cell_u32, combat_domain, combat_sub) in
                &self.scratch_unit_cells
            {
                let Some(u) = units.get(dense_idx as usize) else {
                    continue;
                };
                let cell = cell_u32 as usize;
                let is_air_sep = unit_is_air_sep(u);
                let pushable = crate::movement::can_be_pushed(u);
                let sep_flags = (u8::from(is_air_sep) * SEP_FLAG_AIR)
                    | (u8::from(pushable) * SEP_FLAG_PUSHABLE);
                if let Some(cursor) = self.scratch_write_cursors.get_mut(cell) {
                    *cursor = cursor.saturating_sub(1);
                    if let Some(slot) = self.nodes.get_mut(*cursor as usize) {
                        *slot = SpatialNode {
                            unit_id: u.id,
                            dense_idx,
                            team: u.team,
                            domain: combat_domain,
                            pos: u.pos,
                            radius: u.radius,
                            is_stealth: u.is_stealth,
                            is_submerged: combat_sub,
                            is_structure: u.is_structure,
                            sep_flags,
                            next: EMPTY_HEAD,
                        };
                    }
                }
                let landed_air = is_air_sep && !u.is_structure && is_landed_air(u);
                let unpushable_landed_air = landed_air && !pushable;
                let seq_key_u32 = if !pushable || u.creation_seq >= u64::from(u32::MAX) {
                    u32::MAX
                } else {
                    #[expect(clippy::cast_possible_truncation, reason = "guarded < u32::MAX")]
                    {
                        u.creation_seq as u32
                    }
                };
                let seq_22 = if u.creation_seq >= u64::from(SEP_SEQ_MAX) {
                    SEP_SEQ_MAX
                } else {
                    #[expect(clippy::cast_possible_truncation, reason = "guarded < SEP_SEQ_MAX")]
                    {
                        u.creation_seq as u32
                    }
                };
                let r_raw = u.radius.to_raw().unsigned_abs();
                let eff = u.pos + u.pending_sep_disp;
                if is_air_sep
                    && build_air
                    && let Some(meta) = self.air_cells.get_mut(sep_cell_u32 as usize)
                {
                    meta.start = meta.start.saturating_sub(1);
                    let dst = usize::from(meta.start);
                    if let Some(slot) = self.air_nodes.get_mut(dst) {
                        *slot = AirSepNode::new(
                            u.pos.x.to_raw(),
                            u.pos.y.to_raw(),
                            eff.x.to_raw(),
                            eff.y.to_raw(),
                            u.id,
                            dense_idx,
                            r_raw,
                            seq_22,
                            pushable,
                            landed_air,
                        );
                    }
                    if let Some(s) = self.air_slot_by_dense.get_mut(dense_idx as usize) {
                        *s = meta.start;
                    }
                    if seq_key_u32 > meta.max_seq {
                        meta.max_seq = seq_key_u32;
                    }
                    if has_sep_row_bits {
                        let sep_cell = sep_cell_u32 as usize;
                        let scy = if sep_cols == 128 {
                            sep_cell >> 7
                        } else {
                            sep_cell / sep_cols.max(1)
                        };
                        let scx = sep_cell - scy.saturating_mul(sep_cols);
                        let band = (scx >> 4).min(7);
                        if let Some(bands) = self.air_row_band_max_seq.get_mut(scy)
                            && seq_key_u32 > bands[band]
                        {
                            bands[band] = seq_key_u32;
                        }
                    }
                }
                if ((!is_air_sep && !u.is_structure) || unpushable_landed_air)
                    && let Some(meta) = self.sep_cells.get_mut(sep_cell_u32 as usize)
                {
                    let dst = meta.dec_start();
                    let seq_18 = if !pushable || u.creation_seq >= u64::from(SEP_CELL_SEQ_MAX) {
                        SEP_CELL_SEQ_MAX
                    } else {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "guarded < SEP_CELL_SEQ_MAX"
                        )]
                        {
                            u.creation_seq as u32
                        }
                    };
                    meta.raise_max_seq_18(seq_18);
                    if has_sep_row_bits {
                        let sep_cell = sep_cell_u32 as usize;
                        let scy = if sep_cols == 128 {
                            sep_cell >> 7
                        } else {
                            sep_cell / sep_cols.max(1)
                        };
                        let scx = sep_cell - scy.saturating_mul(sep_cols);
                        let band = (scx >> 4).min(7);
                        if let Some(bands) = self.sep_row_bands.get_mut(scy)
                            && seq_key_u32 > bands.max_seq[band]
                        {
                            bands.max_seq[band] = seq_key_u32;
                        }
                    }
                    if let Some(slot) = self.sep_nodes.get_mut(dst) {
                        *slot = SepSurfaceNode::new(
                            eff.x.to_raw(),
                            eff.y.to_raw(),
                            dense_idx,
                            r_raw,
                            seq_22,
                            u.is_submerged,
                            pushable,
                            unpushable_landed_air,
                        );
                    }
                }
            }

            // PERF-1: Order each multi-entry separation cell with non-pushable nodes first,
            // followed by pushable nodes in descending `creation_seq_22` order, enabling exact
            // early-break in `for_each_surface_sep_impl` once `creation_seq_22 < owner_seq`.
            let sort_sep_cell = |meta: SepCellMeta, sep_nodes: &mut [SepSurfaceNode]| {
                let start = meta.start();
                let end = meta.end();
                if end.saturating_sub(start) <= 1 {
                    return;
                }
                if let Some(node_slice) = sep_nodes.get_mut(start..end) {
                    for i in 1..node_slice.len() {
                        let key_node = node_slice[i];
                        let key = (
                            key_node.pushable(),
                            core::cmp::Reverse(key_node.creation_seq_22()),
                        );
                        let mut j = i;
                        while j > 0 {
                            let prev = node_slice[j - 1];
                            let prev_key =
                                (prev.pushable(), core::cmp::Reverse(prev.creation_seq_22()));
                            if prev_key <= key {
                                break;
                            }
                            node_slice[j] = prev;
                            j -= 1;
                        }
                        node_slice[j] = key_node;
                    }
                }
            };
            if has_sep_row_bits {
                for row in 0..sep_rows {
                    let bits = self.sep_row_bits[row];
                    if !row_bits_any(bits) {
                        continue;
                    }
                    let row_offset = row.saturating_mul(sep_cols);
                    let mut w0 = bits[0];
                    while w0 != 0 {
                        let col = w0.trailing_zeros() as usize;
                        w0 &= w0 - 1;
                        if let Some(&meta) = self.sep_cells.get(row_offset.saturating_add(col)) {
                            sort_sep_cell(meta, &mut self.sep_nodes);
                        }
                    }
                    let mut w1 = bits[1];
                    while w1 != 0 {
                        let col = 64 + (w1.trailing_zeros() as usize);
                        w1 &= w1 - 1;
                        if let Some(&meta) = self.sep_cells.get(row_offset.saturating_add(col)) {
                            sort_sep_cell(meta, &mut self.sep_nodes);
                        }
                    }
                }
            } else {
                for &meta in &self.sep_cells {
                    sort_sep_cell(meta, &mut self.sep_nodes);
                }
            }

            // Record each unit's final post-sort `sep_nodes` slot for O(1) live `eff_pos` updates.
            if self.sep_slot_by_dense.len() < units.len() {
                self.sep_slot_by_dense.resize(units.len(), u16::MAX);
            }
            self.sep_slot_by_dense[..units.len()].fill(u16::MAX);
            for (slot_idx, node) in self.sep_nodes.iter().enumerate() {
                if let Some(dst) = self.sep_slot_by_dense.get_mut(node.dense_idx() as usize) {
                    *dst = u16::try_from(slot_idx).unwrap_or(u16::MAX);
                }
            }
        } else {
            for &(dense_idx, cell_u32, sep_cell_u32, combat_domain, combat_sub) in
                &self.scratch_unit_cells
            {
                let Some(u) = units.get(dense_idx as usize) else {
                    continue;
                };
                let cell = cell_u32 as usize;
                let is_air_sep = unit_is_air_sep(u);
                let sep_flags = u8::from(is_air_sep) * SEP_FLAG_AIR;
                if let Some(cursor) = self.scratch_write_cursors.get_mut(cell) {
                    *cursor = cursor.saturating_sub(1);
                    if let Some(slot) = self.nodes.get_mut(*cursor as usize) {
                        *slot = SpatialNode {
                            unit_id: u.id,
                            dense_idx,
                            team: u.team,
                            domain: combat_domain,
                            pos: u.pos,
                            radius: u.radius,
                            is_stealth: u.is_stealth,
                            is_submerged: combat_sub,
                            is_structure: u.is_structure,
                            sep_flags,
                            next: EMPTY_HEAD,
                        };
                    }
                }
                if is_air_sep
                    && build_air
                    && let Some(meta) = self.air_cells.get_mut(sep_cell_u32 as usize)
                {
                    meta.start = meta.start.saturating_sub(1);
                    let dst = usize::from(meta.start);
                    let seq_22 = if u.creation_seq >= u64::from(SEP_SEQ_MAX) {
                        SEP_SEQ_MAX
                    } else {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "guarded < SEP_SEQ_MAX"
                        )]
                        {
                            u.creation_seq as u32
                        }
                    };
                    if let Some(slot) = self.air_nodes.get_mut(dst) {
                        *slot = AirSepNode::new(
                            u.pos.x.to_raw(),
                            u.pos.y.to_raw(),
                            u.pos.x.to_raw(),
                            u.pos.y.to_raw(),
                            u.id,
                            dense_idx,
                            u.radius.to_raw().unsigned_abs(),
                            seq_22,
                            false,
                            false,
                        );
                    }
                }
            }
        }
    }

    /// Returns the maximum collision radius among indexed airborne separation units.
    #[must_use]
    pub(crate) const fn max_air_radius(&self) -> Fixed {
        self.max_air_radius
    }

    /// Returns `true` if the compact airborne separation table (`air_nodes`) is populated.
    #[must_use]
    pub(crate) const fn has_air_table(&self) -> bool {
        self.has_air_table
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_packed(&self) -> bool {
        self.packed
    }

    /// Returns `true` if no unit entries are currently indexed in the grid.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Inserts a unit snapshot into its containing grid cell.
    #[expect(
        clippy::too_many_arguments,
        reason = "flat spatial node fields avoid extra indirection on the 5k-unit hot path"
    )]
    pub fn insert(
        &mut self,
        unit_id: UnitId,
        dense_idx: u32,
        team: TeamId,
        domain: MoveDomain,
        pos: Vec2Fx,
        radius: Fixed,
        is_stealth: bool,
        is_submerged: bool,
        is_structure: bool,
    ) {
        if self.packed {
            // Re-link existing packed CSR nodes into `cell_heads` before accepting incremental
            // inserts so previously packed entries remain visible and stale heads are cleared.
            self.cell_heads.fill(EMPTY_HEAD);
            let total_cells = self.cols.saturating_mul(self.rows);
            for cell in 0..total_cells {
                let start = self.cell_offsets.get(cell).copied().unwrap_or(0) as usize;
                let end = self.cell_offsets.get(cell + 1).copied().unwrap_or(0) as usize;
                if start < end {
                    for idx in (start..end).rev() {
                        if let Ok(idx_u32) = u32::try_from(idx) {
                            let prev = self.cell_heads[cell];
                            if let Some(node) = self.nodes.get_mut(idx) {
                                node.next = prev;
                            }
                            self.cell_heads[cell] = idx_u32;
                        }
                    }
                }
            }
            self.packed = false;
        }
        self.has_air_table = false;
        self.has_sep_tables = false;
        let cell = self.cell_index_for(pos);
        let Some(head_slot) = self.cell_heads.get_mut(cell) else {
            return;
        };
        let Ok(node_idx) = u32::try_from(self.nodes.len()) else {
            return;
        };
        let prev_head = *head_slot;
        *head_slot = node_idx;
        if let Some(tm) = self.cell_team_mask.get_mut(cell) {
            *tm |= team_mask_bit(team);
        }
        if let Some(dm) = self.cell_domain_mask.get_mut(cell) {
            *dm |= node_domain_bits(domain, is_submerged);
        }
        let is_air_sep = domain == MoveDomain::Air && !is_submerged;
        self.nodes.push(SpatialNode {
            unit_id,
            dense_idx,
            team,
            domain,
            pos,
            radius,
            is_stealth,
            is_submerged,
            is_structure,
            sep_flags: u8::from(is_air_sep) * SEP_FLAG_AIR,
            next: prev_head,
        });
    }

    /// Visits every node within `radius` (inclusive) of `center` in deterministic cell order.
    #[inline]
    pub fn for_each_in_radius(
        &self,
        center: Vec2Fx,
        radius: Fixed,
        mut visit: impl FnMut(&SpatialNode),
    ) {
        self.for_each_in_radius_until(center, radius, |node| {
            visit(node);
            true
        });
    }

    /// Visits nodes within `radius` (inclusive) of `center` in deterministic cell order,
    /// stopping immediately when `visit` returns `false`.
    pub fn for_each_in_radius_until(
        &self,
        center: Vec2Fx,
        radius: Fixed,
        mut visit: impl FnMut(&SpatialNode) -> bool,
    ) {
        if radius.to_raw() < 0 || self.nodes.is_empty() {
            return;
        }
        let (col_min, col_max, row_min, row_max) = self.cell_bounds(center, radius);
        let r_u32 = radius.to_raw().unsigned_abs();
        let center_raw_x = center.x.to_raw();
        let center_raw_y = center.y.to_raw();
        let r_sq_u64 = (r_u32 <= 3_037_000_499).then(|| {
            let r_u64 = u64::from(r_u32);
            r_u64 * r_u64
        });
        let r_sq_u128 = if r_sq_u64.is_some() {
            0
        } else {
            let r_raw = u128::from(r_u32);
            r_raw.saturating_mul(r_raw)
        };

        if self.packed {
            for row in row_min..=row_max {
                let row_offset = row.saturating_mul(self.cols);
                for col in col_min..=col_max {
                    let cell = row_offset.saturating_add(col);
                    let start = self.cell_offsets.get(cell).copied().unwrap_or(0) as usize;
                    let end = self.cell_offsets.get(cell + 1).copied().unwrap_or(0) as usize;
                    if start >= end {
                        continue;
                    }
                    if let Some(slice) = self.nodes.get(start..end) {
                        for node in slice {
                            if within_radius_sq(
                                center_raw_x,
                                center_raw_y,
                                node.pos,
                                r_u32,
                                r_sq_u64,
                                r_sq_u128,
                            ) && !visit(node)
                            {
                                return;
                            }
                        }
                    }
                }
            }
            return;
        }

        // Incremental linked-list fallback (used only by unit tests calling `SpatialGrid::insert`).
        for row in row_min..=row_max {
            let row_offset = row.saturating_mul(self.cols);
            for col in col_min..=col_max {
                let mut cur = self
                    .cell_heads
                    .get(row_offset.saturating_add(col))
                    .copied()
                    .unwrap_or(EMPTY_HEAD);
                while cur != EMPTY_HEAD {
                    let Some(node) = self.nodes.get(cur as usize) else {
                        break;
                    };
                    if within_radius_sq(
                        center_raw_x,
                        center_raw_y,
                        node.pos,
                        r_u32,
                        r_sq_u64,
                        r_sq_u128,
                    ) && !visit(node)
                    {
                        return;
                    }
                    cur = node.next;
                }
            }
        }
    }

    /// Visits only `MoveDomain::Air` units within `radius` in exact deterministic cell order
    /// using the compact `air_nodes` array.
    #[inline]
    pub(crate) fn for_each_air_in_radius_until(
        &self,
        center: Vec2Fx,
        radius: Fixed,
        mut visit: impl FnMut(UnitId, Vec2Fx) -> bool,
    ) {
        self.for_each_air_sep_until(center, radius, None, |uid, _, pos| visit(uid, pos));
    }

    /// Visits only `MoveDomain::Air` units within `radius` on the fine `2x2` separation sub-grid,
    /// skipping empty cells via `air_row_bits` and optionally filtering `(self_dense_idx, owner_seq)`
    /// before invoking `visit`.
    #[inline]
    #[expect(
        clippy::too_many_lines,
        reason = "hot air separation query with single-word 64-col fast path and cell_max_seq pruning"
    )]
    pub(crate) fn for_each_air_sep_until(
        &self,
        center: Vec2Fx,
        radius: Fixed,
        sep_owner_filter: Option<(u32, u64)>,
        mut visit: impl FnMut(UnitId, u32, Vec2Fx) -> bool,
    ) {
        if radius.to_raw() < 0 || self.nodes.is_empty() {
            return;
        }
        let r_u32 = radius.to_raw().unsigned_abs();
        if !self.packed || !self.has_air_table || r_u32 > 3_037_000_499 {
            self.for_each_in_radius_until(center, radius, |node| {
                if (node.sep_flags & SEP_FLAG_AIR) != 0 {
                    visit(node.unit_id, node.dense_idx, node.pos)
                } else {
                    true
                }
            });
            return;
        }
        if self.air_nodes.is_empty() {
            return;
        }
        let (col_min, col_max, row_min, row_max) = self.sep_cell_bounds(center, radius);
        let r_u64 = u64::from(r_u32);
        let r_sq = r_u64 * r_u64;
        let center_raw_x = center.x.to_raw();
        let center_raw_y = center.y.to_raw();
        let sep_cols = self.sep_cols;
        let use_air_row_bits = sep_cols <= 128 && col_min <= col_max;
        let col_mask = if use_air_row_bits {
            row_col_mask(col_min, col_max)
        } else {
            [0; 2]
        };

        let mut scan_cell = |cell: usize, stop: &mut bool| {
            let Some(&meta) = self.air_cells.get(cell) else {
                return;
            };
            if self.has_sep_tables
                && let Some((_, owner_seq)) = sep_owner_filter
                && meta.max_seq != u32::MAX
                && u64::from(meta.max_seq) < owner_seq
            {
                return;
            }
            let start = usize::from(meta.start);
            let end = usize::from(meta.end);
            if start >= end {
                return;
            }
            if let Some(node_slice) = self.air_nodes.get(start..end) {
                for node in node_slice {
                    let dx = center_raw_x.abs_diff(node.x);
                    if dx > r_u32 {
                        continue;
                    }
                    let dy = center_raw_y.abs_diff(node.y);
                    if dy > r_u32 {
                        continue;
                    }
                    if let Some((self_idx, owner_seq)) = sep_owner_filter {
                        let owner_seq_22 = u32::try_from(owner_seq.min(u64::from(SEP_SEQ_MAX)))
                            .unwrap_or(SEP_SEQ_MAX);
                        if node.dense_idx() == self_idx
                            || (node.pushable() && node.creation_seq_22() < owner_seq_22)
                        {
                            continue;
                        }
                    }
                    let d_sq = u64::from(dx) * u64::from(dx) + u64::from(dy) * u64::from(dy);
                    if d_sq <= r_sq
                        && !visit(
                            node.unit_id,
                            node.dense_idx(),
                            Vec2Fx::new(Fixed::from_raw(node.x), Fixed::from_raw(node.y)),
                        )
                    {
                        *stop = true;
                        return;
                    }
                }
            }
        };

        let mut stop = false;
        if use_air_row_bits && sep_cols <= 64 {
            let mask0 = col_mask[0];
            for row in row_min..=row_max {
                let mut w0 = self.air_row_bits[row][0] & mask0;
                if w0 == 0 {
                    continue;
                }
                let row_offset = row.saturating_mul(sep_cols);
                while w0 != 0 {
                    let col = w0.trailing_zeros() as usize;
                    w0 &= w0 - 1;
                    scan_cell(row_offset.saturating_add(col), &mut stop);
                    if stop {
                        return;
                    }
                }
            }
            return;
        }
        for row in row_min..=row_max {
            let row_offset = row.saturating_mul(sep_cols);
            if use_air_row_bits {
                let active = row_bits_and(self.air_row_bits[row], col_mask);
                let mut w0 = active[0];
                while w0 != 0 {
                    let col = w0.trailing_zeros() as usize;
                    w0 &= w0 - 1;
                    scan_cell(row_offset.saturating_add(col), &mut stop);
                    if stop {
                        return;
                    }
                }
                let mut w1 = active[1];
                while w1 != 0 {
                    let col = 64 + (w1.trailing_zeros() as usize);
                    w1 &= w1 - 1;
                    scan_cell(row_offset.saturating_add(col), &mut stop);
                    if stop {
                        return;
                    }
                }
            } else {
                for col in col_min..=col_max {
                    scan_cell(row_offset.saturating_add(col), &mut stop);
                    if stop {
                        return;
                    }
                }
            }
        }
    }

    /// Visits airborne separation units overlapping `my_eff` using live effective positions
    /// stored directly inside contiguous `32`-byte `AirSepNode` entries, pruning whole 16-col
    /// bands by `air_row_band_max_seq` and rejecting non-overlaps without touching `ContactScratch`.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "hot airborne separation query with band max-seq pruning and exact live effective-pos filtering"
    )]
    pub(crate) fn for_each_air_sep_exact_until(
        &self,
        my_eff: Vec2Fx,
        my_radius: Fixed,
        radius: Fixed,
        self_dense_idx: u32,
        owner_seq: u64,
        landed: bool,
        mut visit: impl FnMut(u32, Option<u64>, bool) -> bool,
    ) {
        if radius.to_raw() < 0 || self.nodes.is_empty() {
            return;
        }
        let r_u32 = radius.to_raw().unsigned_abs();
        if !self.packed || !self.has_air_table || !self.has_sep_tables || r_u32 > 3_037_000_499 {
            self.for_each_in_radius_until(my_eff, radius, |node| {
                if (node.sep_flags & SEP_FLAG_AIR) != 0 && node.dense_idx != self_dense_idx {
                    visit(node.dense_idx, None, false)
                } else {
                    true
                }
            });
            return;
        }
        if self.air_nodes.is_empty() {
            return;
        }
        // Centering directly at `my_eff` eliminates self-displacement slack from the cell window:
        // `|my_eff - pos_j| <= |my_eff - eff_j| + |eff_j - pos_j| < r_i + r_j + other_l1`.
        let (col_min, col_max, row_min, row_max) = self.sep_cell_bounds(my_eff, radius);
        let my_r_u32 = my_radius.to_raw().unsigned_abs();
        let eff_x = my_eff.x.to_raw();
        let eff_y = my_eff.y.to_raw();
        let owner_seq_22 =
            u32::try_from(owner_seq.min(u64::from(SEP_SEQ_MAX))).unwrap_or(SEP_SEQ_MAX);
        let sep_cols = self.sep_cols;
        let use_air_row_bits = sep_cols <= 128 && col_min <= col_max;
        let col_mask = if use_air_row_bits {
            row_col_mask(col_min, col_max)
        } else {
            [0; 2]
        };

        let mut scan_cell = |cell: usize, stop: &mut bool| {
            let Some(&meta) = self.air_cells.get(cell) else {
                return;
            };
            if meta.max_seq != u32::MAX && u64::from(meta.max_seq) < owner_seq {
                return;
            }
            let start = usize::from(meta.start);
            let end = usize::from(meta.end);
            if start >= end {
                return;
            }
            if let Some(node_slice) = self.air_nodes.get(start..end) {
                for node in node_slice {
                    if node.is_landed() != landed {
                        continue;
                    }
                    if node.pushable() && node.creation_seq_22() < owner_seq_22 {
                        continue;
                    }
                    let sum_r = my_r_u32.saturating_add(node.radius_raw());
                    let dx = eff_x.abs_diff(node.eff_x);
                    if dx >= sum_r {
                        continue;
                    }
                    let dy = eff_y.abs_diff(node.eff_y);
                    if dy >= sum_r {
                        continue;
                    }
                    let didx = node.dense_idx();
                    if didx == self_dense_idx {
                        continue;
                    }
                    let sum_r_u64 = u64::from(sum_r);
                    let d_sq = u64::from(dx) * u64::from(dx) + u64::from(dy) * u64::from(dy);
                    if d_sq < sum_r_u64 * sum_r_u64
                        && !visit(didx, Some(d_sq), node.has_exact_seq())
                    {
                        *stop = true;
                        return;
                    }
                }
            }
        };

        let mut stop = false;
        for row in row_min..=row_max {
            let row_offset = row.saturating_mul(sep_cols);
            if use_air_row_bits {
                let mut active = row_bits_and(self.air_row_bits[row], col_mask);
                if !row_bits_any(active) {
                    continue;
                }
                let first_col = if active[0] != 0 {
                    active[0].trailing_zeros() as usize
                } else {
                    64 + (active[1].trailing_zeros() as usize)
                };
                let last_col = if active[1] != 0 {
                    127 - (active[1].leading_zeros() as usize)
                } else {
                    63 - (active[0].leading_zeros() as usize)
                };
                let b_lo = (first_col >> 4).min(7);
                let b_hi = (last_col >> 4).min(7);
                let s_bands = &self.air_row_band_max_seq[row];
                for (b, &sb) in s_bands.iter().enumerate().take(b_hi + 1).skip(b_lo) {
                    if sb != u32::MAX && u64::from(sb) < owner_seq {
                        let w = b >> 2;
                        let shift = (b & 3) << 4;
                        active[w] &= !(0xFFFF_u64 << shift);
                    }
                }
                let mut w0 = active[0];
                while w0 != 0 {
                    let col = w0.trailing_zeros() as usize;
                    w0 &= w0 - 1;
                    scan_cell(row_offset.saturating_add(col), &mut stop);
                    if stop {
                        return;
                    }
                }
                let mut w1 = active[1];
                while w1 != 0 {
                    let col = 64 + (w1.trailing_zeros() as usize);
                    w1 &= w1 - 1;
                    scan_cell(row_offset.saturating_add(col), &mut stop);
                    if stop {
                        return;
                    }
                }
            } else {
                for col in col_min..=col_max {
                    scan_cell(row_offset.saturating_add(col), &mut stop);
                    if stop {
                        return;
                    }
                }
            }
        }
    }

    /// Clears per-cell and per-row live pending-displacement bounds before a separation buffering pass.
    #[inline]
    pub(crate) fn reset_cell_pending_slack(&mut self) {
        if self.dirty_pending_cells.is_empty() && !row_bits_any(self.dirty_pending_rows) {
            return;
        }
        for &c in &self.dirty_pending_cells {
            if let Some(meta) = self.sep_cells.get_mut(c as usize) {
                meta.set_max_pending_q7(0);
            }
        }
        self.dirty_pending_cells.clear();
        if self.sep_row_bands.is_empty() {
            self.sep_row_max_pending.fill(0);
        } else {
            let mut w0 = self.dirty_pending_rows[0];
            while w0 != 0 {
                let row = w0.trailing_zeros() as usize;
                w0 &= w0 - 1;
                if let Some(bands) = self.sep_row_bands.get_mut(row) {
                    bands.max_pending_q7 = [0; 8];
                }
            }
            let mut w1 = self.dirty_pending_rows[1];
            while w1 != 0 {
                let row = 64 + (w1.trailing_zeros() as usize);
                w1 &= w1 - 1;
                if let Some(bands) = self.sep_row_bands.get_mut(row) {
                    bands.max_pending_q7 = [0; 8];
                }
            }
            self.dirty_pending_rows = [0; 2];
        }
    }

    /// Returns a unit's cached surface separation slot (`u16::MAX` if unindexed).
    #[inline]
    pub(crate) fn sep_slot_for_dense(&self, dense_idx: usize) -> u16 {
        self.sep_slot_by_dense
            .get(dense_idx)
            .copied()
            .unwrap_or(u16::MAX)
    }

    /// Returns a unit's cached airborne separation slot (`u16::MAX` if unindexed).
    #[inline]
    pub(crate) fn air_slot_for_dense(&self, dense_idx: usize) -> u16 {
        self.air_slot_by_dense
            .get(dense_idx)
            .copied()
            .unwrap_or(u16::MAX)
    }

    /// Updates a surface separation node's cached live effective position directly by slot (`O(1)`).
    #[inline]
    pub(crate) fn update_sep_eff_pos_slot(&mut self, slot: u16, eff_pos: Vec2Fx) {
        if slot != u16::MAX
            && let Some(node) = self.sep_nodes.get_mut(usize::from(slot))
        {
            node.eff_x = eff_pos.x.to_raw();
            node.eff_y = eff_pos.y.to_raw();
        }
    }

    /// Updates an airborne separation node's cached live effective position directly by slot (`O(1)`).
    #[inline]
    pub(crate) fn update_air_eff_pos_slot(&mut self, slot: u16, eff_pos: Vec2Fx) {
        if slot != u16::MAX
            && let Some(node) = self.air_nodes.get_mut(usize::from(slot))
        {
            node.eff_x = eff_pos.x.to_raw();
            node.eff_y = eff_pos.y.to_raw();
        }
    }

    /// Records a unit's pending separation displacement L1 bound (`Q16.16` raw) in its cached
    /// separation sub-grid cell and 16-column row band, short-circuiting immediately when the
    /// cell's existing `q7` bound already covers `l1_raw`.
    #[inline]
    pub(crate) fn record_cell_pending_slack_idx(
        &mut self,
        sep_cell: usize,
        sep_row: usize,
        l1_raw: u32,
    ) {
        if l1_raw == 0 {
            return;
        }
        let l1_q7 = pending_l1_to_q7(l1_raw);
        let Some(meta) = self.sep_cells.get_mut(sep_cell) else {
            return;
        };
        let prev_q7 = meta.max_pending_q7();
        if l1_q7 <= prev_q7 {
            return;
        }
        if prev_q7 == 0
            && let Ok(c_u32) = u32::try_from(sep_cell)
        {
            self.dirty_pending_cells.push(c_u32);
        }
        meta.set_max_pending_q7(l1_q7);
        if !self.sep_row_bands.is_empty() {
            if let Some(bands) = self.sep_row_bands.get_mut(sep_row) {
                let col = sep_cell.saturating_sub(sep_row.saturating_mul(self.sep_cols));
                let band = (col >> 4).min(7);
                if l1_q7 > bands.max_pending_q7[band] {
                    bands.max_pending_q7[band] = l1_q7;
                    if sep_row < 128 {
                        row_bits_set(&mut self.dirty_pending_rows, sep_row);
                    }
                }
            }
        } else if let Some(rslot) = self.sep_row_max_pending.get_mut(sep_row)
            && l1_raw > *rslot
        {
            *rslot = l1_raw;
        }
    }

    /// Visits non-air surface units overlapping `my_eff` using live effective coordinates stored
    /// directly inside contiguous `SepSurfaceNode` entries, pruning whole rows and 16-col bands
    /// via exact triangle-inequality displacement slack bounds.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "hot surface separation query with exact live effective position overlap filtering"
    )]
    pub(crate) fn for_each_surface_sep_exact_until(
        &self,
        my_eff: Vec2Fx,
        my_radius: Fixed,
        max_query_radius: Fixed,
        other_disp_slack: Fixed,
        self_dense_idx: u32,
        filter_older_pushable: bool,
        owner_seq: u64,
        submerged: bool,
        visit: impl FnMut(&SepSurfaceNode, Option<u64>) -> bool,
    ) {
        // Centering directly at `my_eff` removes `my_l1_raw` completely from every row/cell bound
        // because `|my_eff - pos_j| <= |my_eff - eff_j| + |eff_j - pos_j| < r_i + r_j + other_l1`.
        self.for_each_surface_sep_impl(
            my_eff,
            Some(my_eff),
            my_radius,
            max_query_radius,
            0,
            other_disp_slack,
            self_dense_idx,
            filter_older_pushable,
            owner_seq,
            submerged,
            visit,
        );
    }

    /// Visits non-air surface units within `min(max_query_radius, my_radius + other_radius + cell_slack)`
    /// on the fine separation sub-grid, pruning whole rows via per-row max radius/pending bounds
    /// and skipping empty cells via `sep_row_bits`.
    #[cfg(test)]
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "preserves direct SpatialGrid test harness contract"
    )]
    pub(crate) fn for_each_surface_sep_until(
        &self,
        center: Vec2Fx,
        my_radius: Fixed,
        max_query_radius: Fixed,
        my_l1_raw: u32,
        global_disp_slack: Fixed,
        self_dense_idx: u32,
        filter_older_pushable: bool,
        owner_seq: u64,
        submerged: bool,
        visit: impl FnMut(&SepSurfaceNode, Option<u64>) -> bool,
    ) {
        self.for_each_surface_sep_impl(
            center,
            None,
            my_radius,
            max_query_radius,
            my_l1_raw,
            global_disp_slack,
            self_dense_idx,
            filter_older_pushable,
            owner_seq,
            submerged,
            visit,
        );
    }

    #[inline]
    #[expect(
        clippy::cast_possible_wrap,
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "hot surface separation query with banded row pruning, bitmask empty-cell skip, and contiguous live-pos filtering"
    )]
    fn for_each_surface_sep_impl(
        &self,
        center: Vec2Fx,
        exact_my_eff: Option<Vec2Fx>,
        my_radius: Fixed,
        max_query_radius: Fixed,
        my_l1_raw: u32,
        global_disp_slack: Fixed,
        self_dense_idx: u32,
        filter_older_pushable: bool,
        owner_seq: u64,
        submerged: bool,
        mut visit: impl FnMut(&SepSurfaceNode, Option<u64>) -> bool,
    ) {
        if max_query_radius.to_raw() < 0 || self.nodes.is_empty() {
            return;
        }
        let r_u32 = max_query_radius.to_raw().unsigned_abs();
        if !self.packed || !self.has_sep_tables {
            self.for_each_in_radius_until(center, max_query_radius, |node| {
                if (node.sep_flags & SEP_FLAG_AIR) != 0 || node.is_structure {
                    return true;
                }
                let sep = SepSurfaceNode::new(
                    node.pos.x.to_raw(),
                    node.pos.y.to_raw(),
                    node.dense_idx,
                    node.radius
                        .to_raw()
                        .unsigned_abs()
                        .min(SEP_RADIUS_LIMIT - 1),
                    SEP_SEQ_MAX,
                    node.is_submerged,
                    (node.sep_flags & SEP_FLAG_PUSHABLE) != 0,
                    false,
                );
                if sep.dense_idx() == self_dense_idx || sep.is_submerged() != submerged {
                    return true;
                }
                visit(&sep, None)
            });
            return;
        }
        if self.sep_nodes.is_empty() {
            return;
        }
        let owner_seq_22 =
            u32::try_from(owner_seq.min(u64::from(SEP_SEQ_MAX))).unwrap_or(SEP_SEQ_MAX);
        if r_u32 > 3_037_000_499 {
            let (col_min, col_max, row_min, row_max) =
                self.sep_cell_bounds(center, max_query_radius);
            let r_raw = u128::from(r_u32);
            let r_sq_u128 = r_raw.saturating_mul(r_raw);
            let center_raw_x = center.x.to_raw();
            let center_raw_y = center.y.to_raw();
            for row in row_min..=row_max {
                let row_offset = row.saturating_mul(self.sep_cols);
                for col in col_min..=col_max {
                    let cell = row_offset.saturating_add(col);
                    let Some(&meta) = self.sep_cells.get(cell) else {
                        continue;
                    };
                    let (start, end) = (meta.start(), meta.end());
                    if let Some(sep_slice) = self.sep_nodes.get(start..end) {
                        for node in sep_slice {
                            if node.dense_idx() == self_dense_idx
                                || (filter_older_pushable
                                    && node.pushable()
                                    && node.creation_seq_22() < owner_seq_22)
                                || node.is_submerged() != submerged
                            {
                                continue;
                            }
                            let dx = center_raw_x.abs_diff(node.eff_x);
                            let dy = center_raw_y.abs_diff(node.eff_y);
                            let d_sq_128 =
                                u128::from(dx) * u128::from(dx) + u128::from(dy) * u128::from(dy);
                            if d_sq_128 <= r_sq_u128 && !visit(node, None) {
                                return;
                            }
                        }
                    }
                }
            }
            return;
        }
        // P2CM-021 / P4CM-002: Use exact unclamped pairwise pending-displacement slack so dense
        // clumps where accumulated pending L1 exceeds 1.3 tiles never drop genuine overlaps.
        let sep_disp_slack = global_disp_slack.max(Fixed::ZERO);
        let live_bound = if self.max_surface_radius > Fixed::ZERO {
            max_query_radius.min(
                my_radius
                    .saturating_add(self.max_surface_radius)
                    .saturating_add(sep_disp_slack),
            )
        } else {
            max_query_radius
        };
        let (mut col_min, mut col_max, mut row_min, mut row_max) =
            self.sep_cell_bounds(center, live_bound);
        let sep_cols = self.sep_cols;
        let sep_rows = self.sep_rows;
        // Exact outlier-radius tightening: if `max_surface_radius > 1.5` is caused by rare giant
        // units (e.g., `modular_spider`), and NONE of the rows in `[row_min..=row_max]` contain
        // any large unit, every reachable neighbor has `radius <= max_normal_surface_radius`.
        if sep_rows <= 128
            && self.max_surface_radius > LARGE_SURFACE_RADIUS_THRESHOLD
            && row_min <= row_max
            && !row_bits_any(row_bits_and(
                self.large_surface_rows,
                row_col_mask(row_min, row_max),
            ))
        {
            let normal_bound = max_query_radius.min(
                my_radius
                    .saturating_add(self.max_normal_surface_radius)
                    .saturating_add(sep_disp_slack),
            );
            (col_min, col_max, row_min, row_max) = self.sep_cell_bounds(center, normal_bound);
        }
        let my_r_u32 = my_radius.to_raw().unsigned_abs();
        let center_raw_x = center.x.to_raw();
        let center_raw_y = center.y.to_raw();
        let my_eff_raw = exact_my_eff.map(|e| (e.x.to_raw(), e.y.to_raw()));
        let center_i64_x = i64::from(center_raw_x);
        let center_i64_y = i64::from(center_raw_y);
        let cell_width_i64 = self.sep_shift.map(|s| 1_i64 << s);
        let use_sep_row_bits = sep_cols <= 128 && col_min <= col_max;
        let col_mask = if use_sep_row_bits {
            row_col_mask(col_min, col_max)
        } else {
            [0; 2]
        };

        let mut scan_cell =
            |col: usize, cell: usize, min_dist_y_opt: Option<u64>, stop: &mut bool| {
                let Some(&meta) = self.sep_cells.get(cell) else {
                    return;
                };
                let (start, end) = (meta.start(), meta.end());
                if start >= end {
                    return;
                }
                let cell_max_seq = meta.max_seq_18();
                if filter_older_pushable
                    && cell_max_seq != SEP_CELL_SEQ_MAX
                    && u64::from(cell_max_seq) < owner_seq
                {
                    return;
                }
                // Single-occupant fast path for exact live-`eff` queries: skip 40+ instructions of
                // cell bounding-box arithmetic and test the single 16-byte `SepSurfaceNode` directly.
                if let Some((eff_x, eff_y)) = my_eff_raw
                    && end - start == 1
                {
                    if let Some(node) = self.sep_nodes.get(start) {
                        if filter_older_pushable
                            && node.pushable()
                            && node.creation_seq_22() < owner_seq_22
                        {
                            return;
                        }
                        let sum_r = my_r_u32.saturating_add(node.radius_raw());
                        let dx = eff_x.abs_diff(node.eff_x);
                        if dx >= sum_r {
                            return;
                        }
                        let dy = eff_y.abs_diff(node.eff_y);
                        if dy >= sum_r {
                            return;
                        }
                        if node.dense_idx() == self_dense_idx || node.is_submerged() != submerged {
                            return;
                        }
                        let sum_r_u64 = u64::from(sum_r);
                        let d_sq = u64::from(dx) * u64::from(dx) + u64::from(dy) * u64::from(dy);
                        if d_sq < sum_r_u64 * sum_r_u64 && !visit(node, Some(d_sq)) {
                            *stop = true;
                        }
                    }
                    return;
                }
                let cell_radius_q2 = meta.max_r_q2();
                let cell_max_r = if cell_radius_q2 == SEP_CELL_R_SAT {
                    r_u32
                } else {
                    u32::from(cell_radius_q2) << 14
                };
                let cell_pending_q7 = meta.max_pending_q7();
                let (cell_slack_raw, my_r_plus_slack, eff_r_u32) =
                    if cell_pending_q7 == SEP_CELL_PENDING_SAT {
                        // Saturated `511` acts as an unbounded slack sentinel (`P4CM-002`).
                        (u32::MAX, r_u32, r_u32)
                    } else {
                        let cell_other_l1 = u32::from(cell_pending_q7) << 9;
                        let cell_slack_raw = my_l1_raw.saturating_add(cell_other_l1);
                        let my_r_plus_slack = my_r_u32.saturating_add(cell_slack_raw);
                        let eff_r_u32 = r_u32.min(my_r_plus_slack.saturating_add(cell_max_r));
                        (cell_slack_raw, my_r_plus_slack, eff_r_u32)
                    };
                let eff_r_u64 = u64::from(eff_r_u32);
                let eff_r_sq = eff_r_u64 * eff_r_u64;

                if let (Some(cr), Some(min_dist_y)) = (cell_width_i64, min_dist_y_opt) {
                    if min_dist_y > eff_r_u64 {
                        return;
                    }
                    let col_lo = (col as i64).saturating_mul(cr);
                    let col_hi = ((col + 1) as i64).saturating_mul(cr);
                    let min_dist_x = if col > 0 && center_i64_x < col_lo {
                        (col_lo - center_i64_x).unsigned_abs()
                    } else if col + 1 < sep_cols && center_i64_x >= col_hi {
                        (center_i64_x - col_hi).unsigned_abs()
                    } else {
                        0
                    };
                    if min_dist_x > eff_r_u64
                        || min_dist_x
                            .saturating_mul(min_dist_x)
                            .saturating_add(min_dist_y.saturating_mul(min_dist_y))
                            > eff_r_sq
                    {
                        return;
                    }
                }

                let Some(sep_slice) = self.sep_nodes.get(start..end) else {
                    return;
                };
                if let Some((eff_x, eff_y)) = my_eff_raw {
                    for node in sep_slice {
                        if filter_older_pushable
                            && node.pushable()
                            && node.creation_seq_22() < owner_seq_22
                        {
                            // Cells store non-pushable nodes first, then pushable nodes sorted by
                            // descending `creation_seq_22` (`PERF-1`), so all remaining entries
                            // in this cell are older pushable bodies and can be skipped safely.
                            break;
                        }
                        let sum_r = my_r_u32.saturating_add(node.radius_raw());
                        let dx = eff_x.abs_diff(node.eff_x);
                        if dx >= sum_r {
                            continue;
                        }
                        let dy = eff_y.abs_diff(node.eff_y);
                        if dy >= sum_r {
                            continue;
                        }
                        if node.dense_idx() == self_dense_idx || node.is_submerged() != submerged {
                            continue;
                        }
                        let sum_r_u64 = u64::from(sum_r);
                        let d_sq = u64::from(dx) * u64::from(dx) + u64::from(dy) * u64::from(dy);
                        if d_sq < sum_r_u64 * sum_r_u64 && !visit(node, Some(d_sq)) {
                            *stop = true;
                            return;
                        }
                    }
                } else {
                    let exact_zero_slack = cell_slack_raw == 0;
                    for node in sep_slice {
                        if filter_older_pushable
                            && node.pushable()
                            && node.creation_seq_22() < owner_seq_22
                        {
                            break;
                        }
                        let dx = center_raw_x.abs_diff(node.eff_x);
                        if dx > eff_r_u32 {
                            continue;
                        }
                        let dy = center_raw_y.abs_diff(node.eff_y);
                        if dy > eff_r_u32 {
                            continue;
                        }
                        if node.dense_idx() == self_dense_idx || node.is_submerged() != submerged {
                            continue;
                        }
                        let pair_r = r_u32.min(my_r_plus_slack.saturating_add(node.radius_raw()));
                        if dx > pair_r || dy > pair_r {
                            continue;
                        }
                        let pair_r_u64 = u64::from(pair_r);
                        let d_sq = u64::from(dx) * u64::from(dx) + u64::from(dy) * u64::from(dy);
                        let pass = if exact_zero_slack {
                            d_sq < pair_r_u64 * pair_r_u64
                        } else {
                            d_sq <= pair_r_u64 * pair_r_u64
                        };
                        if pass && !visit(node, exact_zero_slack.then_some(d_sq)) {
                            *stop = true;
                            return;
                        }
                    }
                }
            };

        let mut stop = false;
        let max_col_i64 = sep_cols.saturating_sub(1) as i64;
        for row in row_min..=row_max {
            let (row_max_r, row_other_l1, active_row_bits) = if use_sep_row_bits {
                let mut active = row_bits_and(self.sep_row_bits[row], col_mask);
                if !row_bits_any(active) {
                    continue;
                }
                let first_col = if active[0] != 0 {
                    active[0].trailing_zeros() as usize
                } else {
                    64 + (active[1].trailing_zeros() as usize)
                };
                let last_col = if active[1] != 0 {
                    127 - (active[1].leading_zeros() as usize)
                } else {
                    63 - (active[0].leading_zeros() as usize)
                };
                let b_lo = (first_col >> 4).min(7);
                let b_hi = (last_col >> 4).min(7);
                let bands = &self.sep_row_bands[row];
                let mut b_max_r_p1 = 0_u8;
                let mut b_max_p_q7 = 0_u16;
                for b in b_lo..=b_hi {
                    if filter_older_pushable
                        && bands.max_seq[b] != u32::MAX
                        && u64::from(bands.max_seq[b]) < owner_seq
                    {
                        let w = b >> 2;
                        let shift = (b & 3) << 4;
                        active[w] &= !(0xFFFF_u64 << shift);
                        continue;
                    }
                    let br = bands.max_r_q4_p1[b];
                    if br > b_max_r_p1 {
                        b_max_r_p1 = br;
                    }
                    let bp = bands.max_pending_q7[b];
                    if bp > b_max_p_q7 {
                        b_max_p_q7 = bp;
                    }
                }
                if !row_bits_any(active) || b_max_r_p1 == 0 {
                    continue;
                }
                let b_max_r = if b_max_r_p1 == 255 {
                    r_u32
                } else {
                    u32::from(b_max_r_p1 - 1) << 12
                };
                let b_max_p = if b_max_p_q7 == SEP_CELL_PENDING_SAT {
                    r_u32
                } else {
                    u32::from(b_max_p_q7) << 9
                };
                (b_max_r, b_max_p, active)
            } else {
                let r_mr = self
                    .sep_row_max_r
                    .get(row)
                    .copied()
                    .unwrap_or(EMPTY_ROW_MAX_R);
                if r_mr == EMPTY_ROW_MAX_R {
                    continue;
                }
                let r_op = self
                    .sep_row_max_pending
                    .get(row)
                    .copied()
                    .unwrap_or(u32::MAX);
                (r_mr, r_op, [0; 2])
            };
            let row_slack = my_l1_raw.saturating_add(row_other_l1);
            let row_eff_r_u32 =
                r_u32.min(my_r_u32.saturating_add(row_max_r).saturating_add(row_slack));
            let min_dist_y_opt = cell_width_i64.map(|cr| {
                let row_lo = (row as i64).saturating_mul(cr);
                let row_hi = ((row + 1) as i64).saturating_mul(cr);
                if row > 0 && center_i64_y < row_lo {
                    (row_lo - center_i64_y).unsigned_abs()
                } else if row + 1 < sep_rows && center_i64_y >= row_hi {
                    (center_i64_y - row_hi).unsigned_abs()
                } else {
                    0
                }
            });
            let row_eff_r_u64 = u64::from(row_eff_r_u32);
            if let Some(min_dist_y) = min_dist_y_opt
                && min_dist_y > row_eff_r_u64
            {
                continue;
            }
            // Narrow the column window for this row using the exact circular chord at `min_dist_y`
            // so corner cells outside the search circle never touch the 256 KB `sep_cells` array.
            let (r_cmin, r_cmax) = if let Some(shift) = self.sep_shift {
                let re_u64 = if let Some(min_dist_y) = min_dist_y_opt
                    && min_dist_y > 0
                {
                    let rem = row_eff_r_u64
                        .saturating_mul(row_eff_r_u64)
                        .saturating_sub(min_dist_y.saturating_mul(min_dist_y));
                    crate::fast_math::fast_isqrt_u64(rem)
                        .saturating_add(1)
                        .min(row_eff_r_u64)
                } else {
                    row_eff_r_u64
                };
                let re = i64::try_from(re_u64).unwrap_or(i64::from(row_eff_r_u32));
                #[expect(
                    clippy::cast_sign_loss,
                    clippy::cast_possible_truncation,
                    reason = "clamped to 0..=sep_cols-1"
                )]
                let lo = ((center_i64_x - re) >> shift).clamp(0, max_col_i64) as usize;
                #[expect(
                    clippy::cast_sign_loss,
                    clippy::cast_possible_truncation,
                    reason = "clamped to 0..=sep_cols-1"
                )]
                let hi = ((center_i64_x + re) >> shift).clamp(0, max_col_i64) as usize;
                (lo.max(col_min), hi.min(col_max))
            } else {
                (col_min, col_max)
            };
            if r_cmin > r_cmax {
                continue;
            }
            let row_offset = row.saturating_mul(sep_cols);
            if use_sep_row_bits {
                let active = if r_cmin == col_min && r_cmax == col_max {
                    active_row_bits
                } else {
                    row_bits_and(active_row_bits, row_col_mask(r_cmin, r_cmax))
                };
                let mut w0 = active[0];
                while w0 != 0 {
                    let col = w0.trailing_zeros() as usize;
                    w0 &= w0 - 1;
                    scan_cell(
                        col,
                        row_offset.saturating_add(col),
                        min_dist_y_opt,
                        &mut stop,
                    );
                    if stop {
                        return;
                    }
                }
                let mut w1 = active[1];
                while w1 != 0 {
                    let col = 64 + (w1.trailing_zeros() as usize);
                    w1 &= w1 - 1;
                    scan_cell(
                        col,
                        row_offset.saturating_add(col),
                        min_dist_y_opt,
                        &mut stop,
                    );
                    if stop {
                        return;
                    }
                }
            } else {
                for col in r_cmin..=r_cmax {
                    scan_cell(
                        col,
                        row_offset.saturating_add(col),
                        min_dist_y_opt,
                        &mut stop,
                    );
                    if stop {
                        return;
                    }
                }
            }
        }
    }

    /// Visits enemy nodes (`node.team != exclude_team`) within `radius` whose cell matches
    /// `domain_mask`, skipping friendly-only and domain-mismatched cells in `O(1)`.
    pub(crate) fn for_each_enemy_in_radius_dsq(
        &self,
        center: Vec2Fx,
        radius: Fixed,
        exclude_team: TeamId,
        domain_mask: u8,
        mut visit: impl FnMut(&SpatialNode, u64),
    ) {
        if radius.to_raw() < 0 || self.nodes.is_empty() || domain_mask == 0 {
            return;
        }
        let r_u32 = radius.to_raw().unsigned_abs();
        if !self.packed || r_u32 > 3_037_000_499 {
            self.for_each_in_radius(center, radius, |node| {
                if node.team != exclude_team {
                    let d_sq = u64::try_from(center.distance_sq_raw(node.pos)).unwrap_or(u64::MAX);
                    visit(node, d_sq);
                }
            });
            return;
        }
        let enemy_mask = enemy_team_mask(exclude_team);
        let (col_min, col_max, row_min, row_max) = self.cell_bounds(center, radius);
        let use_row_bits = self.cols <= 128 && exclude_team.0 < 8 && col_min <= col_max;
        let col_mask = if use_row_bits {
            row_col_mask(col_min, col_max)
        } else {
            [0; 2]
        };
        let row_bits_base = usize::from(exclude_team.0) * self.rows;
        if use_row_bits {
            let mut any_enemy = false;
            for row in row_min..=row_max {
                if row_bits_any(row_bits_and(
                    self.enemy_row_bits[row_bits_base + row],
                    col_mask,
                )) {
                    any_enemy = true;
                    break;
                }
            }
            if !any_enemy {
                return;
            }
        }
        let r_u64 = u64::from(r_u32);
        let r_sq = r_u64 * r_u64;
        let center_raw_x = center.x.to_raw();
        let center_raw_y = center.y.to_raw();

        let mut scan_cell = |cell: usize| {
            if (self.cell_team_mask.get(cell).copied().unwrap_or(0) & enemy_mask) == 0
                || (self.cell_domain_mask.get(cell).copied().unwrap_or(0) & domain_mask) == 0
            {
                return;
            }
            let start = self.cell_offsets.get(cell).copied().unwrap_or(0) as usize;
            let end = self.cell_offsets.get(cell + 1).copied().unwrap_or(0) as usize;
            if let Some(slice) = self.nodes.get(start..end) {
                for node in slice {
                    if node.team == exclude_team
                        || (node_domain_bits(node.domain, node.is_submerged) & domain_mask) == 0
                    {
                        continue;
                    }
                    let dx = center_raw_x.abs_diff(node.pos.x.to_raw());
                    if dx > r_u32 {
                        continue;
                    }
                    let dy = center_raw_y.abs_diff(node.pos.y.to_raw());
                    if dy > r_u32 {
                        continue;
                    }
                    let d_sq = u64::from(dx) * u64::from(dx) + u64::from(dy) * u64::from(dy);
                    if d_sq <= r_sq {
                        visit(node, d_sq);
                    }
                }
            }
        };

        if use_row_bits {
            for row in row_min..=row_max {
                let active = row_bits_and(self.enemy_row_bits[row_bits_base + row], col_mask);
                if !row_bits_any(active) {
                    continue;
                }
                let row_offset = row.saturating_mul(self.cols);
                let mut w0 = active[0];
                while w0 != 0 {
                    let col = w0.trailing_zeros() as usize;
                    w0 &= w0 - 1;
                    scan_cell(row_offset.saturating_add(col));
                }
                let mut w1 = active[1];
                while w1 != 0 {
                    let col = 64 + (w1.trailing_zeros() as usize);
                    w1 &= w1 - 1;
                    scan_cell(row_offset.saturating_add(col));
                }
            }
            return;
        }

        for row in row_min..=row_max {
            let row_offset = row.saturating_mul(self.cols);
            for col in col_min..=col_max {
                scan_cell(row_offset.saturating_add(col));
            }
        }
    }

    /// Visits enemy nodes within `max_radius` in expanding Chebyshev cell rings from `center`,
    /// pruning entire cells and outer rings whenever `visit` tightens the squared-distance bound.
    #[inline]
    pub(crate) fn for_each_enemy_nearest_ring(
        &self,
        center: Vec2Fx,
        max_radius: Fixed,
        exclude_team: TeamId,
        domain_mask: u8,
        visit: impl FnMut(&SpatialNode, u64) -> u64,
    ) {
        self.for_each_enemy_nearest_ring_filtered(
            center,
            max_radius,
            exclude_team,
            domain_mask,
            |_, _| true,
            visit,
        );
    }

    /// Visits enemy nodes within `max_radius` in expanding Chebyshev cell rings from `center`,
    /// pruning cells failing `cell_ok(col, row)` (e.g. fog-hidden `4x4` cells) and outer rings
    /// whenever `visit` tightens the squared-distance bound.
    #[expect(
        clippy::too_many_lines,
        clippy::cast_possible_wrap,
        reason = "expanding Chebyshev ring traversal with exact per-cell lower-bound and fog pruning; cols/rows <= 512"
    )]
    pub(crate) fn for_each_enemy_nearest_ring_filtered(
        &self,
        center: Vec2Fx,
        max_radius: Fixed,
        exclude_team: TeamId,
        domain_mask: u8,
        cell_ok: impl Fn(usize, usize) -> bool,
        mut visit: impl FnMut(&SpatialNode, u64) -> u64,
    ) {
        if max_radius.to_raw() < 0 || self.nodes.is_empty() || domain_mask == 0 {
            return;
        }
        let r_u32 = max_radius.to_raw().unsigned_abs();
        let Some(shift) = self.cell_shift else {
            self.for_each_enemy_in_radius_dsq(
                center,
                max_radius,
                exclude_team,
                domain_mask,
                |node, d_sq| {
                    let _ = visit(node, d_sq);
                },
            );
            return;
        };
        if !self.packed || r_u32 > 3_037_000_499 {
            self.for_each_enemy_in_radius_dsq(
                center,
                max_radius,
                exclude_team,
                domain_mask,
                |node, d_sq| {
                    let _ = visit(node, d_sq);
                },
            );
            return;
        }

        let enemy_mask = enemy_team_mask(exclude_team);
        let (col_min, col_max, row_min, row_max) = self.cell_bounds(center, max_radius);
        let use_row_bits = self.cols <= 128 && exclude_team.0 < 8 && col_min <= col_max;
        let row_bits_base = usize::from(exclude_team.0) * self.rows;
        if use_row_bits {
            let eb = self.enemy_bounds[usize::from(exclude_team.0)];
            if eb.0 == u16::MAX
                || col_max < usize::from(eb.0)
                || col_min > usize::from(eb.1)
                || row_max < usize::from(eb.2)
                || row_min > usize::from(eb.3)
            {
                return;
            }
            let col_mask = row_col_mask(col_min, col_max);
            let r0 = row_min.max(usize::from(eb.2));
            let r1 = row_max.min(usize::from(eb.3));
            let mut any_enemy = false;
            if self.cols <= 64 {
                let m0 = col_mask[0];
                for row in r0..=r1 {
                    if (self.enemy_row_bits[row_bits_base + row][0] & m0) != 0 {
                        any_enemy = true;
                        break;
                    }
                }
            } else {
                for row in r0..=r1 {
                    if row_bits_any(row_bits_and(
                        self.enemy_row_bits[row_bits_base + row],
                        col_mask,
                    )) {
                        any_enemy = true;
                        break;
                    }
                }
            }
            if !any_enemy {
                return;
            }
        }
        let center_col = self.cell_coord(center.x, self.cols);
        let center_row = self.cell_coord(center.y, self.rows);
        let max_ring = center_col
            .abs_diff(col_min)
            .max(center_col.abs_diff(col_max))
            .max(center_row.abs_diff(row_min))
            .max(center_row.abs_diff(row_max));

        let center_raw_x = center.x.to_raw();
        let center_raw_y = center.y.to_raw();
        let center_i64_x = i64::from(center_raw_x);
        let center_i64_y = i64::from(center_raw_y);
        let cell_span_u64 = 1_u64 << shift;
        let cell_width_i64 = cell_span_u64 as i64;
        let center_in_bounds = center_i64_x >= 0
            && center_i64_y >= 0
            && center_i64_x < (self.cols as i64).saturating_mul(cell_width_i64)
            && center_i64_y < (self.rows as i64).saturating_mul(cell_width_i64);

        let r_u64 = u64::from(r_u32);
        let mut best_d_sq_limit = r_u64 * r_u64;

        let mut visit_cell = |col: usize, row: usize, limit: &mut u64| {
            if !cell_ok(col, row) {
                return;
            }
            let cell = row.saturating_mul(self.cols).saturating_add(col);
            if (self.cell_team_mask.get(cell).copied().unwrap_or(0) & enemy_mask) == 0
                || (self.cell_domain_mask.get(cell).copied().unwrap_or(0) & domain_mask) == 0
            {
                return;
            }
            let col_lo = (col as i64).saturating_mul(cell_width_i64);
            let col_hi = ((col + 1) as i64).saturating_mul(cell_width_i64);
            let min_dist_x = if col > 0 && center_i64_x < col_lo {
                (col_lo - center_i64_x).unsigned_abs()
            } else if col + 1 < self.cols && center_i64_x >= col_hi {
                (center_i64_x - col_hi).unsigned_abs()
            } else {
                0
            };
            let row_lo = (row as i64).saturating_mul(cell_width_i64);
            let row_hi = ((row + 1) as i64).saturating_mul(cell_width_i64);
            let min_dist_y = if row > 0 && center_i64_y < row_lo {
                (row_lo - center_i64_y).unsigned_abs()
            } else if row + 1 < self.rows && center_i64_y >= row_hi {
                (center_i64_y - row_hi).unsigned_abs()
            } else {
                0
            };
            if min_dist_x
                .saturating_mul(min_dist_x)
                .saturating_add(min_dist_y.saturating_mul(min_dist_y))
                > *limit
            {
                return;
            }

            let start = self.cell_offsets.get(cell).copied().unwrap_or(0) as usize;
            let end = self.cell_offsets.get(cell + 1).copied().unwrap_or(0) as usize;
            if let Some(slice) = self.nodes.get(start..end) {
                for node in slice {
                    if node.team == exclude_team
                        || (node_domain_bits(node.domain, node.is_submerged) & domain_mask) == 0
                    {
                        continue;
                    }
                    let dx = center_raw_x.abs_diff(node.pos.x.to_raw());
                    if dx > r_u32 {
                        continue;
                    }
                    let dy = center_raw_y.abs_diff(node.pos.y.to_raw());
                    if dy > r_u32 {
                        continue;
                    }
                    let d_sq = u64::from(dx) * u64::from(dx) + u64::from(dy) * u64::from(dy);
                    if d_sq <= *limit {
                        let next_limit = visit(node, d_sq);
                        if next_limit < *limit {
                            *limit = next_limit;
                        }
                    }
                }
            }
        };

        for ring in 0..=max_ring {
            if center_in_bounds && ring >= 2 {
                let min_ring_d = ((ring - 1) as u64).saturating_mul(cell_span_u64);
                if min_ring_d.saturating_mul(min_ring_d) > best_d_sq_limit {
                    break;
                }
            }

            if ring == 0 {
                if center_row >= row_min
                    && center_row <= row_max
                    && center_col >= col_min
                    && center_col <= col_max
                {
                    visit_cell(center_col, center_row, &mut best_d_sq_limit);
                }
                continue;
            }

            let c_lo = center_col.saturating_sub(ring).max(col_min);
            let c_hi = center_col.saturating_add(ring).min(col_max);
            let seg_mask = if use_row_bits && c_lo <= c_hi {
                row_col_mask(c_lo, c_hi)
            } else {
                [0; 2]
            };

            if let Some(top_row) = center_row.checked_sub(ring)
                && top_row >= row_min
                && top_row <= row_max
            {
                if use_row_bits {
                    let active =
                        row_bits_and(self.enemy_row_bits[row_bits_base + top_row], seg_mask);
                    let mut w0 = active[0];
                    while w0 != 0 {
                        let col = w0.trailing_zeros() as usize;
                        w0 &= w0 - 1;
                        visit_cell(col, top_row, &mut best_d_sq_limit);
                    }
                    let mut w1 = active[1];
                    while w1 != 0 {
                        let col = 64 + (w1.trailing_zeros() as usize);
                        w1 &= w1 - 1;
                        visit_cell(col, top_row, &mut best_d_sq_limit);
                    }
                } else {
                    for col in c_lo..=c_hi {
                        visit_cell(col, top_row, &mut best_d_sq_limit);
                    }
                }
            }
            let bot_row = center_row.saturating_add(ring);
            if bot_row >= row_min && bot_row <= row_max {
                if use_row_bits {
                    let active =
                        row_bits_and(self.enemy_row_bits[row_bits_base + bot_row], seg_mask);
                    let mut w0 = active[0];
                    while w0 != 0 {
                        let col = w0.trailing_zeros() as usize;
                        w0 &= w0 - 1;
                        visit_cell(col, bot_row, &mut best_d_sq_limit);
                    }
                    let mut w1 = active[1];
                    while w1 != 0 {
                        let col = 64 + (w1.trailing_zeros() as usize);
                        w1 &= w1 - 1;
                        visit_cell(col, bot_row, &mut best_d_sq_limit);
                    }
                } else {
                    for col in c_lo..=c_hi {
                        visit_cell(col, bot_row, &mut best_d_sq_limit);
                    }
                }
            }

            let r_lo = center_row.saturating_sub(ring - 1).max(row_min);
            let r_hi = center_row.saturating_add(ring - 1).min(row_max);
            if r_lo <= r_hi {
                if let Some(left_col) = center_col.checked_sub(ring)
                    && left_col >= col_min
                    && left_col <= col_max
                {
                    let left_mask = if use_row_bits {
                        row_col_mask(left_col, left_col)
                    } else {
                        [0; 2]
                    };
                    for row in r_lo..=r_hi {
                        if !use_row_bits
                            || row_bits_any(row_bits_and(
                                self.enemy_row_bits[row_bits_base + row],
                                left_mask,
                            ))
                        {
                            visit_cell(left_col, row, &mut best_d_sq_limit);
                        }
                    }
                }
                let right_col = center_col.saturating_add(ring);
                if right_col >= col_min && right_col <= col_max {
                    let right_mask = if use_row_bits {
                        row_col_mask(right_col, right_col)
                    } else {
                        [0; 2]
                    };
                    for row in r_lo..=r_hi {
                        if !use_row_bits
                            || row_bits_any(row_bits_and(
                                self.enemy_row_bits[row_bits_base + row],
                                right_mask,
                            ))
                        {
                            visit_cell(right_col, row, &mut best_d_sq_limit);
                        }
                    }
                }
            }
        }
    }

    /// Collects handles of units within `radius` of `center`, sorted deterministically by `UnitId`.
    pub fn query_radius_sorted(&self, center: Vec2Fx, radius: Fixed, out: &mut Vec<UnitId>) {
        out.clear();
        self.for_each_in_radius(center, radius, |node| {
            out.push(node.unit_id);
        });
        out.sort();
    }

    /// Returns the number of indexed units.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    fn cell_coord(&self, value: Fixed, max_bound: usize) -> usize {
        if let Some(shift) = self.cell_shift {
            let raw = value.to_raw();
            if raw <= 0 {
                return 0;
            }
            #[expect(clippy::cast_sign_loss, reason = "raw > 0 is explicitly checked")]
            let u = ((raw as u32) >> shift) as usize;
            return u.min(max_bound.saturating_sub(1));
        }
        let raw_idx = value.saturating_div(self.cell_size).to_int_floor();
        if raw_idx <= 0 {
            0
        } else {
            #[expect(clippy::cast_sign_loss, reason = "raw_idx > 0 is explicitly checked")]
            let u = raw_idx as usize;
            u.min(max_bound.saturating_sub(1))
        }
    }

    #[inline]
    pub(crate) fn cell_index_for(&self, pos: Vec2Fx) -> usize {
        let cx = self.cell_coord(pos.x, self.cols);
        let cy = self.cell_coord(pos.y, self.rows);
        cy.saturating_mul(self.cols).saturating_add(cx)
    }

    #[inline]
    fn cell_bounds(&self, center: Vec2Fx, radius: Fixed) -> (usize, usize, usize, usize) {
        let col_min = self.cell_coord(center.x.saturating_sub(radius), self.cols);
        let col_max = self.cell_coord(center.x.saturating_add(radius), self.cols);
        let row_min = self.cell_coord(center.y.saturating_sub(radius), self.rows);
        let row_max = self.cell_coord(center.y.saturating_add(radius), self.rows);
        (col_min, col_max, row_min, row_max)
    }

    #[inline]
    fn sep_cell_coord(&self, value: Fixed, max_bound: usize) -> usize {
        if let Some(shift) = self.sep_shift {
            let raw = value.to_raw();
            if raw <= 0 {
                return 0;
            }
            #[expect(clippy::cast_sign_loss, reason = "raw > 0 is explicitly checked")]
            let u = ((raw as u32) >> shift) as usize;
            return u.min(max_bound.saturating_sub(1));
        }
        self.cell_coord(value, max_bound)
    }

    /// Pre-intersects `exclude_team`'s 32x32 enemy cell bitmask with `vis_4x4_mask` on `128x128`
    /// maps so per-unit aggro and primary-target scans reject empty/fogged ranges in O(1).
    pub(crate) fn build_visible_enemy_mask(
        &self,
        exclude_team: TeamId,
        vis_4x4_mask: &[u64; 16],
    ) -> Option<VisibleEnemyMask> {
        if !self.packed || self.cols != 32 || self.rows != 32 || exclude_team.0 >= 8 {
            return None;
        }
        let row_bits_base = usize::from(exclude_team.0) * 32;
        let mut out = VisibleEnemyMask {
            row_bits: [0; 32],
            col_min: 32,
            col_max: 0,
            row_min: 32,
            row_max: 0,
            any: false,
        };
        for row in 0..32_usize {
            let word = vis_4x4_mask[row >> 1];
            #[expect(
                clippy::cast_possible_truncation,
                reason = "32-bit half-word extracted from 64-bit visibility mask"
            )]
            let vis_row = (word >> ((row & 1) * 32)) as u32;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "cols == 32 fits in low 32 bits"
            )]
            let enemy_row = self.enemy_row_bits[row_bits_base + row][0] as u32;
            let both = enemy_row & vis_row;
            out.row_bits[row] = both;
            if both != 0 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "row and col indices are < 32"
                )]
                let r_u8 = row as u8;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "bit indices in u32 are < 32"
                )]
                let cmin = both.trailing_zeros() as u8;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "bit indices in u32 are < 32"
                )]
                let cmax = both.ilog2() as u8;
                if !out.any {
                    out.row_min = r_u8;
                    out.any = true;
                }
                out.row_max = r_u8;
                if cmin < out.col_min {
                    out.col_min = cmin;
                }
                if cmax > out.col_max {
                    out.col_max = cmax;
                }
            }
        }
        Some(out)
    }

    /// Nearest-ring enemy scan accelerated by a pre-intersected [`VisibleEnemyMask`] when available.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "hot visibility-pruned nearest-ring enemy scan takes mask and fallback parameters directly"
    )]
    pub(crate) fn for_each_enemy_nearest_ring_vis(
        &self,
        center: Vec2Fx,
        max_radius: Fixed,
        exclude_team: TeamId,
        domain_mask: u8,
        vis_enemy: Option<&VisibleEnemyMask>,
        vis_4x4_mask: Option<&[u64; 16]>,
        visit: impl FnMut(&SpatialNode, u64) -> u64,
    ) {
        if let Some(vm) = vis_enemy {
            if !vm.any || max_radius.to_raw() < 0 || self.nodes.is_empty() || domain_mask == 0 {
                return;
            }
            let (col_min, col_max, row_min, row_max) = self.cell_bounds(center, max_radius);
            if col_max < usize::from(vm.col_min)
                || col_min > usize::from(vm.col_max)
                || row_max < usize::from(vm.row_min)
                || row_min > usize::from(vm.row_max)
            {
                return;
            }
            let col_mask_u32 = ((!0_u32) << col_min) & ((!0_u32) >> (31 - col_max));
            let r0 = row_min.max(usize::from(vm.row_min));
            let r1 = row_max.min(usize::from(vm.row_max));
            let mut any = false;
            for &row_bits in &vm.row_bits[r0..=r1] {
                if (row_bits & col_mask_u32) != 0 {
                    any = true;
                    break;
                }
            }
            if !any {
                return;
            }
            self.for_each_enemy_nearest_ring_filtered(
                center,
                max_radius,
                exclude_team,
                domain_mask,
                |col, row| (vm.row_bits[row] & (1_u32 << col)) != 0,
                visit,
            );
            return;
        }
        self.for_each_enemy_nearest_ring_filtered(
            center,
            max_radius,
            exclude_team,
            domain_mask,
            |col, row| {
                let Some(mask) = vis_4x4_mask else {
                    return true;
                };
                let idx = (row << 5) | col;
                (mask[idx >> 6] & (1_u64 << (idx & 63))) != 0
            },
            visit,
        );
    }

    #[inline]
    pub(crate) fn sep_row_of_cell(&self, sep_cell: usize) -> usize {
        if self.sep_cols == 128 {
            sep_cell >> 7
        } else {
            sep_cell / self.sep_cols.max(1)
        }
    }

    #[inline]
    pub(crate) fn sep_cell_and_row_for(&self, pos: Vec2Fx) -> (usize, usize) {
        let cx = self.sep_cell_coord(pos.x, self.sep_cols);
        let cy = self.sep_cell_coord(pos.y, self.sep_rows);
        (cy.saturating_mul(self.sep_cols).saturating_add(cx), cy)
    }

    #[inline]
    fn sep_cell_bounds(&self, center: Vec2Fx, radius: Fixed) -> (usize, usize, usize, usize) {
        let col_min = self.sep_cell_coord(center.x.saturating_sub(radius), self.sep_cols);
        let col_max = self.sep_cell_coord(center.x.saturating_add(radius), self.sep_cols);
        let row_min = self.sep_cell_coord(center.y.saturating_sub(radius), self.sep_rows);
        let row_max = self.sep_cell_coord(center.y.saturating_add(radius), self.sep_rows);
        (col_min, col_max, row_min, row_max)
    }
}

#[cfg(test)]
mod tests {
    use rw_types::{Fixed, MoveDomain, TeamId, UnitId, Vec2Fx};

    use super::*;

    #[test]
    fn exact_covering_columns_enable_row_bits_on_256_and_350_maps() {
        let g256 = SpatialGrid::new(
            Fixed::from_int(256),
            Fixed::from_int(256),
            Fixed::from_int(4),
        );
        assert_eq!(g256.cols, 64, "P2CM-024: 256/4 must be exactly 64 cols");
        assert_eq!(g256.rows, 64);

        let g350 = SpatialGrid::new(
            Fixed::from_int(350),
            Fixed::from_int(350),
            Fixed::from_int(4),
        );
        assert_eq!(g350.cols, 88, "P2CM-024: ceil(350/4) must be 88 <= 128");
        assert!(g350.cols <= 128);

        let g600 = SpatialGrid::new(
            Fixed::from_int(600),
            Fixed::from_int(600),
            Fixed::from_int(4),
        );
        assert_eq!(
            g600.cols, 150,
            "maps > 512 tiles fall back safely without row bits"
        );
    }

    #[test]
    fn row_bits_col_mask_handles_low_high_and_cross_word_ranges() {
        assert_eq!(row_col_mask(0, 0), [1, 0]);
        assert_eq!(row_col_mask(0, 63), [u64::MAX, 0]);
        assert_eq!(row_col_mask(64, 127), [0, u64::MAX]);
        assert_eq!(row_col_mask(62, 65), [0b11 << 62, 0b11]);
    }

    #[test]
    fn non_pow2_and_high_team_and_u128_radius_queries_match() {
        let mut grid =
            SpatialGrid::new(Fixed::from_int(60), Fixed::from_int(60), Fixed::from_int(3));
        assert!(grid.cell_shift.is_none());
        let u0 = UnitId::new(1, 0);
        let u1 = UnitId::new(2, 0);
        let u2 = UnitId::new(3, 0);
        grid.insert(
            u0,
            0,
            TeamId(0),
            MoveDomain::Land,
            Vec2Fx::from_ints(10, 10),
            Fixed::HALF,
            false,
            false,
            false,
        );
        grid.insert(
            u1,
            1,
            TeamId(9),
            MoveDomain::Air,
            Vec2Fx::from_ints(14, 10),
            Fixed::HALF,
            false,
            false,
            false,
        );
        grid.insert(
            u2,
            2,
            TeamId(63),
            MoveDomain::Naval,
            Vec2Fx::from_ints(12, 12),
            Fixed::HALF,
            false,
            true,
            false,
        );

        let mut seen_ring = Vec::new();
        grid.for_each_enemy_nearest_ring(
            Vec2Fx::from_ints(10, 10),
            Fixed::from_int(10),
            TeamId(0),
            u8::MAX,
            |node, d_sq| {
                seen_ring.push(node.unit_id);
                d_sq
            },
        );
        assert!(seen_ring.contains(&u1) && seen_ring.contains(&u2));
        assert!(!seen_ring.contains(&u0));

        // P2CM-032: Extreme `Fixed::MAX` radius exercises the u128 overflow-safe fallback.
        let mut all = Vec::new();
        grid.query_radius_sorted(Vec2Fx::from_ints(10, 10), Fixed::MAX, &mut all);
        assert_eq!(all, vec![u0, u1, u2]);
    }

    #[test]
    fn insert_after_packed_rebuild_preserves_existing_nodes() {
        let mut world =
            crate::world::SimWorld::new(rw_types::MatchConfig::default_skirmish(1, "spatial_test"))
                .unwrap_or_else(|e| panic!("init world: {e}"));
        let gunship = world
            .spawn_unit(
                TeamId(0),
                crate::specs::unit_ids::GUNSHIP,
                Vec2Fx::from_ints(10, 10),
            )
            .unwrap_or_else(|| panic!("spawn gunship"));
        let mut grid =
            SpatialGrid::new(Fixed::from_int(64), Fixed::from_int(64), Fixed::from_int(4));
        grid.rebuild_from_units_classified(world.units().dense_slice(), false, |u| {
            (u.move_domain, u.is_submerged)
        });
        assert!(
            grid.has_air_table(),
            "P2CM-050: combat rebuild must keep air table"
        );
        assert!(!grid.has_sep_tables);

        // Insert a second node after packed rebuild (`P2CM-049`): both nodes must remain queryable.
        let extra = UnitId::new(999, 0);
        grid.insert(
            extra,
            1,
            TeamId(1),
            MoveDomain::Land,
            Vec2Fx::from_ints(11, 10),
            Fixed::HALF,
            false,
            false,
            false,
        );
        let mut found = Vec::new();
        grid.query_radius_sorted(Vec2Fx::from_ints(10, 10), Fixed::from_int(4), &mut found);
        assert!(found.contains(&gunship) && found.contains(&extra));
    }

    #[test]
    fn p4cm002_and_perf1_unclamped_slack_and_128x128_1x1_cells_preserve_exact_contacts() {
        let mut world = crate::world::SimWorld::new(rw_types::MatchConfig::default_skirmish(
            4002,
            "p4cm002_spatial",
        ))
        .unwrap_or_else(|e| panic!("init world: {e}"));
        let a = world
            .spawn_unit(
                TeamId(0),
                crate::specs::unit_ids::TANK,
                Vec2Fx::from_ints(20, 20),
            )
            .unwrap_or_else(|| panic!("spawn a"));
        let b = world
            .spawn_unit(
                TeamId(0),
                crate::specs::unit_ids::TANK,
                Vec2Fx::new(Fixed::from_ratio(45, 2), Fixed::from_int(20)), // 2.5 tiles East of a
            )
            .unwrap_or_else(|| panic!("spawn b"));
        let a_idx = world.units().dense_index_of(a).unwrap_or(0);
        let b_idx = world.units().dense_index_of(b).unwrap_or(0);
        let r_a = world.unit(a).unwrap().radius;
        let r_b = world.unit(b).unwrap().radius;
        let b_seq = world.unit(b).unwrap().creation_seq;

        // PERF-1: 128x128 map uses 1x1-tile separation cells (`sep_shift == Some(16)`).
        let mut grid = SpatialGrid::new(
            Fixed::from_int(128),
            Fixed::from_int(128),
            Fixed::from_int(4),
        );
        assert_eq!(grid.sep_cols, 128);
        assert_eq!(grid.sep_rows, 128);
        assert_eq!(grid.sep_shift, Some(16));

        grid.rebuild_from_units_classified(world.units().dense_slice(), true, |u| {
            (u.move_domain, u.is_submerged)
        });

        // Record pending L1 displacement > 1.3 tiles (2.0 tiles) on `a`'s cell (`P4CM-002`).
        let slack_2_tiles = Fixed::TWO.to_raw().unsigned_abs();
        let (a_cell, a_row) = grid.sep_cell_and_row_for(Vec2Fx::from_ints(20, 20));
        grid.record_cell_pending_slack_idx(a_cell, a_row, slack_2_tiles);

        let query = r_b + r_a + Fixed::TWO;
        let mut visited = Vec::new();
        grid.for_each_surface_sep_until(
            Vec2Fx::new(Fixed::from_ratio(45, 2), Fixed::from_int(20)),
            r_b,
            query,
            0,
            Fixed::TWO,
            u32::try_from(b_idx).unwrap_or(0),
            false,
            b_seq,
            false,
            |node, _| {
                visited.push(node.dense_idx());
                true
            },
        );
        assert!(
            visited.contains(&u32::try_from(a_idx).unwrap_or(u32::MAX)),
            "P4CM-002: unclamped 2.0-tile pending slack must visit `a` at 2.5 tiles (r_a+r_b+2.0 > 2.5)"
        );

        // Saturated sentinel must also behave as unbounded up to `query`.
        grid.record_cell_pending_slack_idx(a_cell, a_row, u32::MAX);
        assert_eq!(
            grid.sep_cells[a_cell].max_pending_q7(),
            SEP_CELL_PENDING_SAT
        );
        visited.clear();
        grid.for_each_surface_sep_until(
            Vec2Fx::new(Fixed::from_ratio(45, 2), Fixed::from_int(20)),
            r_b,
            Fixed::from_int(4),
            0,
            Fixed::from_int(4),
            u32::try_from(b_idx).unwrap_or(0),
            false,
            b_seq,
            false,
            |node, _| {
                visited.push(node.dense_idx());
                true
            },
        );
        assert!(
            visited.contains(&u32::try_from(a_idx).unwrap_or(u32::MAX)),
            "P4CM-002: u16::MAX sentinel must stay unbounded up to query radius"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end parity test covers surface sep, air sep, and visible-enemy masks"
    )]
    fn compact_live_eff_surface_and_air_sep_and_vis_enemy_mask_parity() {
        assert_eq!(core::mem::size_of::<SepSurfaceNode>(), 16);
        assert_eq!(core::mem::size_of::<SepCellMeta>(), 8);
        assert_eq!(core::mem::size_of::<AirCellMeta>(), 8);
        assert_eq!(core::mem::size_of::<AirSepNode>(), 32);
        assert_eq!(core::mem::size_of::<SepRowBands>(), 64);

        let reg = std::sync::Arc::new(crate::default_cyberpunk_registry());
        let map = crate::MapData::flat_industrial(128, 128);
        let cfg = rw_types::MatchConfig::default_skirmish(99, "compact_sep_parity");
        let mut world = crate::SimWorld::with_world(map, reg, 99, 2, cfg);
        let a = world
            .spawn_unit(TeamId(0), crate::unit_ids::TANK, Vec2Fx::from_ints(20, 20))
            .unwrap_or_else(|| UnitId::new(0, 0));
        let b = world
            .spawn_unit(TeamId(1), crate::unit_ids::TANK, Vec2Fx::from_ints(22, 20))
            .unwrap_or_else(|| UnitId::new(0, 0));
        let g0 = world
            .spawn_unit(
                TeamId(0),
                crate::unit_ids::GUNSHIP,
                Vec2Fx::from_ints(40, 40),
            )
            .unwrap_or_else(|| UnitId::new(0, 0));
        let g1 = world
            .spawn_unit(
                TeamId(1),
                crate::unit_ids::GUNSHIP,
                Vec2Fx::from_ints(41, 40),
            )
            .unwrap_or_else(|| UnitId::new(0, 0));

        let mut grid = SpatialGrid::new(
            Fixed::from_int(128),
            Fixed::from_int(128),
            Fixed::from_int(4),
        );
        grid.rebuild_from_units_classified(world.units().dense_slice(), true, |u| {
            (u.move_domain, u.is_submerged)
        });

        let a_idx = world
            .units()
            .dense_slice()
            .iter()
            .position(|u| u.id == a)
            .unwrap_or(0);
        let b_idx = world
            .units()
            .dense_slice()
            .iter()
            .position(|u| u.id == b)
            .unwrap_or(0);
        let g0_idx = world
            .units()
            .dense_slice()
            .iter()
            .position(|u| u.id == g0)
            .unwrap_or(0);
        let g1_idx = world
            .units()
            .dense_slice()
            .iter()
            .position(|u| u.id == g1)
            .unwrap_or(0);

        // Move `a`'s live effective position +1.5 tiles right so it overlaps `b` (at x=22).
        let a_eff = Vec2Fx::new(Fixed::from_ratio(43, 2), Fixed::from_int(20));
        let (a_cell, a_row) = grid.sep_cell_and_row_for(Vec2Fx::from_ints(20, 20));
        let a_slot = grid.sep_slot_for_dense(a_idx);
        grid.update_sep_eff_pos_slot(a_slot, a_eff);
        grid.record_cell_pending_slack_idx(
            a_cell,
            a_row,
            Fixed::from_ratio(3, 2).to_raw().unsigned_abs(),
        );

        let r = world.units().dense_slice()[b_idx].radius;
        let mut hits = Vec::new();
        grid.for_each_surface_sep_exact_until(
            Vec2Fx::from_ints(22, 20),
            r,
            r + r + Fixed::TWO,
            Fixed::from_ratio(3, 2),
            u32::try_from(b_idx).unwrap_or(0),
            false,
            0,
            false,
            |node, d_sq| {
                assert!(d_sq.is_some());
                hits.push(node.dense_idx());
                true
            },
        );
        assert_eq!(hits, vec![u32::try_from(a_idx).unwrap_or(u32::MAX)]);

        // Move `g0`'s live effective position +0.6 tiles right so it overlaps `g1` (at x=41).
        let g0_eff = Vec2Fx::new(Fixed::from_ratio(203, 5), Fixed::from_int(40));
        let g0_slot = grid.air_slot_for_dense(g0_idx);
        grid.update_air_eff_pos_slot(g0_slot, g0_eff);
        let gr = world.units().dense_slice()[g1_idx].radius;
        let mut air_hits = Vec::new();
        grid.for_each_air_sep_exact_until(
            Vec2Fx::from_ints(41, 40),
            gr,
            gr + gr + Fixed::ONE,
            u32::try_from(g1_idx).unwrap_or(0),
            0,
            false,
            |didx, d_sq, _| {
                assert!(d_sq.is_some());
                air_hits.push(didx);
                true
            },
        );
        assert_eq!(air_hits, vec![u32::try_from(g0_idx).unwrap_or(u32::MAX)]);

        // Verify `VisibleEnemyMask` matches unfiltered mask when cell `(5, 5)` (tiles 20..24) is visible.
        let mut vis_4x4 = [0_u64; 16];
        let cell_idx = (5_usize << 5) | 5_usize;
        vis_4x4[cell_idx >> 6] |= 1_u64 << (cell_idx & 63);
        let vm = grid.build_visible_enemy_mask(TeamId(0), &vis_4x4);
        assert!(vm.is_some_and(|m| m.any));
        let mut vis_found = Vec::new();
        grid.for_each_enemy_nearest_ring_vis(
            Vec2Fx::from_ints(20, 20),
            Fixed::from_int(5),
            TeamId(0),
            u8::MAX,
            vm.as_ref(),
            Some(&vis_4x4),
            |node, d_sq| {
                vis_found.push(node.unit_id);
                d_sq
            },
        );
        assert_eq!(vis_found, vec![b]);
    }
}
