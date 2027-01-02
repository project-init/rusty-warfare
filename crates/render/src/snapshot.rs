//! Decoupled render snapshot contract and `60 Hz` → `144 Hz+` smooth visual interpolation.
//!
//! The simulation (`rw-sim`) emits lightweight [`RenderSnapshot`] values on discrete `60 Hz`
//! ticks. The desktop client interpolates consecutive snapshots via [`interpolate_snapshots`]
//! at display refresh rates (`144 Hz+`) and submits the resulting snapshot to the renderer.

use std::collections::{HashMap, HashSet};
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

use rw_types::{
    BiomeKind, CYBERPUNK_HUD, ChassisSilhouette, MoveDomain, ProjectileId, ProjectileKind, Rgba8,
    StrategicIcon, TeamId, TerrainKind, Tick, TrailStyle, UnitId, UnitTypeId, WeaponVisualStyle,
};
use serde::{Deserialize, Serialize};

/// Default `HiDPI` display scale factor (`1.0`).
const fn default_dpi_scale() -> f32 {
    1.0
}

/// Default `true` helper for backward-compatible serde overlay toggles.
const fn default_true() -> bool {
    true
}

/// Sanitizes an arbitrary `HiDPI` scale factor into a safe positive finite multiplier `[0.5, 6.0]`
/// (covering up to `300%` OS `HiDPI` × `1.5x`–`2.0x` UI scale without clipping mouse-to-world picking).
#[must_use]
pub fn sanitize_dpi_scale(dpi_scale: f32) -> f32 {
    if dpi_scale.is_finite() && dpi_scale > 0.0 {
        dpi_scale.clamp(0.5, 6.0)
    } else {
        1.0
    }
}

/// Default camera zoom threshold (pixels per world unit) where units transition
/// between detailed silhouettes and crisp strategic-zoom tactical icons.
pub const DEFAULT_STRATEGIC_ZOOM_THRESHOLD: f32 = 8.0;

/// Procedural cyberpunk unit chassis silhouette rendered by the instanced hull pass.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[repr(u8)]
pub enum ChassisShape {
    /// Medium tracked main battle tank.
    #[default]
    Tank = 0,
    /// Heavy dual-track siege armor chassis.
    HeavyTank = 1,
    /// Multi-legged cyberpunk arachnid walker mech.
    Spider = 2,
    /// Long-range mobile siege artillery platform.
    Artillery = 3,
    /// Engineer / nano-constructor chassis.
    Builder = 4,
    /// Armored skirted amphibious hovercraft.
    Hovercraft = 5,
    /// Angular stealth naval surface warship.
    NavalShip = 6,
    /// Sleek deep-diving submarine hull.
    Submarine = 7,
    /// Swept-wing high-speed interceptor fighter.
    Fighter = 8,
    /// Twin-rotor VTOL assault gunship.
    Gunship = 9,
    /// Heavy delta-wing strategic bomber.
    Bomber = 10,
    /// Armored dropship / air transport hull.
    Transport = 11,
    /// Industrial unit fabrication plant.
    Factory = 12,
    /// Resource extraction rig mounted on glowing nodes.
    Extractor = 13,
    /// Fortified hexagonal defensive turret bastion.
    Turret = 14,
    /// Hardened strategic nuclear / anti-nuke missile silo.
    NukeSilo = 15,
    /// Colossal multi-turret experimental super-unit.
    Experimental = 16,
}

impl ChassisShape {
    /// Returns the numeric shader index (`0..=16`) as a `u8` for lossless float conversion.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Converts a numeric shader index back to a [`ChassisShape`].
    #[must_use]
    pub const fn from_u32(value: u32) -> Self {
        match value {
            1 => Self::HeavyTank,
            2 => Self::Spider,
            3 => Self::Artillery,
            4 => Self::Builder,
            5 => Self::Hovercraft,
            6 => Self::NavalShip,
            7 => Self::Submarine,
            8 => Self::Fighter,
            9 => Self::Gunship,
            10 => Self::Bomber,
            11 => Self::Transport,
            12 => Self::Factory,
            13 => Self::Extractor,
            14 => Self::Turret,
            15 => Self::NukeSilo,
            16 => Self::Experimental,
            _ => Self::Tank,
        }
    }
}

impl From<ChassisSilhouette> for ChassisShape {
    fn from(silhouette: ChassisSilhouette) -> Self {
        match silhouette {
            ChassisSilhouette::TrackedHull => Self::Tank,
            ChassisSilhouette::HeavyTrackedHull => Self::HeavyTank,
            ChassisSilhouette::WheeledChassis => Self::Artillery,
            ChassisSilhouette::HoverSkirt => Self::Hovercraft,
            ChassisSilhouette::WalkerMech => Self::Spider,
            ChassisSilhouette::GunshipRotor => Self::Gunship,
            ChassisSilhouette::StealthJet => Self::Fighter,
            ChassisSilhouette::NavalDestroyer => Self::NavalShip,
            ChassisSilhouette::Submersible => Self::Submarine,
            ChassisSilhouette::HexBastion => Self::Turret,
            ChassisSilhouette::SpireTower => Self::Factory,
            ChassisSilhouette::OrbitalSilo => Self::NukeSilo,
            ChassisSilhouette::ExperimentalTitan => Self::Experimental,
        }
    }
}

/// Visual quality preset supporting "okay-machine" integrated GPUs.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum RenderQuality {
    /// Full cyberpunk neon glow, dense trails, and full atmospheric effects.
    #[default]
    High,
    /// Reduced bloom intensity and capped particle/trail budget for lower-end GPUs.
    LowFx,
}

/// 2D tactical RTS camera supporting smooth continuous zoom from close-up to strategic view.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Camera2D {
    /// World-space coordinates centered in the viewport.
    pub center: [f32; 2],
    /// Zoom scale in screen pixels per world unit (higher = closer, lower = strategic zoom).
    pub zoom: f32,
    /// Zoom midpoint (pixels/world-unit) where strategic tactical icons cross-fade in.
    pub strategic_zoom_threshold: f32,
}

impl Default for Camera2D {
    fn default() -> Self {
        Self {
            center: [32.0, 32.0],
            zoom: 24.0,
            strategic_zoom_threshold: DEFAULT_STRATEGIC_ZOOM_THRESHOLD,
        }
    }
}

impl Camera2D {
    /// Constructs a new camera centered at `center` with `zoom` pixels per world unit.
    #[must_use]
    pub const fn new(center: [f32; 2], zoom: f32) -> Self {
        Self {
            center,
            zoom,
            strategic_zoom_threshold: DEFAULT_STRATEGIC_ZOOM_THRESHOLD,
        }
    }

    /// Returns a clamped positive finite zoom value.
    #[must_use]
    pub fn safe_zoom(&self) -> f32 {
        if self.zoom.is_finite() {
            self.zoom.max(0.25)
        } else if !self.zoom.is_nan() && self.zoom.is_sign_positive() {
            1_024.0
        } else {
            0.25
        }
    }

    /// Returns the smooth strategic-zoom cross-fade factor in `[0.0, 1.0]`.
    ///
    /// - `0.0` = full close-up detailed unit silhouettes and turrets
    /// - `1.0` = full zoomed-out glowing neon strategic tactical icons
    #[must_use]
    pub fn strategic_blend(&self) -> f32 {
        let thresh = self.strategic_zoom_threshold.max(1.0);
        let low = thresh * 0.65;
        let high = thresh * 1.35;
        let z = self.safe_zoom();
        if z <= low {
            1.0
        } else if z >= high {
            0.0
        } else {
            let t = (high - z) / (high - low);
            t * t * (3.0 - 2.0 * t)
        }
    }

    /// Projects a world coordinate into logical screen point coordinates (`(0, 0)` top-left).
    #[must_use]
    pub fn world_to_screen(&self, world: [f32; 2], viewport: [f32; 2]) -> [f32; 2] {
        let zoom = self.safe_zoom();
        [
            (world[0] - self.center[0]) * zoom + viewport[0] * 0.5,
            (world[1] - self.center[1]) * zoom + viewport[1] * 0.5,
        ]
    }

    /// Unprojects a logical screen point coordinate (`(0, 0)` top-left) into world coordinates.
    #[must_use]
    pub fn screen_to_world(&self, screen: [f32; 2], viewport: [f32; 2]) -> [f32; 2] {
        let zoom = self.safe_zoom();
        [
            (screen[0] - viewport[0] * 0.5) / zoom + self.center[0],
            (screen[1] - viewport[1] * 0.5) / zoom + self.center[1],
        ]
    }

    /// Projects a world coordinate into physical framebuffer pixel coordinates for a given
    /// `physical_viewport` and `HiDPI` `dpi_scale` (`pixels_per_point`).
    #[must_use]
    pub fn world_to_physical_screen(
        &self,
        world: [f32; 2],
        physical_viewport: [f32; 2],
        dpi_scale: f32,
    ) -> [f32; 2] {
        let scale = sanitize_dpi_scale(dpi_scale);
        let phys_zoom = self.safe_zoom() * scale;
        [
            (world[0] - self.center[0]) * phys_zoom + physical_viewport[0] * 0.5,
            (world[1] - self.center[1]) * phys_zoom + physical_viewport[1] * 0.5,
        ]
    }

    /// Unprojects a physical framebuffer pixel coordinate into world coordinates for a given
    /// `physical_viewport` and `HiDPI` `dpi_scale` (`pixels_per_point`).
    #[must_use]
    pub fn physical_screen_to_world(
        &self,
        physical_screen: [f32; 2],
        physical_viewport: [f32; 2],
        dpi_scale: f32,
    ) -> [f32; 2] {
        let scale = sanitize_dpi_scale(dpi_scale);
        let phys_zoom = self.safe_zoom() * scale;
        [
            (physical_screen[0] - physical_viewport[0] * 0.5) / phys_zoom + self.center[0],
            (physical_screen[1] - physical_viewport[1] * 0.5) / phys_zoom + self.center[1],
        ]
    }

    /// Returns the visible world-space bounding box `[min_x, min_y, max_x, max_y]`.
    #[must_use]
    pub fn visible_world_bounds(&self, viewport: [f32; 2]) -> [f32; 4] {
        let half_w = viewport[0] * 0.5 / self.safe_zoom();
        let half_h = viewport[1] * 0.5 / self.safe_zoom();
        [
            self.center[0] - half_w,
            self.center[1] - half_h,
            self.center[0] + half_w,
            self.center[1] + half_h,
        ]
    }
}

/// Weapon-specific muzzle flash visual archetype rendered at a firing turret's barrel tip.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[repr(u8)]
pub enum MuzzleFlashStyle {
    /// Bright amber/white multi-layered star + forward cannon blast cone.
    #[default]
    Cannon = 0,
    /// Blazing cyan-white railgun plasma flare + electromagnetic ring.
    Railgun = 1,
    /// Rapid flickering yellow-orange minigun spark burst.
    Minigun = 2,
    /// Large fiery artillery muzzle blast + expanding smoke ring.
    Artillery = 3,
    /// Bright orange-yellow missile launch ignition flare + backblast.
    Missile = 4,
    /// Concentrated neon laser emitter lens flare.
    Laser = 5,
    /// Hot orange flamethrower nozzle pilot ignition flare.
    Flame = 6,
    /// Crackling electric cyan-violet Tesla coil arc crown.
    Tesla = 7,
}

impl MuzzleFlashStyle {
    /// Returns the compact shader code (`0..=7`).
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Independent rotating turret mounted on a [`RenderUnit`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderTurret {
    /// Local unit-space mount offset (rotated by the parent unit's `heading`).
    pub offset: [f32; 2],
    /// World-space turret aim angle in radians.
    pub angle: f32,
    /// Barrel length in world units.
    pub barrel_length: f32,
    /// Individual barrel thickness in world units.
    pub barrel_width: f32,
    /// Number of parallel barrels (`1..=4`).
    pub barrel_count: u8,
    /// Recoil kickback fraction (`0.0..=1.0`).
    pub recoil: f32,
    /// Active muzzle flash intensity (`0.0..=1.0`).
    pub muzzle_flash: f32,
    /// Per-weapon muzzle flash visual archetype.
    pub muzzle_style: MuzzleFlashStyle,
    /// Neon energy rail / muzzle flash tint.
    pub accent_color: Rgba8,
}

impl Default for RenderTurret {
    fn default() -> Self {
        Self {
            offset: [0.0, 0.0],
            angle: 0.0,
            barrel_length: 0.9,
            barrel_width: 0.14,
            barrel_count: 1,
            recoil: 0.0,
            muzzle_flash: 0.0,
            muzzle_style: MuzzleFlashStyle::Cannon,
            accent_color: CYBERPUNK_HUD.accent_cyan,
        }
    }
}

/// Single renderable unit instance within a [`RenderSnapshot`].
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderUnit {
    /// Stable generational simulation handle used for frame-to-frame interpolation.
    pub id: UnitId,
    /// Optional canonical prototype `code_name` slug (e.g. `"core:flame_turret"` or `"tank"`)
    /// used directly to resolve bespoke sprites from [`crate::UnitAtlas`].
    #[serde(default)]
    pub code_name: String,
    /// Owning alliance / team identifier.
    pub team: TeamId,
    /// World-space center position.
    pub pos: [f32; 2],
    /// Visual altitude above ground (`0.0` for ground/naval, positive for hover/air).
    pub altitude: f32,
    /// Hull facing angle in radians.
    pub heading: f32,
    /// Visual collision / footprint radius in world units.
    pub radius: f32,
    /// Tech tier (`1..=4`) displayed on strategic zoom pips.
    pub tier: u8,
    /// Movement domain (land, naval, hover, amphibious, air).
    pub domain: MoveDomain,
    /// Procedural cyberpunk chassis silhouette.
    pub chassis_shape: ChassisShape,
    /// Strategic zoom tactical icon glyph.
    pub strategic_icon: StrategicIcon,
    /// Engine wake / exhaust trail style.
    pub trail_style: TrailStyle,
    /// Dark gunmetal primary armor color.
    pub primary_color: Rgba8,
    /// Secondary armor plate tone.
    pub secondary_color: Rgba8,
    /// Neon team / faction accent trim color.
    pub accent_color: Rgba8,
    /// Normalized remaining HP (`0.0..=1.0`).
    pub hp_frac: f32,
    /// Optional trailing HP fraction (`0.0..=1.0`) for RW-style `showHpChanges` trailing damage bars.
    #[serde(default)]
    pub trailing_hp_frac: Option<f32>,
    /// Normalized remaining shield (`0.0..=1.0`, `0.0` if unshielded).
    pub shield_frac: f32,
    /// Construction progress (`1.0` = completed; `< 1.0` shows build bar & hologram).
    pub build_frac: f32,
    /// Whether the unit is selected by the local player.
    pub selected: bool,
    /// Whether the cursor is hovering this unit.
    pub hovered: bool,
    /// Whether the unit is stealth-cloaked (translucent phase shimmer).
    pub cloaked: bool,
    /// Current translational movement speed in world units/sec (drives wakes & stride).
    pub speed: f32,
    /// Continuous walking gait phase in radians (drives mech & spider leg articulation).
    pub walk_phase_rad: f32,
    /// Marks legged walkers (`Mechs`, `Experimental Spider`, `Modular Spider`).
    pub is_walker: bool,
    /// Current spinning rotor blade angle in radians (helicopters, gunships, dropships).
    pub rotor_angle_rad: f32,
    /// Number of spinning rotor hubs (`0` = none, `1` = single main rotor, `2` = twin VTOL rotors).
    pub rotor_blades: u8,
    /// Whether this submarine/amphibious vessel is currently submerged underwater.
    pub is_submerged: bool,
    /// Whether this unit is deployed into fortified/stabilized mode (e.g. Mobile Turret).
    pub is_deployed: bool,
    /// Whether high-output afterburners are active (e.g. AA Beam Gunship / interceptors).
    pub afterburner_active: bool,
    /// Charge, energy/ammo, or legacy factory production-queue progress fraction (`0.0..=1.0`):
    /// - Extractors & Fabricators: animated energy pulse intensity (no status bar).
    /// - Completed production factories (`ChassisShape::Factory`, `build_frac >= 0.99`,
    ///   non-fabricator): legacy fallback for cyan world-space queue progress bar when
    ///   [`Self::production_progress`] is `0.0`.
    /// - Energy-pool units, Laser Defense capacitors & Nuke / Anti-Nuke silos: renders an amber
    ///   energy/ammo/warhead bar.
    pub special_charge_frac: f32,
    /// Normalized active unit production queue or structure upgrade/revert progress (`0.0..=1.0`).
    ///
    /// When `> 0.0`, renders a crisp cyan world-space progress bar on ANY unit or structure
    /// (factories, `command_center`, mobile/experimental producers such as `carrier`,
    /// `flying_fortress`, `nautilus`, `heavy_missile_ship`, and upgrading/reverting structures)
    /// without colliding with [`Self::special_charge_frac`].
    #[serde(default)]
    pub production_progress: f32,
    /// Explicit water-surface contact flag (also auto-inferred from terrain tiles).
    pub in_water: bool,
    /// Normalized aircraft wing-bank roll in `[-1.0, 1.0]` (positive = banking right).
    pub bank_angle: f32,
    /// Marks static ground structures (factories, extractors, turrets, silos) for foundation pads.
    pub is_structure: bool,
    /// Optional control-group badge digit (`0..=9`) rendered on selected grouped units.
    pub control_group: Option<u8>,
    /// Independent rotating weapon turrets mounted on this hull.
    pub turrets: Vec<RenderTurret>,
    /// Visible modular hardware in physical socket order.
    #[serde(default)]
    pub sockets: Vec<RenderSocket>,
}

/// One visible chassis socket independent of the packed list of firing mounts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderSocket {
    /// Zero-based physical index.
    pub index: u8,
    /// Chassis-local center in tiles.
    pub offset: [f32; 2],
    /// Resting angle relative to hull in radians.
    pub bearing: f32,
    /// Hardware installed or under construction.
    pub kind: rw_types::ModularSlotKind,
    /// Normalized construction fraction.
    pub completion: f32,
    /// Normalized remaining health.
    pub condition: f32,
    /// Active editor selection.
    pub selected: bool,
}

impl Default for RenderUnit {
    fn default() -> Self {
        Self {
            id: UnitId::new(0, 0),
            code_name: String::new(),
            team: TeamId(0),
            pos: [0.0, 0.0],
            altitude: 0.0,
            heading: 0.0,
            radius: 0.8,
            tier: 1,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Tank,
            strategic_icon: StrategicIcon::Tank,
            trail_style: TrailStyle::SlagSpark,
            primary_color: Rgba8::from_rgb(0x1D, 0x24, 0x32),
            secondary_color: Rgba8::from_rgb(0x2F, 0x39, 0x4D),
            accent_color: CYBERPUNK_HUD.team_palette[0],
            hp_frac: 1.0,
            trailing_hp_frac: None,
            shield_frac: 0.0,
            build_frac: 1.0,
            selected: false,
            hovered: false,
            cloaked: false,
            speed: 0.0,
            walk_phase_rad: 0.0,
            is_walker: false,
            rotor_angle_rad: 0.0,
            rotor_blades: 0,
            is_submerged: false,
            is_deployed: false,
            afterburner_active: false,
            special_charge_frac: 0.0,
            production_progress: 0.0,
            in_water: false,
            bank_angle: 0.0,
            is_structure: false,
            control_group: None,
            turrets: Vec::new(),
            sockets: Vec::new(),
        }
    }
}

/// Glowing projectile instance (plasma bolt, homing missile, railgun slug, artillery, torpedo, nuke).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderProjectile {
    /// Generational simulation projectile handle used for interpolation.
    pub id: ProjectileId,
    /// Ballistic, homing, beam, nuke, or anti-nuke class.
    pub kind: ProjectileKind,
    /// Cyberpunk ordnance shader style.
    pub style: WeaponVisualStyle,
    /// Current world-space position.
    pub pos: [f32; 2],
    /// Previous-tick or tail world-space position defining the motion streak.
    pub prev_pos: [f32; 2],
    /// Travel heading angle in radians.
    pub angle: f32,
    /// Projectile visual radius in world units.
    pub radius: f32,
    /// Trail / plume width in world units.
    pub trail_width: f32,
    /// Outer neon bloom color.
    pub neon_glow: Rgba8,
    /// High-luminance inner core color.
    pub core_color: Rgba8,
    /// Elapsed flight time in seconds (drives flicker / smoke animation).
    pub age_secs: f32,
    /// Parabolic arc height above terrain in world units (`> 0.0` casts shadow & elevates shell).
    pub arc_height: f32,
    /// Marks underwater torpedoes to render trailing bubble rings.
    pub is_torpedo: bool,
}

/// Instant or continuous energy beam (railgun streak, laser beam, laser point-defense flash, ion arc).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderBeam {
    /// World-space emitter origin.
    pub start: [f32; 2],
    /// World-space impact or terminus point.
    pub end: [f32; 2],
    /// Beam visual width in world units.
    pub width: f32,
    /// Ordnance beam style (`RailgunSlug`, `LaserBeam`, `IonArc`, etc.).
    pub style: WeaponVisualStyle,
    /// Outer neon glow color.
    pub neon_glow: Rgba8,
    /// High-luminance inner core color.
    pub core_color: Rgba8,
    /// Fade intensity (`0.0..=1.0`).
    pub intensity: f32,
    /// Marks point-defense laser intercepts for extra terminal flare flash.
    pub is_laser_defense: bool,
}

/// Nano-lathe construction, repair, or reclaim beam classification.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum WorkBeamKind {
    /// Electric cyan construction nano-lathe beam with welding sparks.
    #[default]
    Build = 0,
    /// Emerald green repair nano-beam with healing spark flicker.
    Repair = 1,
    /// Amber/gold reclaim siphon beam pulling energy back to the engineer.
    Reclaim = 2,
}

impl WorkBeamKind {
    /// Returns the compact shader code (`0..=2`).
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Animated nano-lathe construction, repair, or reclaim beam with welding sparks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderWorkBeam {
    /// World-space emitter origin (builder / engineer / repair bay / carrier).
    pub start: [f32; 2],
    /// World-space target point (building under construction, damaged unit, or wreck).
    pub end: [f32; 2],
    /// Build (cyan), repair (emerald), or reclaim (amber).
    pub kind: WorkBeamKind,
    /// Beam & welding-spark intensity (`0.0..=1.0`).
    pub intensity: f32,
}

/// Expanding multi-puff flamethrower fire stream (`Flame Mech`, `Flamethrower Turret`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderFlameStream {
    /// World-space nozzle origin.
    pub start: [f32; 2],
    /// World-space flame terminus.
    pub end: [f32; 2],
    /// Half-width of the expanding fire cone at `end` in world units.
    pub spread: f32,
    /// Flame intensity (`0.0..=1.0`).
    pub intensity: f32,
    /// Deterministic animation phase seed.
    pub seed: f32,
}

/// Expanding ground click/order confirmation ripple ring.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderOrderRipple {
    /// World-space command click position.
    pub pos: [f32; 2],
    /// Maximum ripple radius in world units.
    pub radius: f32,
    /// Expansion progress (`0.0` = click moment, `1.0` = faded).
    pub progress: f32,
    /// Ripple neon color (cyan for move, crimson for attack, emerald for repair).
    pub color: Rgba8,
}

/// Standalone per-weapon muzzle flash emitted by simulation VFX telemetry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderMuzzleFlash {
    /// World-space muzzle tip position.
    pub pos: [f32; 2],
    /// Firing direction angle in radians.
    pub angle: f32,
    /// Weapon-specific muzzle flash visual archetype.
    pub style: MuzzleFlashStyle,
    /// Flash intensity (`0.0..=1.0`, fading with effect age).
    pub intensity: f32,
    /// Visual scale multiplier (`1.0` default).
    pub scale: f32,
}

/// Standalone water V-wake or submarine dive/surface ripple emitted by simulation VFX telemetry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderWaterWake {
    /// World-space wake or dive ripple position.
    pub pos: [f32; 2],
    /// Travel heading angle in radians.
    pub angle: f32,
    /// `true` for expanding circular dive ripple, `false` for V-shaped foam wake.
    pub is_dive: bool,
    /// Animation progress (`0.0..=1.0`).
    pub progress: f32,
    /// Footprint scale in world units.
    pub radius: f32,
}

/// Pulsing hexagonal / ring energy shield dome with directional impact ripple.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderShield {
    /// Optional owning simulation unit handle for smooth `60 Hz` → `144 Hz+` interpolation.
    #[serde(default)]
    pub unit_id: Option<UnitId>,
    /// World-space shield center.
    pub pos: [f32; 2],
    /// Shield radius in world units.
    pub radius: f32,
    /// Remaining shield charge fraction (`0.0..=1.0`).
    pub strength_frac: f32,
    /// Recent impact flash intensity (`0.0..=1.0`).
    pub hit_flash: f32,
    /// Direction angle in radians toward the most recent incoming shield hit.
    pub hit_angle: f32,
    /// Neon shield color (typically cyan or violet).
    pub color: Rgba8,
}

impl Default for RenderShield {
    fn default() -> Self {
        Self {
            unit_id: None,
            pos: [0.0, 0.0],
            radius: 1.5,
            strength_frac: 1.0,
            hit_flash: 0.0,
            hit_angle: 0.0,
            color: CYBERPUNK_HUD.shield_cyan,
        }
    }
}

/// Destroyed unit hull wreck resting on the battlefield.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RenderWreck {
    /// World-space center position.
    pub pos: [f32; 2],
    /// Resting heading angle in radians.
    pub heading: f32,
    /// Footprint radius in world units.
    pub radius: f32,
    /// Original chassis silhouette rendered charred and fractured.
    pub chassis_shape: ChassisShape,
    /// Embers / smolder glow intensity (`0.0..=1.0`).
    pub smoke_intensity: f32,
    /// Original prototype name. Resolve against the current atlas even after a mod reload.
    #[serde(default)]
    pub code_name: Option<String>,
}

/// Explosion / shockwave classification.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum ExplosionKind {
    /// Standard medium plasma / ordnance detonation ring.
    #[default]
    Standard,
    /// Compact small-caliber / light-unit detonation flash + puff.
    Small,
    /// Medium multi-stage fiery ring + shockwave detonation.
    Medium,
    /// Heavy artillery / battleship multi-stage fireball + shockwave.
    Large,
    /// Massive experimental-tier triple-ring thermobaric plasma detonation.
    Experimental,
    /// Expanding multi-stage cyberpunk thermonuclear detonation & mushroom plume.
    NukeShockwave,
    /// Crisp high-energy anti-nuke mid-air EMP intercept starburst.
    AntiNukeIntercept,
    /// Point-defense Laser Defense mid-air spark/fizzle deflection ring.
    LaserDeflect,
    /// Airburst flak detonation flash.
    FlakBurst,
}

/// Expanding explosion, nuke shockwave, or anti-nuke intercept flash.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderExplosion {
    /// World-space detonation center.
    pub pos: [f32; 2],
    /// Maximum blast radius in world units.
    pub radius: f32,
    /// Animation progress (`0.0` = initial flash, `1.0` = dissipated).
    pub progress: f32,
    /// Visual style of the blast.
    pub kind: ExplosionKind,
    /// Primary neon shockwave color.
    pub primary_color: Rgba8,
    /// Hot central flash core color.
    pub core_color: Rgba8,
}

/// Fog-of-war visibility states encoded in [`RenderFogGrid::cells`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum FogVisibility {
    /// Never seen: opaque dark obsidian-slate shroud.
    Unexplored = 0,
    /// Previously explored: dimmed terrain veil.
    Explored = 1,
    /// Actively within friendly vision: fully revealed.
    Visible = 2,
}

/// Coarse fog-of-war grid sampled smoothly across the map.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderFogGrid {
    /// Grid width in fog cells.
    pub width: u32,
    /// Grid height in fog cells.
    pub height: u32,
    /// World units covered by each fog cell.
    pub cell_size: f32,
    /// Row-major cell states (`0` = unexplored shroud, `1` = explored dimmed, `2` = visible).
    pub cells: Vec<u8>,
}

impl RenderFogGrid {
    /// Allocates a fog grid initialized to a single [`FogVisibility`] state.
    #[must_use]
    pub fn filled(width: u32, height: u32, cell_size: f32, visibility: FogVisibility) -> Self {
        let len = (width as usize).saturating_mul(height as usize);
        Self {
            width,
            height,
            cell_size,
            cells: vec![visibility as u8; len],
        }
    }

    /// Samples the normalized visibility (`0.0` = shroud, `0.5` = explored, `1.0` = visible)
    /// at the given world coordinate using bilinear interpolation.
    #[must_use]
    pub fn sample_visibility(&self, world: [f32; 2]) -> f32 {
        if self.width == 0
            || self.height == 0
            || !self.cell_size.is_finite()
            || self.cell_size <= 0.0
            || self.cells.is_empty()
            || !world[0].is_finite()
            || !world[1].is_finite()
        {
            return 1.0;
        }
        let gx = (world[0] / self.cell_size) - 0.5;
        let gy = (world[1] / self.cell_size) - 0.5;

        #[allow(clippy::cast_possible_truncation)]
        let x0 = gx.floor() as i32;
        #[allow(clippy::cast_possible_truncation)]
        let y0 = gy.floor() as i32;
        #[allow(clippy::cast_precision_loss)]
        let fx = (gx - x0 as f32).clamp(0.0, 1.0);
        #[allow(clippy::cast_precision_loss)]
        let fy = (gy - y0 as f32).clamp(0.0, 1.0);

        let c00 = self.cell_value(x0, y0);
        let c10 = self.cell_value(x0.saturating_add(1), y0);
        let c01 = self.cell_value(x0, y0.saturating_add(1));
        let c11 = self.cell_value(x0.saturating_add(1), y0.saturating_add(1));

        let top = c00 + (c10 - c00) * fx;
        let bot = c01 + (c11 - c01) * fx;
        top + (bot - top) * fy
    }

    // A blended edge is not evidence that this projectile entered sight.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn visible_cell(&self, pos: [f32; 2]) -> bool {
        if !self.cell_size.is_finite()
            || self.cell_size <= 0.0
            || pos.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return false;
        }
        let [x, y] = pos.map(|v| (v / self.cell_size) as u32);
        x < self.width
            && y < self.height
            && self.cells.get(
                (y as usize)
                    .saturating_mul(self.width as usize)
                    .saturating_add(x as usize),
            ) == Some(&(FogVisibility::Visible as u8))
    }

    fn cell_value(&self, x: i32, y: i32) -> f32 {
        let max_x = i32::try_from(self.width.saturating_sub(1)).unwrap_or(0);
        let max_y = i32::try_from(self.height.saturating_sub(1)).unwrap_or(0);
        let cx = u32::try_from(x.clamp(0, max_x)).unwrap_or(0) as usize;
        let cy = u32::try_from(y.clamp(0, max_y)).unwrap_or(0) as usize;
        let idx = cy.saturating_mul(self.width as usize).saturating_add(cx);
        match self.cells.get(idx).copied().unwrap_or(2) {
            0 => 0.0,
            1 => 0.5,
            _ => 1.0,
        }
    }
}

/// Last-seen dimmed enemy structure ghost ("fog memory") rendered inside explored fog.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderFogGhost {
    /// Simulation prototype identifier for this remembered structure.
    pub unit_type: UnitTypeId,
    /// Canonical prototype `code_name` slug (e.g. `"core:land_factory_t1"` or `"command_center"`)
    /// used directly to resolve the building hull sprite from [`crate::UnitAtlas`].
    #[serde(default)]
    pub code_name: String,
    /// Owning alliance / team identifier (drives subtle desaturated hologram tint).
    pub team: TeamId,
    /// World-space center position `[x, y]`.
    pub pos: [f32; 2],
    /// Visual collision / footprint radius in world units.
    pub radius: f32,
    /// Whether the structure was completed when last observed (`false` = under-construction wireframe).
    pub is_complete: bool,
}

impl Default for RenderFogGhost {
    fn default() -> Self {
        Self {
            unit_type: UnitTypeId(0),
            code_name: String::new(),
            team: TeamId(0),
            pos: [0.0, 0.0],
            radius: 1.0,
            is_complete: true,
        }
    }
}

/// Pulsing radar contact blip rendered even inside fogged sectors.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderRadarBlip {
    /// World-space detected contact coordinate.
    pub pos: [f32; 2],
    /// Contact alliance / team.
    pub team: TeamId,
    /// Detected movement domain.
    pub domain: MoveDomain,
    /// Animation pulse phase `[0.0, 1.0)`.
    pub pulse_phase: f32,
    /// Blip neon accent color.
    pub color: Rgba8,
}

/// Semantic classification of a live world-space tactical range ring overlay.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[repr(u8)]
pub enum RangeRingKind {
    /// Ground / general weapon attack range ring (red-orange).
    #[default]
    Attack = 0,
    /// Anti-air engagement envelope ring (cyan).
    AntiAir = 1,
    /// Engineer build / repair / reclaim nano-lathe reach ring (emerald).
    BuildRepair = 2,
    /// Point-defense Laser Defense intercept dome ring (electric blue).
    LaserDefense = 3,
    /// Strategic Anti-Nuke missile intercept perimeter ring (amber dashed).
    AntiNuke = 4,
    /// Shield envelope maintained by an active generator.
    Shield = 5,
}

impl RangeRingKind {
    /// Returns the compact numeric code (`0..=5`) for this range ring kind.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Returns the default high-contrast cyberpunk neon color for this ring category.
    #[must_use]
    pub const fn default_color(self) -> Rgba8 {
        match self {
            Self::Attack => Rgba8::from_rgb(0xFF, 0x4D, 0x2E),
            Self::AntiAir => Rgba8::from_rgb(0x00, 0xE8, 0xFF),
            Self::BuildRepair => Rgba8::from_rgb(0x22, 0xE5, 0x7A),
            Self::LaserDefense => Rgba8::from_rgb(0x3B, 0x82, 0xFF),
            Self::AntiNuke => Rgba8::from_rgb(0xFF, 0xB8, 0x1C),
            Self::Shield => Rgba8::from_rgb(0x63, 0xDE, 0xFF),
        }
    }
}

/// Live world-space tactical range ring rendered for selected units and active build ghosts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderRangeRing {
    /// World-space ring center `[x, y]`.
    pub pos: [f32; 2],
    /// Ring radius in map tiles.
    pub radius_tiles: f32,
    /// Semantic ring class determining neon color & styling.
    pub kind: RangeRingKind,
    /// When `true`, draws crisp animated angular dashes instead of a continuous perimeter.
    pub dashed: bool,
    /// Overall ring visibility opacity (`0.0..=1.0`).
    pub alpha: f32,
}

impl Default for RenderRangeRing {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0],
            radius_tiles: 10.0,
            kind: RangeRingKind::Attack,
            dashed: false,
            alpha: 0.85,
        }
    }
}

/// Threat / anti-air killzone danger ring overlay (e.g. avoided by Smart-Pathing).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderThreatZone {
    /// World-space center of the enemy firing / AA envelope.
    pub center: [f32; 2],
    /// Danger zone radius in world units.
    pub radius: f32,
    /// Threat intensity (`0.0..=1.0`).
    pub severity: f32,
    /// Marks dedicated anti-air killzones for distinct hazard styling.
    pub is_anti_air: bool,
    /// Danger ring neon accent color (typically crimson-magenta or warning amber).
    pub color: Rgba8,
}

/// Tactical Smart-Pathing ghost flank route preview line with optional danger-zone overlays.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderGhostRoute {
    /// Ordered world-space waypoints forming the smooth flank trajectory.
    pub waypoints: Vec<[f32; 2]>,
    /// True for a refined flank route (glowing cyan); false for caution/retreat (amber).
    pub is_flank: bool,
    /// Route confidence score (`0.0..=1.0`) modulating glow brightness.
    pub confidence: f32,
    /// Primary dashed neon trail color.
    pub color: Rgba8,
    /// Threat danger-zone rings avoided by this ghost route.
    pub threat_rings: Vec<RenderThreatZone>,
}

/// Factory or unit tactical rally line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderRallyLine {
    /// Origin world coordinate (factory or unit).
    pub from: [f32; 2],
    /// Rally destination world coordinate.
    pub to: [f32; 2],
    /// Rally line neon color.
    pub color: Rgba8,
}

/// Connected `Shift`-queued waypoint chain rendered for selected units.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderWaypointChain {
    /// Ordered world-space polyline starting at the unit position followed by queued waypoints.
    pub points: Vec<[f32; 2]>,
    /// Cyberpunk neon accent color (cyan = move, crimson = attack-move, emerald = patrol/repair).
    pub color: Rgba8,
    /// Marks attack-move waypoint chains for sharper tactical accenting.
    pub is_attack: bool,
    /// Marks looping patrol chains.
    pub is_patrol: bool,
}

/// Active RMB-drag line formation preview showing exact unit landing slots and facing direction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderFormationPreview {
    /// Exact world-space landing slot coordinates along the dragged formation line.
    pub slots: Vec<[f32; 2]>,
    /// Perpendicular squad facing direction in radians.
    pub facing_angle: f32,
    /// Cyberpunk neon accent color (typically glowing cyan).
    pub color: Rgba8,
}

/// Visual-only map landmark prop archetype rendered on top of terrain.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[repr(u8)]
pub enum RenderPropKind {
    /// Tall evergreen conifer tree.
    #[default]
    PineTree = 0,
    /// Full leafy deciduous canopy tree.
    BroadleafTree = 1,
    /// Coastal / oasis palm tree.
    PalmTree = 2,
    /// Charred or withered skeletal tree.
    DeadTree = 3,
    /// Rounded weathered boulder.
    Boulder = 4,
    /// Jagged multi-faceted rock outcrop.
    RockOutcrop = 5,
    /// 3D-shaded alpine mountain peak / ridge crag.
    MountainPeak = 6,
    /// Recessed shell or impact crater.
    Crater = 7,
    /// Broken weathered industrial ruin wall.
    RuinWall = 8,
    /// Low-profile fortified concrete bunker relic.
    ConcreteBunker = 9,
    /// Bridge pier / structural support piling.
    BridgePiling = 10,
    /// Clustered wetland cattails / marsh reeds.
    MarshReeds = 11,
    /// Translucent crystalline glacial ice spire.
    IceSpire = 12,
    /// Glowing volcanic lava vent / fumarole.
    LavaVent = 13,
    /// Wind-sculpted snowdrift ridge.
    SnowDrift = 14,
}

impl RenderPropKind {
    /// Total number of distinct landmark prop archetypes (`15`).
    pub const COUNT: usize = 15;

    /// Returns the compact discriminant code (`0..=14`).
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Converts a numeric code (`0..=14`) into a [`RenderPropKind`].
    #[must_use]
    pub const fn from_u8(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::PineTree),
            1 => Some(Self::BroadleafTree),
            2 => Some(Self::PalmTree),
            3 => Some(Self::DeadTree),
            4 => Some(Self::Boulder),
            5 => Some(Self::RockOutcrop),
            6 => Some(Self::MountainPeak),
            7 => Some(Self::Crater),
            8 => Some(Self::RuinWall),
            9 => Some(Self::ConcreteBunker),
            10 => Some(Self::BridgePiling),
            11 => Some(Self::MarshReeds),
            12 => Some(Self::IceSpire),
            13 => Some(Self::LavaVent),
            14 => Some(Self::SnowDrift),
            _ => None,
        }
    }
}

/// World-space map landmark prop (boulder, peak, crater, ruin, vent, decorative tree, etc.).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderMapProp {
    /// World-space center coordinate.
    pub pos: [f32; 2],
    /// Landmark visual archetype.
    pub kind: RenderPropKind,
    /// Visual scale multiplier (`1.0` = standard 1-tile footprint).
    pub scale: f32,
    /// Deterministic visual variation index (`0..=255`).
    pub variant: u8,
}

/// World-space live destructible simulation tree streamed from `SimWorld::trees` (`MAP-005`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderTree {
    /// World-space trunk center coordinate.
    pub pos: [f32; 2],
    /// Tree family (`0` = palm, `1` = deciduous, `2` = snow/pine).
    pub tree_type: u8,
    /// Authored visual variant (`0..=4`).
    pub sub_type: u8,
    /// Whether the tree has been felled by units or splash damage.
    pub felled: bool,
    /// Fall direction in radians (used when `felled == true`).
    pub fall_angle_rad: f32,
}

/// Transport loading slots, in the same units as the boarding rule.
/// Sum only the weights of already embarked passengers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransportOccupancy {
    pub used: u16,
    pub capacity: u16,
}

/// Optional local presentation data for one viewer in one match. Recreate this
/// on match changes, replay seeks or a change in spectator privileges. Never
/// feed it into simulation, networking or AI visibility decisions.
#[derive(Clone, Debug, Default)]
pub struct ViewerPresentation {
    /// Rebuild from the same snapshot as the visible units, omitting redacted holds.
    pub transports: HashMap<UnitId, TransportOccupancy>,
    seen_shells: HashSet<ProjectileId>,
    viewer: Option<TeamId>,
}

impl ViewerPresentation {
    /// A previous draw can relax only point visibility for an ordinary shell.
    /// The bridge must still enforce shooter stealth and submergence rules.
    #[must_use]
    pub fn has_seen_shell(&self, viewer: TeamId, id: ProjectileId) -> bool {
        self.viewer == Some(viewer) && self.seen_shells.contains(&id)
    }

    /// Record the filtered frame only after successful presentation. An unseen
    /// off-camera shell cannot become visible by crossing sight between draws.
    /// Expired or redacted shots disappear with their generational handles.
    #[allow(clippy::cast_precision_loss)]
    pub fn record_presented(
        &mut self,
        viewer: TeamId,
        frame: &RenderSnapshot,
        width: u32,
        height: u32,
    ) {
        let viewport = [width as f32, height as f32];
        let mut seen = HashSet::new();
        for shot in &frame.projectiles {
            if shot.kind != ProjectileKind::Ballistic || shot.is_torpedo {
                continue;
            }
            let [x, y] = frame.camera.world_to_physical_screen(
                shot.visual_position(),
                viewport,
                frame.safe_dpi_scale(),
            );
            if self.has_seen_shell(viewer, shot.id)
                || ((0.0..viewport[0]).contains(&x)
                    && (0.0..viewport[1]).contains(&y)
                    && frame
                        .fog
                        .as_ref()
                        .is_none_or(|fog| fog.visible_cell(shot.pos)))
            {
                seen.insert(shot.id);
            }
        }
        self.seen_shells = seen;
        self.viewer = Some(viewer);
    }

    pub(crate) fn above_fog(&self, viewer: TeamId, shot: &RenderProjectile) -> bool {
        shot.kind == ProjectileKind::Ballistic
            && !shot.is_torpedo
            && self.has_seen_shell(viewer, shot.id)
    }
}

impl RenderProjectile {
    pub(crate) fn visual_position(&self) -> [f32; 2] {
        let arc_h = if self.arc_height.is_finite() {
            self.arc_height.max(0.0)
        } else {
            0.0
        };
        [self.pos[0], self.pos[1] - arc_h * 0.48]
    }
}

/// Complete decoupled frame state handed from `rw-sim` / `rw-client` to `rw-render`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderSnapshot {
    /// Simulation tick at which this snapshot was captured.
    pub tick: Tick,
    /// Continuous animation clock in seconds (drives grid pulse, ripples, shield hexes, dashes).
    pub time_secs: f32,
    /// Active cyberpunk biome driving terrain & atmospheric palette.
    pub biome: BiomeKind,
    /// Active quality preset (`High` / `LowFx`).
    pub quality: RenderQuality,
    /// Active 2D camera viewport transform (zoom in logical points per world unit).
    pub camera: Camera2D,
    /// Display `HiDPI` scale factor (`pixels_per_point`, e.g. `1.0`, `1.25`, `1.5`, `2.0`).
    /// Keeps physical GPU rendering pixel-locked to `egui` logical viewport coordinates.
    #[serde(default = "default_dpi_scale")]
    pub dpi_scale: f32,
    /// Map width in tiles.
    pub map_width: u32,
    /// Map height in tiles.
    pub map_height: u32,
    /// World units per terrain tile.
    pub tile_size: f32,
    /// Row-major terrain classification grid (`map_width * map_height`).
    pub terrain: Vec<TerrainKind>,
    /// Optional row-major visual elevation grid (`0..=5`, auto-derived from `terrain` if omitted).
    pub elevation: Vec<u8>,
    /// Optional row-major visual road/pad mask (`0` = none, `1` = dirt path, `2` = paved road/pad).
    pub road_mask: Vec<u8>,
    /// Optional row-major visual material override (`TerrainVisualMaterial` discriminant `0..=4`, `MAP-007`).
    #[serde(default)]
    pub visual_material: Vec<u8>,
    /// Deterministic visual landmark props (boulders, peaks, craters, ruins, vents, decorative landmarks).
    pub props: Vec<RenderMapProp>,
    /// Live destructible simulation trees with standing/felled state (`MAP-005`).
    #[serde(default)]
    pub trees: Vec<RenderTree>,
    /// Active live units.
    pub units: Vec<RenderUnit>,
    /// Active flying projectiles.
    pub projectiles: Vec<RenderProjectile>,
    /// Active energy beams and laser point-defense flashes.
    pub beams: Vec<RenderBeam>,
    /// Active nano-lathe construction, repair, and reclaim work beams.
    pub work_beams: Vec<RenderWorkBeam>,
    /// Active expanding flamethrower fire streams.
    pub flame_streams: Vec<RenderFlameStream>,
    /// Active protective energy shields.
    pub shields: Vec<RenderShield>,
    /// Battlefield unit wrecks.
    pub wrecks: Vec<RenderWreck>,
    /// Expanding explosions, thermonuclear shockwaves, and anti-nuke intercepts.
    pub explosions: Vec<RenderExplosion>,
    /// Expanding ground click/order confirmation ripples.
    pub order_ripples: Vec<RenderOrderRipple>,
    /// Standalone simulation-emitted muzzle flash bursts.
    pub muzzle_flashes: Vec<RenderMuzzleFlash>,
    /// Standalone simulation-emitted water wakes and dive ripples.
    pub water_wakes: Vec<RenderWaterWake>,
    /// Optional fog-of-war grid (`None` renders full map visibility).
    pub fog: Option<RenderFogGrid>,
    /// Optional temporally smoothed row-major fog visibility texels (`0` = unexplored shroud,
    /// `128` = explored memory, `255` = visible; length `fog.width * fog.height`).
    /// When provided alongside `fog: Some(...)`, used directly as fog texels for silky `144 Hz`
    /// client-side temporal interpolation without changing [`RenderFogGrid::cells`] semantics.
    #[serde(default)]
    pub fog_smooth: Option<Vec<u8>>,
    /// Last-seen dimmed enemy structure ghosts ("fog memory") rendered inside explored fog.
    #[serde(default)]
    pub fog_ghosts: Vec<RenderFogGhost>,
    /// Radar contact blips rendered above fog of war.
    pub radar_blips: Vec<RenderRadarBlip>,
    /// Tactical Smart-Pathing flank preview ghost routes.
    pub ghost_routes: Vec<RenderGhostRoute>,
    /// Standalone threat danger-zone rings.
    pub threat_zones: Vec<RenderThreatZone>,
    /// Live world-space range rings displayed around selected units and active build ghosts.
    #[serde(default)]
    pub range_rings: Vec<RenderRangeRing>,
    /// Factory and squad rally lines.
    pub rally_lines: Vec<RenderRallyLine>,
    /// Connected `Shift`-queued waypoint chains for selected units.
    pub waypoint_chains: Vec<RenderWaypointChain>,
    /// Optional active RMB-drag line formation slot & facing preview.
    pub formation_preview: Option<RenderFormationPreview>,
    /// Optional world-space drag selection rectangle `[min_x, min_y, max_x, max_y]`.
    pub selection_box: Option<[f32; 4]>,
    /// When `true`, renders HP status bars on damaged visible units even when unselected
    /// (full-HP units stay uncluttered, matching standard RTS `showHp` behavior).
    #[serde(default)]
    pub always_show_hp_bars: bool,
    /// When `true` (default), renders queued unit waypoint chains (`SUB_WAYPOINT_CHAIN_SEGMENT`).
    #[serde(default = "default_true")]
    pub show_unit_waypoints: bool,
}

impl RenderSnapshot {
    /// Returns this snapshot's sanitized `HiDPI` display scale factor (`pixels_per_point`).
    #[must_use]
    pub fn safe_dpi_scale(&self) -> f32 {
        sanitize_dpi_scale(self.dpi_scale)
    }

    /// Captures the immutable static map arrays (`terrain`, `elevation`, `road_mask`, `props`)
    /// into a reference-counted [`SharedMapStatic`] with a precomputed terrain fingerprint for
    /// O(1) sharing and zero per-frame terrain re-hashing across `144 Hz` frames.
    #[must_use]
    pub fn extract_shared_map(&self) -> SharedMapStatic {
        SharedMapStatic::from_snapshot(self)
    }
}

/// Immutable `Arc`-shared static map payload with a precomputed `128`-bit terrain fingerprint.
///
/// Cloning is `O(1)` (`Arc::clone`) and passing it to [`crate::prepare_frame_with_shared_map`]
/// avoids both per-frame static map cloning and per-frame terrain fingerprinting at `144 Hz+`.
#[derive(Clone, Debug, PartialEq)]
pub struct SharedMapStatic {
    /// Map width in tiles.
    pub map_width: u32,
    /// Map height in tiles.
    pub map_height: u32,
    /// World units per terrain tile.
    pub tile_size: f32,
    /// Active battlefield biome.
    pub biome: BiomeKind,
    /// Shared row-major terrain classification grid.
    pub terrain: Arc<[TerrainKind]>,
    /// Shared row-major visual elevation grid.
    pub elevation: Arc<[u8]>,
    /// Shared row-major visual road/pad mask.
    pub road_mask: Arc<[u8]>,
    /// Shared row-major visual material override grid (`MAP-007`).
    pub visual_material: Arc<[u8]>,
    /// Shared static visual landmark props.
    pub props: Arc<[RenderMapProp]>,
    /// Precomputed deterministic `128`-bit terrain fingerprint matching
    /// [`crate::compute_terrain_fingerprint`].
    pub fingerprint: (u64, u64),
}

impl SharedMapStatic {
    /// Captures static map geometry and precomputes its terrain fingerprint once from `snapshot`.
    #[must_use]
    pub fn from_snapshot(snapshot: &RenderSnapshot) -> Self {
        let fingerprint = crate::batch::compute_terrain_fingerprint(snapshot);
        Self {
            map_width: snapshot.map_width,
            map_height: snapshot.map_height,
            tile_size: snapshot.tile_size,
            biome: snapshot.biome,
            terrain: Arc::from(snapshot.terrain.as_slice()),
            elevation: Arc::from(snapshot.elevation.as_slice()),
            road_mask: Arc::from(snapshot.road_mask.as_slice()),
            visual_material: Arc::from(snapshot.visual_material.as_slice()),
            props: Arc::from(snapshot.props.as_slice()),
            fingerprint,
        }
    }
}

impl Default for RenderSnapshot {
    fn default() -> Self {
        Self {
            tick: Tick::ZERO,
            time_secs: 0.0,
            biome: BiomeKind::NeonRidge,
            quality: RenderQuality::High,
            camera: Camera2D::default(),
            dpi_scale: default_dpi_scale(),
            map_width: 64,
            map_height: 64,
            tile_size: 1.0,
            terrain: Vec::new(),
            elevation: Vec::new(),
            road_mask: Vec::new(),
            visual_material: Vec::new(),
            props: Vec::new(),
            trees: Vec::new(),
            units: Vec::new(),
            projectiles: Vec::new(),
            beams: Vec::new(),
            work_beams: Vec::new(),
            flame_streams: Vec::new(),
            shields: Vec::new(),
            wrecks: Vec::new(),
            explosions: Vec::new(),
            order_ripples: Vec::new(),
            muzzle_flashes: Vec::new(),
            water_wakes: Vec::new(),
            fog: None,
            fog_smooth: None,
            fog_ghosts: Vec::new(),
            radar_blips: Vec::new(),
            ghost_routes: Vec::new(),
            threat_zones: Vec::new(),
            range_rings: Vec::new(),
            rally_lines: Vec::new(),
            waypoint_chains: Vec::new(),
            formation_preview: None,
            selection_box: None,
            always_show_hp_bars: false,
            show_unit_waypoints: default_true(),
        }
    }
}

/// Frame performance and budget telemetry returned by every render call.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameStats {
    /// Total GPU draw calls submitted for this frame (strictly `<= 20`).
    pub draw_calls: u32,
    /// Total instanced primitives rendered across all batches.
    pub instance_count: u32,
    /// Estimated resident GPU VRAM footprint in bytes (strictly `< 150 MB`).
    pub vram_estimate_bytes: u64,
    /// True for `wgpu` submissions, including a software adapter's surface blit.
    /// False for standalone CPU rasterization without a device.
    pub used_gpu: bool,
    /// Strategic-zoom icon cross-fade blend `[0.0, 1.0]` used during this frame.
    pub strategic_blend: f32,
}

/// Linearly interpolates between `a` and `b` by `t`.
#[must_use]
pub fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Linearly interpolates between two 2D positions by `t`.
#[must_use]
pub fn lerp_vec2(a: [f32; 2], b: [f32; 2], t: f32) -> [f32; 2] {
    [lerp_f32(a[0], b[0], t), lerp_f32(a[1], b[1], t)]
}

/// Wraps an angle in radians into `(-PI, PI]` (non-finite inputs safely return `0.0`).
#[must_use]
pub fn wrap_angle_pi(angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    let mut wrapped = (angle + PI).rem_euclid(TAU) - PI;
    if wrapped <= -PI {
        wrapped += TAU;
    }
    wrapped
}

/// Interpolates between two radian angles along the shortest angular arc across `±π`.
#[must_use]
pub fn lerp_angle_shortest(a: f32, b: f32, t: f32) -> f32 {
    let delta = wrap_angle_pi(b - a);
    wrap_angle_pi(a + delta * t)
}

fn interpolate_fog_smooth_into(
    prev: Option<&[u8]>,
    curr: Option<&[u8]>,
    t: f32,
    out: &mut Option<Vec<u8>>,
) {
    match (prev, curr) {
        (Some(pf), Some(cf)) if pf.len() == cf.len() => {
            let buf = out.get_or_insert_with(|| Vec::with_capacity(cf.len()));
            buf.clear();
            buf.extend(pf.iter().zip(cf.iter()).map(|(&p, &c)| {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let v = lerp_f32(f32::from(p), f32::from(c), t)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                v
            }));
        }
        (_, Some(cf)) => {
            let buf = out.get_or_insert_with(|| Vec::with_capacity(cf.len()));
            buf.clear();
            buf.extend_from_slice(cf);
        }
        (_, None) => {
            *out = None;
        }
    }
}

fn interpolate_units_into(
    prev: &[RenderUnit],
    curr: &[RenderUnit],
    t: f32,
    out: &mut Vec<RenderUnit>,
) {
    out.clear();
    out.reserve(curr.len().saturating_sub(out.capacity()));
    let prev_sorted = prev.windows(2).all(|w| w[0].id < w[1].id);
    if prev_sorted {
        let curr_sorted = curr.windows(2).all(|w| w[0].id < w[1].id);
        if curr_sorted {
            let mut p_idx = 0_usize;
            for cu in curr {
                while p_idx < prev.len() && prev[p_idx].id < cu.id {
                    p_idx += 1;
                }
                if p_idx < prev.len() && prev[p_idx].id == cu.id {
                    out.push(interpolate_unit(&prev[p_idx], cu, t));
                } else {
                    out.push(cu.clone());
                }
            }
        } else {
            for cu in curr {
                match prev.binary_search_by_key(&cu.id, |u| u.id) {
                    Ok(idx) => out.push(interpolate_unit(&prev[idx], cu, t)),
                    Err(_) => out.push(cu.clone()),
                }
            }
        }
        return;
    }

    let prev_units: HashMap<UnitId, &RenderUnit> = prev.iter().map(|u| (u.id, u)).collect();
    for cu in curr {
        out.push(
            prev_units
                .get(&cu.id)
                .map_or_else(|| cu.clone(), |pu| interpolate_unit(pu, cu, t)),
        );
    }
}

fn interpolate_projectiles_into(
    prev: &[RenderProjectile],
    curr: &[RenderProjectile],
    t: f32,
    out: &mut Vec<RenderProjectile>,
) {
    out.clear();
    out.reserve(curr.len().saturating_sub(out.capacity()));
    let lerp_proj = |pp: &RenderProjectile, cp: &RenderProjectile| RenderProjectile {
        pos: lerp_vec2(pp.pos, cp.pos, t),
        prev_pos: lerp_vec2(pp.prev_pos, cp.prev_pos, t),
        angle: lerp_angle_shortest(pp.angle, cp.angle, t),
        age_secs: lerp_f32(pp.age_secs, cp.age_secs, t),
        arc_height: lerp_f32(pp.arc_height, cp.arc_height, t),
        ..cp.clone()
    };

    let prev_sorted = prev.windows(2).all(|w| w[0].id < w[1].id);
    if prev_sorted {
        let curr_sorted = curr.windows(2).all(|w| w[0].id < w[1].id);
        if curr_sorted {
            let mut p_idx = 0_usize;
            for cp in curr {
                while p_idx < prev.len() && prev[p_idx].id < cp.id {
                    p_idx += 1;
                }
                if p_idx < prev.len() && prev[p_idx].id == cp.id {
                    out.push(lerp_proj(&prev[p_idx], cp));
                } else {
                    out.push(cp.clone());
                }
            }
        } else {
            for cp in curr {
                match prev.binary_search_by_key(&cp.id, |p| p.id) {
                    Ok(idx) => out.push(lerp_proj(&prev[idx], cp)),
                    Err(_) => out.push(cp.clone()),
                }
            }
        }
        return;
    }

    let prev_proj: HashMap<ProjectileId, &RenderProjectile> =
        prev.iter().map(|p| (p.id, p)).collect();
    for cp in curr {
        out.push(
            prev_proj
                .get(&cp.id)
                .map_or_else(|| cp.clone(), |pp| lerp_proj(pp, cp)),
        );
    }
}

/// Smoothly interpolates between two consecutive `60 Hz` [`RenderSnapshot`] frames
/// into a reusable destination buffer `out` for `144 Hz+` display refresh rates.
///
/// Reuses `out`'s existing heap capacities and avoids copying static map arrays
/// (`terrain`, `elevation`, `road_mask`, `props`) when `out` already holds the same map.
pub fn interpolate_snapshots_into(
    prev: &RenderSnapshot,
    curr: &RenderSnapshot,
    alpha: f32,
    out: &mut RenderSnapshot,
) {
    if !alpha.is_finite() {
        let src = if !alpha.is_nan() && alpha.is_sign_negative() {
            prev
        } else {
            curr
        };
        copy_snapshot_reusing_static(src, out);
        return;
    }
    let t = alpha.clamp(0.0, 1.0);
    if t <= 0.0 {
        copy_snapshot_reusing_static(prev, out);
        return;
    }
    if t >= 1.0 {
        copy_snapshot_reusing_static(curr, out);
        return;
    }

    sync_static_map_fields(curr, out);
    out.tick = curr.tick;
    out.time_secs = lerp_f32(prev.time_secs, curr.time_secs, t);
    out.biome = curr.biome;
    out.quality = curr.quality;
    out.camera = Camera2D {
        center: lerp_vec2(prev.camera.center, curr.camera.center, t),
        zoom: lerp_f32(prev.camera.zoom, curr.camera.zoom, t),
        strategic_zoom_threshold: curr.camera.strategic_zoom_threshold,
    };
    out.dpi_scale = curr.safe_dpi_scale();

    interpolate_units_into(&prev.units, &curr.units, t, &mut out.units);
    interpolate_projectiles_into(
        &prev.projectiles,
        &curr.projectiles,
        t,
        &mut out.projectiles,
    );
    interpolate_shields_into(&prev.shields, &curr.shields, t, &mut out.shields);
    interpolate_range_rings_into(
        &prev.range_rings,
        &curr.range_rings,
        t,
        &mut out.range_rings,
    );
    interpolate_fog_smooth_into(
        prev.fog_smooth.as_deref(),
        curr.fog_smooth.as_deref(),
        t,
        &mut out.fog_smooth,
    );

    out.beams.clone_from(&curr.beams);
    out.trees.clone_from(&curr.trees);
    out.work_beams.clone_from(&curr.work_beams);
    out.flame_streams.clone_from(&curr.flame_streams);
    out.wrecks.clone_from(&curr.wrecks);
    out.explosions.clone_from(&curr.explosions);
    out.order_ripples.clone_from(&curr.order_ripples);
    out.muzzle_flashes.clone_from(&curr.muzzle_flashes);
    out.water_wakes.clone_from(&curr.water_wakes);
    out.fog.clone_from(&curr.fog);
    out.fog_ghosts.clone_from(&curr.fog_ghosts);
    out.radar_blips.clone_from(&curr.radar_blips);
    out.ghost_routes.clone_from(&curr.ghost_routes);
    out.threat_zones.clone_from(&curr.threat_zones);
    out.rally_lines.clone_from(&curr.rally_lines);
    out.waypoint_chains.clone_from(&curr.waypoint_chains);
    out.formation_preview.clone_from(&curr.formation_preview);
    out.selection_box = curr.selection_box;
    out.always_show_hp_bars = curr.always_show_hp_bars;
    out.show_unit_waypoints = curr.show_unit_waypoints;
}

fn sync_static_map_fields(src: &RenderSnapshot, dst: &mut RenderSnapshot) {
    dst.map_width = src.map_width;
    dst.map_height = src.map_height;
    dst.tile_size = src.tile_size;
    if dst.terrain != src.terrain {
        dst.terrain.clone_from(&src.terrain);
    }
    if dst.elevation != src.elevation {
        dst.elevation.clone_from(&src.elevation);
    }
    if dst.road_mask != src.road_mask {
        dst.road_mask.clone_from(&src.road_mask);
    }
    if dst.visual_material != src.visual_material {
        dst.visual_material.clone_from(&src.visual_material);
    }
    if dst.props != src.props {
        dst.props.clone_from(&src.props);
    }
}

fn copy_snapshot_reusing_static(src: &RenderSnapshot, dst: &mut RenderSnapshot) {
    sync_static_map_fields(src, dst);
    dst.tick = src.tick;
    dst.time_secs = src.time_secs;
    dst.biome = src.biome;
    dst.quality = src.quality;
    dst.camera = src.camera;
    dst.dpi_scale = src.dpi_scale;
    dst.trees.clone_from(&src.trees);
    dst.units.clone_from(&src.units);
    dst.projectiles.clone_from(&src.projectiles);
    dst.beams.clone_from(&src.beams);
    dst.work_beams.clone_from(&src.work_beams);
    dst.flame_streams.clone_from(&src.flame_streams);
    dst.shields.clone_from(&src.shields);
    dst.wrecks.clone_from(&src.wrecks);
    dst.explosions.clone_from(&src.explosions);
    dst.order_ripples.clone_from(&src.order_ripples);
    dst.muzzle_flashes.clone_from(&src.muzzle_flashes);
    dst.water_wakes.clone_from(&src.water_wakes);
    dst.fog.clone_from(&src.fog);
    dst.fog_smooth.clone_from(&src.fog_smooth);
    dst.fog_ghosts.clone_from(&src.fog_ghosts);
    dst.radar_blips.clone_from(&src.radar_blips);
    dst.ghost_routes.clone_from(&src.ghost_routes);
    dst.threat_zones.clone_from(&src.threat_zones);
    dst.range_rings.clone_from(&src.range_rings);
    dst.rally_lines.clone_from(&src.rally_lines);
    dst.waypoint_chains.clone_from(&src.waypoint_chains);
    dst.formation_preview.clone_from(&src.formation_preview);
    dst.selection_box = src.selection_box;
    dst.always_show_hp_bars = src.always_show_hp_bars;
    dst.show_unit_waypoints = src.show_unit_waypoints;
}

/// Smoothly interpolates between two consecutive `60 Hz` [`RenderSnapshot`] frames
/// for `144 Hz+` display refresh rates.
///
/// - Matches units by [`UnitId`] and interpolates position, altitude, shortest-arc hull
///   heading, HP/shield/build fractions, and each turret's shortest-arc aim angle, recoil,
///   and muzzle flash.
/// - Matches shields by [`RenderShield::unit_id`] (when `Some`) and smoothly interpolates
///   position, radius, strength, hit flash, and hit angle.
/// - Matches projectiles by [`ProjectileId`] and interpolates positions and shortest-arc angle.
/// - Smoothly interpolates camera center, zoom, and animation time.
/// - Non-finite `alpha` values (`NaN`, `+inf`) safely return `curr` (`-inf` returns `prev`);
///   finite `alpha` is clamped to `[0.0, 1.0]`.
#[must_use]
pub fn interpolate_snapshots(
    prev: &RenderSnapshot,
    curr: &RenderSnapshot,
    alpha: f32,
) -> RenderSnapshot {
    if !alpha.is_finite() {
        return if !alpha.is_nan() && alpha.is_sign_negative() {
            prev.clone()
        } else {
            curr.clone()
        };
    }
    let t = alpha.clamp(0.0, 1.0);
    if t <= 0.0 {
        return prev.clone();
    }
    if t >= 1.0 {
        return curr.clone();
    }

    let mut out = RenderSnapshot::default();
    interpolate_snapshots_into(prev, curr, t, &mut out);
    out
}

fn interpolate_range_rings_into(
    prev: &[RenderRangeRing],
    curr: &[RenderRangeRing],
    t: f32,
    out: &mut Vec<RenderRangeRing>,
) {
    out.clear();
    if prev.len() != curr.len() {
        out.extend_from_slice(curr);
        return;
    }
    out.reserve(curr.len().saturating_sub(out.capacity()));
    for (pr, cr) in prev.iter().zip(curr.iter()) {
        let same_ring = pr.kind == cr.kind
            && pr.dashed == cr.dashed
            && (pr.radius_tiles - cr.radius_tiles).abs() <= 4.0
            && (pr.pos[0] - cr.pos[0]).hypot(pr.pos[1] - cr.pos[1]) < 4.0;
        if same_ring {
            out.push(RenderRangeRing {
                pos: lerp_vec2(pr.pos, cr.pos, t),
                radius_tiles: lerp_f32(pr.radius_tiles, cr.radius_tiles, t),
                alpha: lerp_f32(pr.alpha, cr.alpha, t),
                ..cr.clone()
            });
        } else {
            out.push(cr.clone());
        }
    }
}

fn interpolate_shields_into(
    prev: &[RenderShield],
    curr: &[RenderShield],
    t: f32,
    out: &mut Vec<RenderShield>,
) {
    out.clear();
    out.reserve(curr.len().saturating_sub(out.capacity()));
    let lerp_shield = |ps: &RenderShield, cs: &RenderShield| RenderShield {
        pos: lerp_vec2(ps.pos, cs.pos, t),
        radius: lerp_f32(ps.radius, cs.radius, t),
        strength_frac: lerp_f32(ps.strength_frac, cs.strength_frac, t),
        hit_flash: lerp_f32(ps.hit_flash, cs.hit_flash, t),
        hit_angle: lerp_angle_shortest(ps.hit_angle, cs.hit_angle, t),
        ..cs.clone()
    };

    let prev_sorted = prev.iter().all(|s| s.unit_id.is_some())
        && prev.windows(2).all(|w| w[0].unit_id < w[1].unit_id);
    if prev_sorted {
        for cs in curr {
            if let Some(uid) = cs.unit_id
                && let Ok(idx) = prev.binary_search_by_key(&Some(uid), |s| s.unit_id)
            {
                out.push(lerp_shield(&prev[idx], cs));
            } else {
                out.push(cs.clone());
            }
        }
        return;
    }

    let prev_shields: HashMap<UnitId, &RenderShield> = prev
        .iter()
        .filter_map(|s| s.unit_id.map(|uid| (uid, s)))
        .collect();
    for cs in curr {
        out.push(
            cs.unit_id
                .and_then(|uid| prev_shields.get(&uid).copied())
                .map_or_else(|| cs.clone(), |ps| lerp_shield(ps, cs)),
        );
    }
}

fn interpolate_unit(prev: &RenderUnit, curr: &RenderUnit, t: f32) -> RenderUnit {
    let turrets = curr
        .turrets
        .iter()
        .enumerate()
        .map(|(idx, ct)| {
            prev.turrets.get(idx).map_or_else(
                || ct.clone(),
                |pt| RenderTurret {
                    offset: lerp_vec2(pt.offset, ct.offset, t),
                    angle: lerp_angle_shortest(pt.angle, ct.angle, t),
                    recoil: lerp_f32(pt.recoil, ct.recoil, t),
                    muzzle_flash: lerp_f32(pt.muzzle_flash, ct.muzzle_flash, t),
                    ..ct.clone()
                },
            )
        })
        .collect();

    let trailing_hp_frac = match (prev.trailing_hp_frac, curr.trailing_hp_frac) {
        (Some(p), Some(c)) => Some(lerp_f32(p, c, t)),
        _ => curr.trailing_hp_frac,
    };

    let sockets = curr
        .sockets
        .iter()
        .map(|cs| {
            prev.sockets
                .iter()
                .find(|ps| ps.index == cs.index)
                .map_or_else(
                    || cs.clone(),
                    |ps| RenderSocket {
                        offset: lerp_vec2(ps.offset, cs.offset, t),
                        bearing: lerp_angle_shortest(ps.bearing, cs.bearing, t),
                        completion: if ps.kind == cs.kind {
                            lerp_f32(ps.completion, cs.completion, t)
                        } else {
                            cs.completion
                        },
                        condition: if ps.kind == cs.kind {
                            lerp_f32(ps.condition, cs.condition, t)
                        } else {
                            cs.condition
                        },
                        ..cs.clone()
                    },
                )
        })
        .collect();

    RenderUnit {
        pos: lerp_vec2(prev.pos, curr.pos, t),
        altitude: lerp_f32(prev.altitude, curr.altitude, t),
        heading: lerp_angle_shortest(prev.heading, curr.heading, t),
        hp_frac: lerp_f32(prev.hp_frac, curr.hp_frac, t),
        trailing_hp_frac,
        shield_frac: lerp_f32(prev.shield_frac, curr.shield_frac, t),
        build_frac: lerp_f32(prev.build_frac, curr.build_frac, t),
        speed: lerp_f32(prev.speed, curr.speed, t),
        walk_phase_rad: lerp_angle_shortest(prev.walk_phase_rad, curr.walk_phase_rad, t),
        rotor_angle_rad: lerp_angle_shortest(prev.rotor_angle_rad, curr.rotor_angle_rad, t),
        special_charge_frac: lerp_f32(prev.special_charge_frac, curr.special_charge_frac, t),
        production_progress: lerp_f32(prev.production_progress, curr.production_progress, t),
        bank_angle: lerp_f32(prev.bank_angle, curr.bank_angle, t),
        turrets,
        sockets,
        ..curr.clone()
    }
}
