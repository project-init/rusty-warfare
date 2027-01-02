//! Native cyberpunk dystopian visual palettes, unit/weapon visual prototypes, and HUD tokens.
//!
//! Shared as the single source of truth between `rw-types`, `rw-modding`, `rw-render`,
//! and `rw-client` so terrain, instanced units, neon ordnance, and holographic PC HUD
//! chrome speak one cohesive dark-gunmetal + neon visual language from Line 1.

use serde::{Deserialize, Serialize};

use crate::math::Fixed;

/// Maximum allowed PNG file size on disk for community mod sprites (`8 MiB`).
pub const MAX_MOD_PNG_FILE_BYTES: u64 = 8 * 1024 * 1024;
/// Maximum allowed decoded PNG width or height in pixels for community mod sprites (`2048 px`).
pub const MAX_MOD_PNG_DIM: u32 = 2_048;
/// Maximum allowed decoded PNG RGBA frame buffer size in bytes (`16 MiB`).
pub const MAX_MOD_PNG_DECODED_BYTES: usize = 16 * 1024 * 1024;

/// Packed `8`-bit-per-channel RGBA color (`0xRRGGBBAA`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct Rgba8(pub u32);

impl Rgba8 {
    /// Constructs an opaque `Rgba8` (`alpha = 255`).
    #[must_use]
    pub const fn from_rgb(r: u8, g: u8, b: u8) -> Self {
        Self::from_rgba(r, g, b, 0xFF)
    }

    /// Constructs an `Rgba8` from individual channels.
    #[must_use]
    pub const fn from_rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self(((r as u32) << 24) | ((g as u32) << 16) | ((b as u32) << 8) | (a as u32))
    }

    /// Red channel `[0..=255]`.
    #[must_use]
    pub const fn r(self) -> u8 {
        ((self.0 >> 24) & 0xFF) as u8
    }

    /// Green channel `[0..=255]`.
    #[must_use]
    pub const fn g(self) -> u8 {
        ((self.0 >> 16) & 0xFF) as u8
    }

    /// Blue channel `[0..=255]`.
    #[must_use]
    pub const fn b(self) -> u8 {
        ((self.0 >> 8) & 0xFF) as u8
    }

    /// Alpha channel `[0..=255]`.
    #[must_use]
    pub const fn a(self) -> u8 {
        (self.0 & 0xFF) as u8
    }

    /// Converts to normalized `[r, g, b, a]` floats for GPU shaders and `egui`.
    #[must_use]
    pub fn to_f32_array(self) -> [f32; 4] {
        [
            f32::from(self.r()) / 255.0,
            f32::from(self.g()) / 255.0,
            f32::from(self.b()) / 255.0,
            f32::from(self.a()) / 255.0,
        ]
    }
}

/// Dystopian cyberpunk battlefield biome classification.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum BiomeKind {
    /// Rain-slicked obsidian megastructure plateaus laced with cyan fiber-optic grids.
    #[default]
    NeonRidge,
    /// Irradiated soot-and-ash wasteland with amber hazard beacons.
    AshDesert,
    /// Volcanic industrial foundry split by glowing molten slag channels.
    SlagCaldera,
    /// Chemical runoff marshes glowing with toxic acid-green mist.
    AcidWetlands,
    /// Midnight oil-dark ocean archipelago with magenta-lit naval arcologies.
    DarkArchipelago,
    /// Elevated smog-choked mining ridges with corrosive yellow-amber warning lights.
    ToxicHighlands,
}

/// Cohesive color palette defining a cyberpunk battlefield biome.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BiomePalette {
    /// Target biome identifier.
    pub biome: BiomeKind,
    /// Primary ground surface color (dark obsidian / slate / wet ferro-concrete).
    pub surface_base: Rgba8,
    /// Secondary ground relief / megastructure deck trim.
    pub surface_alt: Rgba8,
    /// Subtle tactical grid and circuit-line accent.
    pub grid_line: Rgba8,
    /// Environmental hazard / warning stripe emissive color.
    pub hazard_accent: Rgba8,
    /// Atmospheric neon rim / bloom bounce color.
    pub ambient_glow: Rgba8,
    /// Fog-of-war shroud tint.
    pub fog_tint: Rgba8,
    /// Water, oil, acid, or molten slag liquid color.
    pub liquid_tint: Rgba8,
}

impl BiomeKind {
    /// Returns the canonical cyberpunk dystopian palette for this biome.
    #[must_use]
    pub const fn palette(self) -> BiomePalette {
        match self {
            Self::NeonRidge => BiomePalette {
                biome: self,
                surface_base: Rgba8::from_rgb(0x0D, 0x11, 0x1A),
                surface_alt: Rgba8::from_rgb(0x18, 0x20, 0x30),
                grid_line: Rgba8::from_rgba(0x00, 0xE5, 0xFF, 0x38),
                hazard_accent: Rgba8::from_rgb(0xFF, 0x2E, 0x97),
                ambient_glow: Rgba8::from_rgba(0x00, 0xF0, 0xFF, 0x66),
                fog_tint: Rgba8::from_rgba(0x05, 0x07, 0x0D, 0xD8),
                liquid_tint: Rgba8::from_rgb(0x08, 0x24, 0x38),
            },
            Self::AshDesert => BiomePalette {
                biome: self,
                surface_base: Rgba8::from_rgb(0x1B, 0x19, 0x1C),
                surface_alt: Rgba8::from_rgb(0x2B, 0x26, 0x29),
                grid_line: Rgba8::from_rgba(0xFF, 0xA6, 0x00, 0x33),
                hazard_accent: Rgba8::from_rgb(0xFF, 0x9E, 0x1B),
                ambient_glow: Rgba8::from_rgba(0xFF, 0x7A, 0x1A, 0x55),
                fog_tint: Rgba8::from_rgba(0x0E, 0x0C, 0x0E, 0xD8),
                liquid_tint: Rgba8::from_rgb(0x24, 0x1E, 0x1B),
            },
            Self::SlagCaldera => BiomePalette {
                biome: self,
                surface_base: Rgba8::from_rgb(0x14, 0x10, 0x14),
                surface_alt: Rgba8::from_rgb(0x25, 0x1C, 0x20),
                grid_line: Rgba8::from_rgba(0xFF, 0x55, 0x00, 0x3C),
                hazard_accent: Rgba8::from_rgb(0xFF, 0x45, 0x00),
                ambient_glow: Rgba8::from_rgba(0xFF, 0x6A, 0x00, 0x77),
                fog_tint: Rgba8::from_rgba(0x0C, 0x06, 0x08, 0xDC),
                liquid_tint: Rgba8::from_rgb(0xFF, 0x5E, 0x0E),
            },
            Self::AcidWetlands => BiomePalette {
                biome: self,
                surface_base: Rgba8::from_rgb(0x0E, 0x17, 0x14),
                surface_alt: Rgba8::from_rgb(0x18, 0x26, 0x20),
                grid_line: Rgba8::from_rgba(0x7C, 0xFF, 0x00, 0x36),
                hazard_accent: Rgba8::from_rgb(0x9E, 0xFF, 0x00),
                ambient_glow: Rgba8::from_rgba(0x52, 0xFF, 0x47, 0x5E),
                fog_tint: Rgba8::from_rgba(0x06, 0x0D, 0x09, 0xDA),
                liquid_tint: Rgba8::from_rgb(0x3B, 0x8F, 0x1E),
            },
            Self::DarkArchipelago => BiomePalette {
                biome: self,
                surface_base: Rgba8::from_rgb(0x12, 0x16, 0x22),
                surface_alt: Rgba8::from_rgb(0x1E, 0x25, 0x38),
                grid_line: Rgba8::from_rgba(0xE0, 0x3E, 0xFF, 0x33),
                hazard_accent: Rgba8::from_rgb(0x00, 0xE5, 0xFF),
                ambient_glow: Rgba8::from_rgba(0xB8, 0x33, 0xFF, 0x5C),
                fog_tint: Rgba8::from_rgba(0x04, 0x08, 0x14, 0xDC),
                liquid_tint: Rgba8::from_rgb(0x06, 0x18, 0x2E),
            },
            Self::ToxicHighlands => BiomePalette {
                biome: self,
                surface_base: Rgba8::from_rgb(0x17, 0x18, 0x13),
                surface_alt: Rgba8::from_rgb(0x26, 0x28, 0x1E),
                grid_line: Rgba8::from_rgba(0xE6, 0xFF, 0x00, 0x34),
                hazard_accent: Rgba8::from_rgb(0xF5, 0xD3, 0x00),
                ambient_glow: Rgba8::from_rgba(0xC8, 0xFF, 0x2E, 0x54),
                fog_tint: Rgba8::from_rgba(0x0B, 0x0D, 0x07, 0xDA),
                liquid_tint: Rgba8::from_rgb(0x57, 0x6E, 0x14),
            },
        }
    }
}

/// High-readability geometric unit silhouette baked into the instanced sprite/mesh atlas.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum ChassisSilhouette {
    /// Heavy tracked armored hull.
    TrackedHull,
    /// Light wheeled recon or rocket platform.
    WheeledChassis,
    /// Armored skirted hovercraft.
    HoverSkirt,
    /// Bipedal or quadrupedal cyberpunk combat walker.
    WalkerMech,
    /// Twin-duct VTOL gunship.
    GunshipRotor,
    /// Swept-wing stealth interceptor or bomber.
    StealthJet,
    /// Angular stealth naval surface hull.
    NavalDestroyer,
    /// Sleek underwater submersible hull.
    Submersible,
    /// Hexagonal fortified turret or bunker.
    HexBastion,
    /// Tall industrial spire / fabricator / radar tower.
    SpireTower,
    /// Hardened strategic missile launch silo.
    OrbitalSilo,
    /// Colossal multi-turret experimental titan.
    ExperimentalTitan,
    /// Broad twin-tread hull with heavy armor.
    HeavyTrackedHull,
}

/// Visual engine wake or thruster trail emitted by a moving unit.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum TrailStyle {
    /// Static building or unpowered unit.
    #[default]
    None,
    /// Low-profile cyan ionized water/ground wake.
    IonWake,
    /// Hot plasma thruster plume.
    PlasmaExhaust,
    /// Pulsing neon ring beneath hover skirts.
    HoverPulse,
    /// Crisp high-altitude cyan contrail.
    ContrailCyan,
    /// Heavy bomber amber contrail.
    ContrailAmber,
    /// Industrial slag sparks from heavy treads/walkers.
    SlagSpark,
}

/// High-contrast strategic-zoom NATO/cyberpunk icon glyph rendered when zoomed out.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum StrategicIcon {
    /// Light scout / infantry / recon.
    Infantry,
    /// Main battle tank / armor.
    Tank,
    /// Long-range indirect artillery.
    Artillery,
    /// Dedicated anti-air mobile or static platform.
    AntiAir,
    /// Air superiority fighter / gunship.
    AirFighter,
    /// Strategic bomber / heavy air.
    AirBomber,
    /// Surface warship.
    NavalSurface,
    /// Submarine.
    Submarine,
    /// Engineer / constructor unit.
    Builder,
    /// Unit production factory.
    Factory,
    /// Credit extractor / power node.
    Resource,
    /// Turret / defensive bastion.
    Defense,
    /// Nuclear or anti-nuke strategic facility.
    Nuclear,
    /// Tier-4 experimental super-unit.
    Experimental,
}

/// Visual prototype attached to every baked unit type.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct UnitVisualProto {
    /// Base geometric silhouette.
    pub silhouette: ChassisSilhouette,
    /// Dark gunmetal/obsidian primary armor tone.
    pub primary_gunmetal: Rgba8,
    /// Secondary armor plate tone.
    pub secondary_plate: Rgba8,
    /// Default neon trim accent (modulated by team color at render time).
    pub neon_accent: Rgba8,
    /// Emissive bloom multiplier (`Fixed::ONE` = nominal neon intensity).
    pub emissive_intensity: Fixed,
    /// Engine wake / exhaust style.
    pub trail_style: TrailStyle,
    /// Icon rendered in strategic zoom and minimap overlays.
    pub strategic_icon: StrategicIcon,
    /// Authored scale hint retained for mods. The atlas renderer fits art to the
    /// unit radius or building footprint and does not multiply it by this value.
    pub scale: Fixed,
    /// Optional relative path to a custom mod PNG hull sprite (e.g. `assets/rail_striker.png`).
    #[serde(default)]
    pub sprite: Option<String>,
}

/// Cyberpunk ordnance rendering style.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum WeaponVisualStyle {
    /// High-velocity glowing kinetic tracer.
    KineticTracer,
    /// Piercing cyan-white electromagnetic railgun streak.
    RailgunSlug,
    /// Superheated plasma bolt with halo.
    PlasmaBolt,
    /// Continuous coherent laser beam.
    LaserBeam,
    /// Crackling cyan-violet ion lightning arc.
    IonArc,
    /// Guided missile with smoking neon tail.
    MissilePlume,
    /// High-arcing incandescent artillery shell.
    ArtilleryShell,
    /// Blinding thermonuclear warhead with shockwave ring.
    ThermonuclearWarhead,
    /// Airburst flak detonation cluster.
    FlakBurst,
}

/// Visual prototype attached to every baked weapon type.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct WeaponVisualProto {
    /// Projectile / beam shader style.
    pub style: WeaponVisualStyle,
    /// Outer neon bloom glow color.
    pub neon_glow: Rgba8,
    /// High-luminance inner core color.
    pub core_color: Rgba8,
    /// Muzzle flash bloom tint.
    pub muzzle_flash: Rgba8,
    /// Expanding impact shockwave ring color.
    pub impact_ring: Rgba8,
    /// Visual trail width in world units.
    pub trail_width: Fixed,
    /// Emissive HDR intensity multiplier.
    pub emissive_intensity: Fixed,
    /// Optional relative path to a custom mod weapon firing SFX asset (e.g. `assets/rail_fire.wav`).
    #[serde(default)]
    pub sfx: Option<String>,
}

/// Holographic cyberpunk PC HUD palette tokens shared by `rw-render` and `rw-client`.
///
/// Surface, border, and scanline tokens (`panel_bg`, `panel_bg_elevated`, `border_dim`,
/// `border_active`, `scanline_overlay`) form the canonical HUD chrome contract consumed by
/// client styling passes alongside the live tactical accents and team palette.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HudThemeTokens {
    /// Translucent obsidian panel background.
    pub panel_bg: Rgba8,
    /// Elevated slate HUD header/card surface.
    pub panel_bg_elevated: Rgba8,
    /// Dim gunmetal chamfered border.
    pub border_dim: Rgba8,
    /// Active neon cyan frame highlight.
    pub border_active: Rgba8,
    /// Subtle CRT/holographic scanline tint.
    pub scanline_overlay: Rgba8,
    /// High-contrast cool-white primary HUD typography.
    pub text_primary: Rgba8,
    /// Muted steel-blue secondary labels.
    pub text_muted: Rgba8,
    /// Signature neon cyan accent.
    pub accent_cyan: Rgba8,
    /// Signature neon magenta accent.
    pub accent_magenta: Rgba8,
    /// Industrial warning amber accent.
    pub accent_amber: Rgba8,
    /// Toxic acid-green accent.
    pub accent_acid: Rgba8,
    /// Critical danger / nuclear launch alert red.
    pub alert_danger: Rgba8,
    /// Minimap background obsidian tone.
    pub minimap_bg: Rgba8,
    /// Box-selection translucent cyan fill.
    pub selection_box_fill: Rgba8,
    /// Box-selection crisp neon stroke.
    pub selection_box_stroke: Rgba8,
    /// Healthy unit bar (`> 60%`).
    pub health_high: Rgba8,
    /// Damaged unit bar (`25%..=60%`).
    pub health_mid: Rgba8,
    /// Critical unit bar (`< 25%`).
    pub health_low: Rgba8,
    /// Energy shield overlay bar.
    pub shield_cyan: Rgba8,
    /// Power / resource bar amber.
    pub energy_amber: Rgba8,
    /// High-contrast `10`-slot neon team palette (colorblind-differentiated luminance/hue,
    /// covering up to `10`-player maps without modulo color collisions).
    pub team_palette: [Rgba8; 10],
}

impl HudThemeTokens {
    /// Resolves a team color from [`Self::team_palette`] using `color_index`, wrapping
    /// deterministically across all `10` distinct slots.
    #[must_use]
    pub const fn team_color(&self, color_index: u8) -> Rgba8 {
        self.team_palette[(color_index as usize) % self.team_palette.len()]
    }
}

/// Canonical cyberpunk dystopian HUD token set.
pub const CYBERPUNK_HUD: HudThemeTokens = HudThemeTokens {
    panel_bg: Rgba8::from_rgba(0x0A, 0x0E, 0x17, 0xE6),
    panel_bg_elevated: Rgba8::from_rgba(0x13, 0x1B, 0x2B, 0xF0),
    border_dim: Rgba8::from_rgba(0x2A, 0x3C, 0x58, 0xCC),
    border_active: Rgba8::from_rgb(0x00, 0xE5, 0xFF),
    scanline_overlay: Rgba8::from_rgba(0x00, 0xF0, 0xFF, 0x10),
    text_primary: Rgba8::from_rgb(0xE6, 0xF2, 0xFF),
    text_muted: Rgba8::from_rgb(0x7C, 0x94, 0xB2),
    accent_cyan: Rgba8::from_rgb(0x00, 0xE5, 0xFF),
    accent_magenta: Rgba8::from_rgb(0xFF, 0x2E, 0x97),
    accent_amber: Rgba8::from_rgb(0xFF, 0xB0, 0x00),
    accent_acid: Rgba8::from_rgb(0x9E, 0xFF, 0x00),
    alert_danger: Rgba8::from_rgb(0xFF, 0x2A, 0x4B),
    minimap_bg: Rgba8::from_rgb(0x06, 0x09, 0x10),
    selection_box_fill: Rgba8::from_rgba(0x00, 0xE5, 0xFF, 0x28),
    selection_box_stroke: Rgba8::from_rgba(0x00, 0xF0, 0xFF, 0xE0),
    health_high: Rgba8::from_rgb(0x36, 0xFF, 0x9C),
    health_mid: Rgba8::from_rgb(0xFF, 0xC4, 0x00),
    health_low: Rgba8::from_rgb(0xFF, 0x2A, 0x4B),
    shield_cyan: Rgba8::from_rgb(0x38, 0xD9, 0xFF),
    energy_amber: Rgba8::from_rgb(0xFF, 0xA6, 0x00),
    team_palette: [
        Rgba8::from_rgb(0x00, 0xE5, 0xFF), // 0: Neon Cyan
        Rgba8::from_rgb(0xFF, 0x2E, 0x97), // 1: Hot Magenta
        Rgba8::from_rgb(0xFF, 0xB0, 0x00), // 2: Industrial Amber
        Rgba8::from_rgb(0x9E, 0xFF, 0x00), // 3: Acid Lime
        Rgba8::from_rgb(0xB8, 0x4D, 0xFF), // 4: Ultraviolet
        Rgba8::from_rgb(0xFF, 0x55, 0x2E), // 5: Slag Orange
        Rgba8::from_rgb(0x2E, 0xFF, 0xC3), // 6: Cyber Mint
        Rgba8::from_rgb(0xF5, 0xF7, 0xFF), // 7: Chrome White
        Rgba8::from_rgb(0x3A, 0x82, 0xFF), // 8: Electric Cobalt
        Rgba8::from_rgb(0x00, 0xC8, 0x53), // 9: Neon Emerald
    ],
};
