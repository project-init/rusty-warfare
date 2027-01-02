//! Canonical desktop PC keybind & mouse control configuration.
//!
//! Defaults to classic desktop RTS PC shortcuts (documented in `docs/CONTROLS.md`)
//! while allowing full runtime
//! customization, clearing to unbound, overlap conflict warnings, live command-card slot badges
//! (`Z..L`), and the in-game `F1` Keybinds Overlay.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// GUI-independent keyboard key code mapped 1-to-1 with `egui::Key` (plus distinct Numpad codes).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum KeyCode {
    /// Letter `A`.
    A,
    /// Letter `B`.
    B,
    /// Letter `C`.
    C,
    /// Letter `D`.
    D,
    /// Letter `E`.
    E,
    /// Letter `F`.
    F,
    /// Letter `G`.
    G,
    /// Letter `H`.
    H,
    /// Letter `I`.
    I,
    /// Letter `J`.
    J,
    /// Letter `K`.
    K,
    /// Letter `L`.
    L,
    /// Letter `M`.
    M,
    /// Letter `N`.
    N,
    /// Letter `O`.
    O,
    /// Letter `P`.
    P,
    /// Letter `Q`.
    Q,
    /// Letter `R`.
    R,
    /// Letter `S`.
    S,
    /// Letter `T`.
    T,
    /// Letter `U`.
    U,
    /// Letter `V`.
    V,
    /// Letter `W`.
    W,
    /// Letter `X`.
    X,
    /// Letter `Y`.
    Y,
    /// Letter `Z`.
    Z,
    /// Top-row digit `0`.
    Num0,
    /// Top-row digit `1`.
    Num1,
    /// Top-row digit `2`.
    Num2,
    /// Top-row digit `3`.
    Num3,
    /// Top-row digit `4`.
    Num4,
    /// Top-row digit `5`.
    Num5,
    /// Top-row digit `6`.
    Num6,
    /// Top-row digit `7`.
    Num7,
    /// Top-row digit `8`.
    Num8,
    /// Top-row digit `9`.
    Num9,
    /// Numpad digit `0`.
    Numpad0,
    /// Numpad digit `1`.
    Numpad1,
    /// Numpad digit `2` (RW secondary camera pan South).
    Numpad2,
    /// Numpad digit `3`.
    Numpad3,
    /// Numpad digit `4` (RW secondary camera pan West).
    Numpad4,
    /// Numpad digit `5`.
    Numpad5,
    /// Numpad digit `6` (RW secondary camera pan East).
    Numpad6,
    /// Numpad digit `7`.
    Numpad7,
    /// Numpad digit `8` (RW secondary camera pan North).
    Numpad8,
    /// Numpad digit `9`.
    Numpad9,
    /// Numpad `+` (RW secondary game speed up).
    NumpadAdd,
    /// Numpad `-` (RW secondary game speed down).
    NumpadSubtract,
    /// Function key `F1`.
    F1,
    /// Function key `F2`.
    F2,
    /// Function key `F3`.
    F3,
    /// Function key `F4`.
    F4,
    /// Function key `F5`.
    F5,
    /// Function key `F6`.
    F6,
    /// Function key `F7`.
    F7,
    /// Function key `F8`.
    F8,
    /// Function key `F9`.
    F9,
    /// Function key `F10`.
    F10,
    /// Function key `F11`.
    F11,
    /// Function key `F12`.
    F12,
    /// `ArrowUp`.
    ArrowUp,
    /// `ArrowDown`.
    ArrowDown,
    /// `ArrowLeft`.
    ArrowLeft,
    /// `ArrowRight`.
    ArrowRight,
    /// `Spacebar`.
    Space,
    /// `Enter` / Return.
    Enter,
    /// `Escape`.
    Escape,
    /// `Tab`.
    Tab,
    /// `Backspace`.
    Backspace,
    /// `Delete`.
    Delete,
    /// `Pause` / Break.
    Pause,
    /// `PageUp`.
    PageUp,
    /// `PageDown`.
    PageDown,
    /// `Home`.
    Home,
    /// `+` (Plus).
    Plus,
    /// `=` (Equals, unshifted Plus key on US ANSI keyboards).
    Equals,
    /// `-` (Minus).
    Minus,
    /// `.` (Period).
    Period,
    /// `[` (Open bracket).
    OpenBracket,
    /// `]` (Close bracket).
    CloseBracket,
}

impl KeyCode {
    /// Complete ordered list of all supported [`KeyCode`] variants.
    pub const ALL: [Self; 80] = [
        Self::A,
        Self::B,
        Self::C,
        Self::D,
        Self::E,
        Self::F,
        Self::G,
        Self::H,
        Self::I,
        Self::J,
        Self::K,
        Self::L,
        Self::M,
        Self::N,
        Self::O,
        Self::P,
        Self::Q,
        Self::R,
        Self::S,
        Self::T,
        Self::U,
        Self::V,
        Self::W,
        Self::X,
        Self::Y,
        Self::Z,
        Self::Num0,
        Self::Num1,
        Self::Num2,
        Self::Num3,
        Self::Num4,
        Self::Num5,
        Self::Num6,
        Self::Num7,
        Self::Num8,
        Self::Num9,
        Self::Numpad0,
        Self::Numpad1,
        Self::Numpad2,
        Self::Numpad3,
        Self::Numpad4,
        Self::Numpad5,
        Self::Numpad6,
        Self::Numpad7,
        Self::Numpad8,
        Self::Numpad9,
        Self::NumpadAdd,
        Self::NumpadSubtract,
        Self::F1,
        Self::F2,
        Self::F3,
        Self::F4,
        Self::F5,
        Self::F6,
        Self::F7,
        Self::F8,
        Self::F9,
        Self::F10,
        Self::F11,
        Self::F12,
        Self::ArrowUp,
        Self::ArrowDown,
        Self::ArrowLeft,
        Self::ArrowRight,
        Self::Space,
        Self::Enter,
        Self::Escape,
        Self::Tab,
        Self::Backspace,
        Self::Delete,
        Self::Pause,
        Self::PageUp,
        Self::PageDown,
        Self::Home,
        Self::Plus,
        Self::Equals,
        Self::Minus,
        Self::Period,
        Self::OpenBracket,
        Self::CloseBracket,
    ];

    /// Returns `true` if this key is a numeric keypad (`Numpad*`) key.
    #[must_use]
    pub const fn is_numpad(self) -> bool {
        matches!(
            self,
            Self::Numpad0
                | Self::Numpad1
                | Self::Numpad2
                | Self::Numpad3
                | Self::Numpad4
                | Self::Numpad5
                | Self::Numpad6
                | Self::Numpad7
                | Self::Numpad8
                | Self::Numpad9
                | Self::NumpadAdd
                | Self::NumpadSubtract
        )
    }

    /// Returns `true` if this key is a numeric keypad digit (`Numpad0..=Numpad9`).
    #[must_use]
    pub const fn is_numpad_digit(self) -> bool {
        matches!(
            self,
            Self::Numpad0
                | Self::Numpad1
                | Self::Numpad2
                | Self::Numpad3
                | Self::Numpad4
                | Self::Numpad5
                | Self::Numpad6
                | Self::Numpad7
                | Self::Numpad8
                | Self::Numpad9
        )
    }

    /// Returns the human-readable short key label for HUD badges and tooltips.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::C => "C",
            Self::D => "D",
            Self::E => "E",
            Self::F => "F",
            Self::G => "G",
            Self::H => "H",
            Self::I => "I",
            Self::J => "J",
            Self::K => "K",
            Self::L => "L",
            Self::M => "M",
            Self::N => "N",
            Self::O => "O",
            Self::P => "P",
            Self::Q => "Q",
            Self::R => "R",
            Self::S => "S",
            Self::T => "T",
            Self::U => "U",
            Self::V => "V",
            Self::W => "W",
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
            Self::Num0 => "0",
            Self::Num1 => "1",
            Self::Num2 => "2",
            Self::Num3 => "3",
            Self::Num4 => "4",
            Self::Num5 => "5",
            Self::Num6 => "6",
            Self::Num7 => "7",
            Self::Num8 => "8",
            Self::Num9 => "9",
            Self::Numpad0 => "Num0",
            Self::Numpad1 => "Num1",
            Self::Numpad2 => "Num2",
            Self::Numpad3 => "Num3",
            Self::Numpad4 => "Num4",
            Self::Numpad5 => "Num5",
            Self::Numpad6 => "Num6",
            Self::Numpad7 => "Num7",
            Self::Numpad8 => "Num8",
            Self::Numpad9 => "Num9",
            Self::NumpadAdd => "Num+",
            Self::NumpadSubtract => "Num-",
            Self::F1 => "F1",
            Self::F2 => "F2",
            Self::F3 => "F3",
            Self::F4 => "F4",
            Self::F5 => "F5",
            Self::F6 => "F6",
            Self::F7 => "F7",
            Self::F8 => "F8",
            Self::F9 => "F9",
            Self::F10 => "F10",
            Self::F11 => "F11",
            Self::F12 => "F12",
            Self::ArrowUp => "Up",
            Self::ArrowDown => "Down",
            Self::ArrowLeft => "Left",
            Self::ArrowRight => "Right",
            Self::Space => "Space",
            Self::Enter => "Enter",
            Self::Escape => "Esc",
            Self::Tab => "Tab",
            Self::Backspace => "Backspace",
            Self::Delete => "Del",
            Self::Pause => "Pause",
            Self::PageUp => "PgUp",
            Self::PageDown => "PgDn",
            Self::Home => "Home",
            Self::Plus => "+",
            Self::Equals => "=",
            Self::Minus => "-",
            Self::Period => ".",
            Self::OpenBracket => "[",
            Self::CloseBracket => "]",
        }
    }

    /// Converts this GUI-independent key into an [`egui::Key`].
    #[must_use]
    pub const fn to_egui_key(self) -> egui::Key {
        match self {
            Self::A => egui::Key::A,
            Self::B => egui::Key::B,
            Self::C => egui::Key::C,
            Self::D => egui::Key::D,
            Self::E => egui::Key::E,
            Self::F => egui::Key::F,
            Self::G => egui::Key::G,
            Self::H => egui::Key::H,
            Self::I => egui::Key::I,
            Self::J => egui::Key::J,
            Self::K => egui::Key::K,
            Self::L => egui::Key::L,
            Self::M => egui::Key::M,
            Self::N => egui::Key::N,
            Self::O => egui::Key::O,
            Self::P => egui::Key::P,
            Self::Q => egui::Key::Q,
            Self::R => egui::Key::R,
            Self::S => egui::Key::S,
            Self::T => egui::Key::T,
            Self::U => egui::Key::U,
            Self::V => egui::Key::V,
            Self::W => egui::Key::W,
            Self::X => egui::Key::X,
            Self::Y => egui::Key::Y,
            Self::Z => egui::Key::Z,
            Self::Num0 | Self::Numpad0 => egui::Key::Num0,
            Self::Num1 | Self::Numpad1 => egui::Key::Num1,
            Self::Num2 | Self::Numpad2 => egui::Key::Num2,
            Self::Num3 | Self::Numpad3 => egui::Key::Num3,
            Self::Num4 | Self::Numpad4 => egui::Key::Num4,
            Self::Num5 | Self::Numpad5 => egui::Key::Num5,
            Self::Num6 | Self::Numpad6 => egui::Key::Num6,
            Self::Num7 | Self::Numpad7 => egui::Key::Num7,
            Self::Num8 | Self::Numpad8 => egui::Key::Num8,
            Self::Num9 | Self::Numpad9 => egui::Key::Num9,
            Self::F1 => egui::Key::F1,
            Self::F2 => egui::Key::F2,
            Self::F3 => egui::Key::F3,
            Self::F4 => egui::Key::F4,
            Self::F5 => egui::Key::F5,
            Self::F6 => egui::Key::F6,
            Self::F7 => egui::Key::F7,
            Self::F8 => egui::Key::F8,
            Self::F9 => egui::Key::F9,
            Self::F10 => egui::Key::F10,
            Self::F11 => egui::Key::F11,
            Self::F12 => egui::Key::F12,
            Self::ArrowUp => egui::Key::ArrowUp,
            Self::ArrowDown => egui::Key::ArrowDown,
            Self::ArrowLeft => egui::Key::ArrowLeft,
            Self::ArrowRight => egui::Key::ArrowRight,
            Self::Space => egui::Key::Space,
            Self::Enter => egui::Key::Enter,
            Self::Escape => egui::Key::Escape,
            Self::Tab => egui::Key::Tab,
            Self::Backspace => egui::Key::Backspace,
            Self::Delete => egui::Key::Delete,
            Self::Pause => egui::Key::Pause,
            Self::PageUp => egui::Key::PageUp,
            Self::PageDown => egui::Key::PageDown,
            Self::Home => egui::Key::Home,
            Self::Plus | Self::NumpadAdd => egui::Key::Plus,
            Self::Equals => egui::Key::Equals,
            Self::Minus | Self::NumpadSubtract => egui::Key::Minus,
            Self::Period => egui::Key::Period,
            Self::OpenBracket => egui::Key::OpenBracket,
            Self::CloseBracket => egui::Key::CloseBracket,
        }
    }

    /// Returns the top-row digit slot `0..=9` if this key is `Num0..=Num9` (excludes Numpad digits).
    #[must_use]
    pub const fn digit_slot(self) -> Option<usize> {
        match self {
            Self::Num0 => Some(0),
            Self::Num1 => Some(1),
            Self::Num2 => Some(2),
            Self::Num3 => Some(3),
            Self::Num4 => Some(4),
            Self::Num5 => Some(5),
            Self::Num6 => Some(6),
            Self::Num7 => Some(7),
            Self::Num8 => Some(8),
            Self::Num9 => Some(9),
            _ => None,
        }
    }

    /// Converts a digit slot `0..=9` to its [`KeyCode`].
    #[must_use]
    pub const fn from_digit_slot(slot: usize) -> Option<Self> {
        match slot {
            0 => Some(Self::Num0),
            1 => Some(Self::Num1),
            2 => Some(Self::Num2),
            3 => Some(Self::Num3),
            4 => Some(Self::Num4),
            5 => Some(Self::Num5),
            6 => Some(Self::Num6),
            7 => Some(Self::Num7),
            8 => Some(Self::Num8),
            9 => Some(Self::Num9),
            _ => None,
        }
    }
}

/// Modifier key bit-state for a [`KeyChord`].
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub struct KeyModifiers {
    /// Control key required.
    pub ctrl: bool,
    /// Shift key required.
    pub shift: bool,
    /// Alt key required.
    pub alt: bool,
}

impl KeyModifiers {
    /// No modifiers required.
    pub const NONE: Self = Self {
        ctrl: false,
        shift: false,
        alt: false,
    };
    /// `Ctrl` required.
    pub const CTRL: Self = Self {
        ctrl: true,
        shift: false,
        alt: false,
    };
    /// `Shift` required.
    pub const SHIFT: Self = Self {
        ctrl: false,
        shift: true,
        alt: false,
    };
    /// `Alt` required.
    pub const ALT: Self = Self {
        ctrl: false,
        shift: false,
        alt: true,
    };
    /// `Ctrl+Shift` required.
    pub const CTRL_SHIFT: Self = Self {
        ctrl: true,
        shift: true,
        alt: false,
    };
    /// `Ctrl+Alt` required.
    pub const CTRL_ALT: Self = Self {
        ctrl: true,
        shift: false,
        alt: true,
    };
    /// `Ctrl+Shift+Alt` required.
    pub const CTRL_SHIFT_ALT: Self = Self {
        ctrl: true,
        shift: true,
        alt: true,
    };

    /// Converts `egui::Modifiers` into [`KeyModifiers`].
    #[must_use]
    pub const fn from_egui(m: egui::Modifiers) -> Self {
        Self {
            ctrl: m.ctrl,
            shift: m.shift,
            alt: m.alt,
        }
    }
}

/// A single keyboard chord (`KeyCode` + required [`KeyModifiers`]).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct KeyChord {
    /// Base key.
    pub key: KeyCode,
    /// Exact modifiers required to trigger this binding.
    pub modifiers: KeyModifiers,
}

fn pressed_once(input: &egui::InputState, key: egui::Key) -> bool {
    input.events.iter().any(|event| {
        matches!(event,
        egui::Event::Key { key: pressed, pressed: true, repeat: false, .. } if *pressed == key)
    })
}

impl KeyChord {
    fn canonical(mut self) -> Self {
        if self.key == KeyCode::Plus && !self.modifiers.ctrl && !self.modifiers.alt {
            self.modifiers.shift = false;
        }
        self
    }

    /// Creates a chord with explicit modifiers.
    #[must_use]
    pub const fn new(key: KeyCode, modifiers: KeyModifiers) -> Self {
        Self { key, modifiers }
    }

    /// Creates an unmodified key chord.
    #[must_use]
    pub const fn plain(key: KeyCode) -> Self {
        Self::new(key, KeyModifiers::NONE)
    }

    /// Creates a `Ctrl+<key>` chord.
    #[must_use]
    pub const fn ctrl(key: KeyCode) -> Self {
        Self::new(key, KeyModifiers::CTRL)
    }

    /// Creates a `Shift+<key>` chord.
    #[must_use]
    pub const fn shift(key: KeyCode) -> Self {
        Self::new(key, KeyModifiers::SHIFT)
    }

    /// Creates an `Alt+<key>` chord.
    #[must_use]
    pub const fn alt(key: KeyCode) -> Self {
        Self::new(key, KeyModifiers::ALT)
    }

    /// Creates a `Ctrl+Shift+<key>` chord.
    #[must_use]
    pub const fn ctrl_shift(key: KeyCode) -> Self {
        Self::new(key, KeyModifiers::CTRL_SHIFT)
    }

    /// Creates a `Ctrl+Alt+<key>` chord.
    #[must_use]
    pub const fn ctrl_alt(key: KeyCode) -> Self {
        Self::new(key, KeyModifiers::CTRL_ALT)
    }

    /// Creates a `Ctrl+Shift+Alt+<key>` chord.
    #[must_use]
    pub const fn ctrl_shift_alt(key: KeyCode) -> Self {
        Self::new(key, KeyModifiers::CTRL_SHIFT_ALT)
    }

    /// Formats the chord for HUD labels, command card badges, and the `F1` overlay.
    #[must_use]
    pub fn display_label(self) -> String {
        let mut parts = Vec::with_capacity(4);
        if self.modifiers.ctrl {
            parts.push("Ctrl");
        }
        if self.modifiers.shift {
            parts.push("Shift");
        }
        if self.modifiers.alt {
            parts.push("Alt");
        }
        parts.push(self.key.label());
        parts.join("+")
    }

    /// Returns `true` when `key` + `mods` exactly match this chord (allowing Shift on `+` where
    /// keyboards emit Shift+Plus on US layouts).
    #[must_use]
    pub const fn matches(self, key: KeyCode, mods: KeyModifiers) -> bool {
        if self.key as u16 != key as u16 {
            return false;
        }
        if matches!(self.key, KeyCode::Plus) && !self.modifiers.ctrl && !self.modifiers.alt {
            return !mods.ctrl && !mods.alt;
        }
        self.modifiers.ctrl == mods.ctrl
            && self.modifiers.shift == mods.shift
            && self.modifiers.alt == mods.alt
    }

    /// Evaluates whether this chord was pressed on the current `egui` frame.
    #[must_use]
    pub fn pressed_in_egui(self, input: &egui::InputState) -> bool {
        // `egui::Key` cannot distinguish Numpad keys (`Numpad0..9`, `NumpadAdd`, `NumpadSubtract`)
        // from top-row keys without physical `NumpadInputState` (`P2CU-054`).
        if self.key.is_numpad() {
            return false;
        }
        if !pressed_once(input, self.key.to_egui_key()) {
            return false;
        }
        let mods = KeyModifiers::from_egui(input.modifiers);
        self.matches(self.key, mods)
    }

    /// Evaluates whether this chord was pressed on the current `egui` frame, honoring physical
    /// [`crate::app::NumpadInputState`] (`P2CU-054`).
    #[must_use]
    pub fn pressed_in_egui_with_numpad(
        self,
        input: &egui::InputState,
        numpad: &crate::app::NumpadInputState,
    ) -> bool {
        if !KeybindConfig::is_code_pressed_in_egui(self.key, input, numpad) {
            return false;
        }
        let mods = KeyModifiers::from_egui(input.modifiers);
        self.matches(self.key, mods)
    }

    /// Evaluates whether this chord's key is currently held down in `egui`, honoring physical
    /// [`crate::app::NumpadInputState`] so `Numpad8/2/4/6` smoothly pan camera under `RwArrows`.
    #[must_use]
    pub fn down_in_egui_with_numpad(
        self,
        input: &egui::InputState,
        numpad: &crate::app::NumpadInputState,
    ) -> bool {
        if !KeybindConfig::is_code_down_in_egui(self.key, input, numpad) {
            return false;
        }
        let mods = KeyModifiers::from_egui(input.modifiers);
        if self.modifiers == KeyModifiers::NONE {
            return !mods.ctrl && !mods.alt;
        }
        self.matches(self.key, mods)
    }
}

/// Logical category grouping for the `F1` Keybinds Overlay and Settings editor.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum KeybindCategory {
    /// Camera panning, Strategic Zoom, and map jumping.
    Camera,
    /// Unit selection, idle builders, economy/production cyclers, and domain filters.
    Selection,
    /// Command-card slot hotkeys (`Z..L`), tactical orders, combat modes, builder & transport commands.
    UnitOrders,
    /// Pause, game speed, pings, chat, quick-save, audio, UI hide, screenshots, and overlays.
    System,
}

impl KeybindCategory {
    /// Human-readable section heading for the `F1` overlay and Settings table.
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::Camera => "CAMERA & NAVIGATION",
            Self::Selection => "SELECTION & ECONOMY CYCLERS",
            Self::UnitOrders => "TACTICAL ORDERS & COMMAND SLOTS",
            Self::System => "MATCH, COMMS & SYSTEM",
        }
    }

    /// All categories in canonical display order.
    pub const ALL: [Self; 4] = [
        Self::Camera,
        Self::Selection,
        Self::UnitOrders,
        Self::System,
    ];
}

/// Every customizable keyboard action supported by `rw-client`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum KeyAction {
    // --- Camera ---
    /// Pan camera North (`ArrowUp` / `Numpad8`; or `W` / `ArrowUp` under `WasdCamera`).
    CameraPanUp,
    /// Pan camera South (`ArrowDown` / `Numpad2`; or `S` / `ArrowDown` under `WasdCamera`).
    CameraPanDown,
    /// Pan camera West (`ArrowLeft` / `Numpad4`; or `A` / `ArrowLeft` under `WasdCamera`).
    CameraPanLeft,
    /// Pan camera East (`ArrowRight` / `Numpad6`; or `D` / `ArrowRight` under `WasdCamera`).
    CameraPanRight,
    /// Zoom camera in (`PageUp` / `]`).
    CameraZoomIn,
    /// Zoom camera out (`PageDown` / `[`).
    CameraZoomOut,
    /// Center camera on Command Center (`H` / `Home`).
    CenterCommandCenter,
    /// Deselect all currently selected units (`Space`).
    DeselectAll,
    /// Jump to next recent tactical alert/notification (`Ctrl+Space`).
    JumpToLastEvent,
    /// Center camera on currently selected units (`Alt+C`).
    CenterOnSelected,

    // --- Selection & Economy Cycling ---
    /// Select Command Center and center camera (`Ctrl+C`).
    SelectCommandCenter,
    /// Cycle idle builders, falling back to busy builders when none are idle (`Ctrl+B` / `.`).
    SelectIdleBuilder,
    /// Cycle friendly Extractors and center camera (`Ctrl+E`).
    CycleExtractors,
    /// Cycle upgradable Fabricators (falling back to all Fabricators) (`Ctrl+F`).
    CycleFabricators,
    /// Cycle completed Land / Mech Factories (`Ctrl+L`).
    CycleLandFactories,
    /// Cycle completed Air Factories (`Ctrl+K`).
    CycleAirFactories,
    /// Select all combat units on map (`Ctrl+A`).
    SelectAllCombatUnits,
    /// Select all units of the same type across the entire map (`Ctrl+Shift+Z`).
    SelectAllSameTypeOnMap,
    /// Select all friendly Land/Hover/Amphibious combat units (`Ctrl+Shift+L` / `F5`).
    SelectAllLandUnits,
    /// Select all friendly Air combat units (`Ctrl+Shift+F` / `F6`).
    SelectAllAirUnits,
    /// Select all friendly Naval/Sub combat units (`Ctrl+Shift+N` / `F7`).
    SelectAllNavalUnits,
    /// Select all friendly mobile builders/engineers (`F8`).
    SelectAllBuilders,
    /// Select all friendly production factories (`F9`).
    SelectAllFactories,
    /// Cycle focus sub-group type within a mixed selection (`Tab`).
    CycleSelectionSubgroup,
    /// Cycle focus sub-group type backward within a mixed selection (`Shift+Tab`).
    CycleSelectionSubgroupReverse,
    /// Remove currently selected units from all control groups (`Alt+U`).
    UngroupSelected,

    // --- Command-Card Slot Hotkeys 1..10 (defaults: Z..L) ---
    /// Trigger 1st visible Right-Sidebar command/build/produce/upgrade/ability tile (`Z`).
    CommandSlot1,
    /// Trigger 2nd visible Right-Sidebar command tile (`X`).
    CommandSlot2,
    /// Trigger 3rd visible Right-Sidebar command tile (`C`).
    CommandSlot3,
    /// Trigger 4th visible Right-Sidebar command tile (`V`).
    CommandSlot4,
    /// Trigger 5th visible Right-Sidebar command tile (`B`).
    CommandSlot5,
    /// Trigger 6th visible Right-Sidebar command tile (`N`).
    CommandSlot6,
    /// Trigger 7th visible Right-Sidebar command tile (`M`).
    CommandSlot7,
    /// Trigger 8th visible Right-Sidebar command tile (`J`).
    CommandSlot8,
    /// Trigger 9th visible Right-Sidebar command tile (`K`).
    CommandSlot9,
    /// Trigger 10th visible Right-Sidebar command tile (`L`).
    CommandSlot10,

    // --- Tactical Orders ---
    /// Attack-Move (`A`).
    AttackMove,
    /// Stop selected units (`S`).
    Stop,
    /// Patrol (`P`).
    Patrol,
    /// Guard friendly unit (`G`).
    Guard,
    /// Set factory rally point / rally target (`R`).
    SetRally,
    /// Unload transport passengers (`Ctrl+U`).
    UnloadTransport,
    /// Repair friendly unit or assist construction (`Alt+R`).
    Repair,
    /// Reclaim wreckage or structure (`E`).
    Reclaim,
    /// Upgrade selected structure(s) (`U`).
    Upgrade,
    /// Sell or revert selected structure(s) (`Alt+V`; `Shift+Alt+V` reverts branched structures).
    SellStructure,
    /// Cancel incomplete construction, active upgrade, or last production queue item (`Delete`).
    CancelAction,
    /// Trigger primary unit special ability (`Q`).
    UseAbility1,
    /// Trigger secondary unit special ability (`F`).
    UseAbility2,
    /// Toggle submarine submerge / surface state (`Alt+Z`).
    ToggleSubmerge,
    /// Load units into transport (`Alt+L`).
    LoadTransport,
    /// Launch strategic thermonuclear warhead (`Alt+N`).
    LaunchNuke,
    /// Cycle engagement stance (`O`).
    CycleStance,
    /// Open / toggle Build Placement menu (`Alt+B`).
    OpenBuildMenu,
    /// Cancel modal command / close overlay / clear selection / Pause Menu (`Esc` / `F10`).
    CancelOrClear,

    // --- System & Match Controls ---
    /// Pause / Unpause single-player / sandbox / replay (`Pause` / `Backspace`).
    TogglePause,
    /// Increase single-player / sandbox / replay game speed (`+` / `Numpad+` / `=`).
    SpeedUp,
    /// Decrease single-player / sandbox / replay game speed (`-` / `Numpad-`).
    SpeedDown,
    /// Place tactical team ping (`Ctrl+P` / `Ctrl+M`).
    MapPing,
    /// Open / send in-game All Chat (`Enter` / `T`).
    ToggleChat,
    /// Open / send in-game Team Chat (`Shift+Enter` / `Y`).
    ToggleTeamChat,
    /// Quick Save active match to `saves/quicksave.rws` (`Ctrl+S`).
    QuickSave,
    /// Skip to next procedural music track (`Ctrl+N`).
    NextMusicTrack,
    /// Temporarily hide in-game HUD (`Ctrl+H`).
    HideUiTemp,
    /// Toggle persistent Hide UI mode (`Ctrl+Shift+H`).
    ToggleHideUi,
    /// Toggle Sandbox invincible units (`Ctrl+Shift+I`).
    SandboxToggleInvincible,
    /// Capture standard-resolution PNG screenshot (`Ctrl+Shift+Alt+S`).
    CaptureScreenshot,
    /// Capture 2x high-resolution PNG screenshot (`Ctrl+Shift+Alt+D`).
    CaptureHiResScreenshot,
    /// Toggle `F1` Keybinds Cheat-Sheet Overlay (`F1`).
    ToggleKeybindsOverlay,
    /// Toggle `F3` Mod & Performance Profiler Overlay (`F3`).
    ToggleProfilerOverlay,
}

impl KeyAction {
    /// Complete ordered list of every bindable [`KeyAction`].
    pub const ALL: [Self; 70] = [
        Self::CameraPanUp,
        Self::CameraPanDown,
        Self::CameraPanLeft,
        Self::CameraPanRight,
        Self::CameraZoomIn,
        Self::CameraZoomOut,
        Self::CenterCommandCenter,
        Self::DeselectAll,
        Self::JumpToLastEvent,
        Self::CenterOnSelected,
        Self::SelectCommandCenter,
        Self::SelectIdleBuilder,
        Self::CycleExtractors,
        Self::CycleFabricators,
        Self::CycleLandFactories,
        Self::CycleAirFactories,
        Self::SelectAllCombatUnits,
        Self::SelectAllSameTypeOnMap,
        Self::SelectAllLandUnits,
        Self::SelectAllAirUnits,
        Self::SelectAllNavalUnits,
        Self::SelectAllBuilders,
        Self::SelectAllFactories,
        Self::CycleSelectionSubgroup,
        Self::CycleSelectionSubgroupReverse,
        Self::UngroupSelected,
        Self::CommandSlot1,
        Self::CommandSlot2,
        Self::CommandSlot3,
        Self::CommandSlot4,
        Self::CommandSlot5,
        Self::CommandSlot6,
        Self::CommandSlot7,
        Self::CommandSlot8,
        Self::CommandSlot9,
        Self::CommandSlot10,
        Self::AttackMove,
        Self::Stop,
        Self::Patrol,
        Self::Guard,
        Self::SetRally,
        Self::UnloadTransport,
        Self::Repair,
        Self::Reclaim,
        Self::Upgrade,
        Self::SellStructure,
        Self::CancelAction,
        Self::UseAbility1,
        Self::UseAbility2,
        Self::ToggleSubmerge,
        Self::LoadTransport,
        Self::LaunchNuke,
        Self::CycleStance,
        Self::OpenBuildMenu,
        Self::CancelOrClear,
        Self::TogglePause,
        Self::SpeedUp,
        Self::SpeedDown,
        Self::MapPing,
        Self::ToggleChat,
        Self::ToggleTeamChat,
        Self::QuickSave,
        Self::NextMusicTrack,
        Self::HideUiTemp,
        Self::ToggleHideUi,
        Self::SandboxToggleInvincible,
        Self::CaptureScreenshot,
        Self::CaptureHiResScreenshot,
        Self::ToggleKeybindsOverlay,
        Self::ToggleProfilerOverlay,
    ];

    /// Ordered list of the 10 Right-Sidebar command-card slot hotkeys (`Z..L`).
    pub const COMMAND_SLOTS: [Self; 10] = [
        Self::CommandSlot1,
        Self::CommandSlot2,
        Self::CommandSlot3,
        Self::CommandSlot4,
        Self::CommandSlot5,
        Self::CommandSlot6,
        Self::CommandSlot7,
        Self::CommandSlot8,
        Self::CommandSlot9,
        Self::CommandSlot10,
    ];

    /// Returns the zero-based command-card slot index (`0..10`) if this action is a `CommandSlot*`.
    #[must_use]
    pub const fn command_slot_index(self) -> Option<usize> {
        match self {
            Self::CommandSlot1 => Some(0),
            Self::CommandSlot2 => Some(1),
            Self::CommandSlot3 => Some(2),
            Self::CommandSlot4 => Some(3),
            Self::CommandSlot5 => Some(4),
            Self::CommandSlot6 => Some(5),
            Self::CommandSlot7 => Some(6),
            Self::CommandSlot8 => Some(7),
            Self::CommandSlot9 => Some(8),
            Self::CommandSlot10 => Some(9),
            _ => None,
        }
    }

    /// Category for UI grouping.
    #[must_use]
    pub const fn category(self) -> KeybindCategory {
        match self {
            Self::CameraPanUp
            | Self::CameraPanDown
            | Self::CameraPanLeft
            | Self::CameraPanRight
            | Self::CameraZoomIn
            | Self::CameraZoomOut
            | Self::CenterCommandCenter
            | Self::DeselectAll
            | Self::JumpToLastEvent
            | Self::CenterOnSelected => KeybindCategory::Camera,
            Self::SelectCommandCenter
            | Self::SelectIdleBuilder
            | Self::CycleExtractors
            | Self::CycleFabricators
            | Self::CycleLandFactories
            | Self::CycleAirFactories
            | Self::SelectAllCombatUnits
            | Self::SelectAllSameTypeOnMap
            | Self::SelectAllLandUnits
            | Self::SelectAllAirUnits
            | Self::SelectAllNavalUnits
            | Self::SelectAllBuilders
            | Self::SelectAllFactories
            | Self::CycleSelectionSubgroup
            | Self::CycleSelectionSubgroupReverse
            | Self::UngroupSelected => KeybindCategory::Selection,
            Self::CommandSlot1
            | Self::CommandSlot2
            | Self::CommandSlot3
            | Self::CommandSlot4
            | Self::CommandSlot5
            | Self::CommandSlot6
            | Self::CommandSlot7
            | Self::CommandSlot8
            | Self::CommandSlot9
            | Self::CommandSlot10
            | Self::AttackMove
            | Self::Stop
            | Self::Patrol
            | Self::Guard
            | Self::SetRally
            | Self::UnloadTransport
            | Self::Repair
            | Self::Reclaim
            | Self::Upgrade
            | Self::SellStructure
            | Self::CancelAction
            | Self::UseAbility1
            | Self::UseAbility2
            | Self::ToggleSubmerge
            | Self::LoadTransport
            | Self::LaunchNuke
            | Self::CycleStance
            | Self::OpenBuildMenu
            | Self::CancelOrClear => KeybindCategory::UnitOrders,
            Self::TogglePause
            | Self::SpeedUp
            | Self::SpeedDown
            | Self::MapPing
            | Self::ToggleChat
            | Self::ToggleTeamChat
            | Self::QuickSave
            | Self::NextMusicTrack
            | Self::HideUiTemp
            | Self::ToggleHideUi
            | Self::SandboxToggleInvincible
            | Self::CaptureScreenshot
            | Self::CaptureHiResScreenshot
            | Self::ToggleKeybindsOverlay
            | Self::ToggleProfilerOverlay => KeybindCategory::System,
        }
    }

    /// Short display title for HUD tooltips and `F1` overlay rows.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::CameraPanUp => "Pan Camera Up",
            Self::CameraPanDown => "Pan Camera Down",
            Self::CameraPanLeft => "Pan Camera Left",
            Self::CameraPanRight => "Pan Camera Right",
            Self::CameraZoomIn => "Zoom In",
            Self::CameraZoomOut => "Zoom Out (Strategic)",
            Self::CenterCommandCenter => "Center on Command Center",
            Self::DeselectAll => "Deselect All Units",
            Self::JumpToLastEvent => "Jump to Last Notification",
            Self::CenterOnSelected => "Center on Selected Units",
            Self::SelectCommandCenter => "Select Command Center",
            Self::SelectIdleBuilder => "Cycle Builders (Idle First)",
            Self::CycleExtractors => "Cycle Extractors",
            Self::CycleFabricators => "Cycle Upgradable Fabricators",
            Self::CycleLandFactories => "Cycle Land Factories",
            Self::CycleAirFactories => "Cycle Air Factories",
            Self::SelectAllCombatUnits => "Select All Combat Units",
            Self::SelectAllSameTypeOnMap => "Select All Same Type (Map)",
            Self::SelectAllLandUnits => "Select All Land Combat Units",
            Self::SelectAllAirUnits => "Select All Air Combat Units",
            Self::SelectAllNavalUnits => "Select All Naval Combat Units",
            Self::SelectAllBuilders => "Select All Builders",
            Self::SelectAllFactories => "Select All Factories",
            Self::CycleSelectionSubgroup => "Cycle Selection Sub-Group",
            Self::CycleSelectionSubgroupReverse => "Cycle Sub-Group (Reverse)",
            Self::UngroupSelected => "Ungroup Selected Units",
            Self::CommandSlot1 => "Command Card Slot 1",
            Self::CommandSlot2 => "Command Card Slot 2",
            Self::CommandSlot3 => "Command Card Slot 3",
            Self::CommandSlot4 => "Command Card Slot 4",
            Self::CommandSlot5 => "Command Card Slot 5",
            Self::CommandSlot6 => "Command Card Slot 6",
            Self::CommandSlot7 => "Command Card Slot 7",
            Self::CommandSlot8 => "Command Card Slot 8",
            Self::CommandSlot9 => "Command Card Slot 9",
            Self::CommandSlot10 => "Command Card Slot 10",
            Self::AttackMove => "Attack-Move",
            Self::Stop => "Stop Units",
            Self::Patrol => "Patrol Waypoint",
            Self::Guard => "Guard Friendly Unit",
            Self::SetRally => "Set Factory Rally Point",
            Self::UnloadTransport => "Unload Transport",
            Self::Repair => "Repair / Assist Build",
            Self::Reclaim => "Reclaim Wreckage",
            Self::Upgrade => "Upgrade Structure",
            Self::SellStructure => "Sell / Revert Structure",
            Self::CancelAction => "Cancel Build / Upgrade / Queue",
            Self::UseAbility1 => "Primary Unit Ability",
            Self::UseAbility2 => "Secondary Unit Ability",
            Self::ToggleSubmerge => "Submerge / Surface Sub",
            Self::LoadTransport => "Load Into Transport",
            Self::LaunchNuke => "Launch Strategic Nuke",
            Self::CycleStance => "Cycle Engagement Stance (optional)",
            Self::OpenBuildMenu => "Build Placement Menu",
            Self::CancelOrClear => "Cancel / Pause Menu",
            Self::TogglePause => "Pause / Unpause Match",
            Self::SpeedUp => "Increase Game Speed",
            Self::SpeedDown => "Decrease Game Speed",
            Self::MapPing => "Tactical Map Ping",
            Self::ToggleChat => "All Chat",
            Self::ToggleTeamChat => "Team Chat",
            Self::QuickSave => "Quick Save Match",
            Self::NextMusicTrack => "Next Music Track",
            Self::HideUiTemp => "Hide Interface (Temporary)",
            Self::ToggleHideUi => "Toggle Hide Interface",
            Self::SandboxToggleInvincible => "Sandbox Invincible Units",
            Self::CaptureScreenshot => "Capture Screenshot",
            Self::CaptureHiResScreenshot => "Capture Hi-Res Screenshot (2x)",
            Self::ToggleKeybindsOverlay => "Toggle Keybinds Overlay",
            Self::ToggleProfilerOverlay => "Toggle Mod & Perf Profiler",
        }
    }

    /// Detailed command-card tooltip description.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub const fn tooltip_description(self) -> &'static str {
        match self {
            Self::CameraPanUp => "Scroll viewport North (also Numpad 8 / Screen Edge / MMB drag)",
            Self::CameraPanDown => "Scroll viewport South (also Numpad 2)",
            Self::CameraPanLeft => "Scroll viewport West (also Numpad 4)",
            Self::CameraPanRight => "Scroll viewport East (also Numpad 6)",
            Self::CameraZoomIn => "Zoom closer into tactical battlefield view (also Mouse Wheel)",
            Self::CameraZoomOut => {
                "Zoom out to full Strategic Zoom battlefield overview (also Mouse Wheel)"
            }
            Self::CenterCommandCenter => "Snap camera immediately onto your Command Center",
            Self::DeselectAll => "Clear current unit/building selection immediately",
            Self::JumpToLastEvent => {
                "Cycle camera through recent War Log alerts, attacks, and tactical pings"
            }
            Self::CenterOnSelected => "Center camera on centroid of currently selected units",
            Self::SelectCommandCenter => "Select your Command Center and center camera on it",
            Self::SelectIdleBuilder => {
                "Cycle next idle builder/engineer (falls back to busy builders when none are idle)"
            }
            Self::CycleExtractors => "Cycle friendly Resource Extractors and center camera",
            Self::CycleFabricators => {
                "Cycle upgradable Fabricators (falls back to all Fabricators) and center camera"
            }
            Self::CycleLandFactories => "Cycle completed Land & Mech Factories and center camera",
            Self::CycleAirFactories => "Cycle completed Air Factories and center camera",
            Self::SelectAllCombatUnits => {
                "Select all friendly mobile combat units across the entire map"
            }
            Self::SelectAllSameTypeOnMap => {
                "Select every friendly unit matching the currently selected type map-wide (or Triple-Click)"
            }
            Self::SelectAllLandUnits => {
                "Select all friendly Land, Hover, and Amphibious combat units"
            }
            Self::SelectAllAirUnits => "Select all friendly Air combat units",
            Self::SelectAllNavalUnits => "Select all friendly Naval and Submarine combat units",
            Self::SelectAllBuilders => "Select all friendly mobile builders and engineers",
            Self::SelectAllFactories => "Select all friendly completed production factories",
            Self::CycleSelectionSubgroup => "Cycle primary unit type focus inside mixed selection",
            Self::CycleSelectionSubgroupReverse => {
                "Cycle previous unit type focus inside mixed selection"
            }
            Self::UngroupSelected => {
                "Remove currently selected units from all control groups (0..9)"
            }
            Self::CommandSlot1 => {
                "Trigger the 1st visible Right-Sidebar build/produce/ability tile"
            }
            Self::CommandSlot2 => {
                "Trigger the 2nd visible Right-Sidebar build/produce/ability tile"
            }
            Self::CommandSlot3 => {
                "Trigger the 3rd visible Right-Sidebar build/produce/ability tile"
            }
            Self::CommandSlot4 => {
                "Trigger the 4th visible Right-Sidebar build/produce/ability tile"
            }
            Self::CommandSlot5 => {
                "Trigger the 5th visible Right-Sidebar build/produce/ability tile"
            }
            Self::CommandSlot6 => {
                "Trigger the 6th visible Right-Sidebar build/produce/ability tile"
            }
            Self::CommandSlot7 => {
                "Trigger the 7th visible Right-Sidebar build/produce/ability tile"
            }
            Self::CommandSlot8 => {
                "Trigger the 8th visible Right-Sidebar build/produce/ability tile"
            }
            Self::CommandSlot9 => {
                "Trigger the 9th visible Right-Sidebar build/produce/ability tile"
            }
            Self::CommandSlot10 => {
                "Trigger the 10th visible Right-Sidebar build/produce/ability tile"
            }
            Self::AttackMove => {
                "Move toward target coordinate while engaging all hostiles in range (Shift queues)"
            }
            Self::Stop => "Immediately halt selected units and clear queued orders",
            Self::Patrol => {
                "Continuously patrol between current position and clicked waypoint (Shift queues)"
            }
            Self::Guard => "Follow, defend, and repair/assist the clicked friendly unit/structure",
            Self::SetRally => {
                "Set factory rally destination or click a friendly unit/transport to rally-guard/board"
            }
            Self::UnloadTransport => {
                "Disembark loaded transport passengers at clicked drop-zone (Shift queues)"
            }
            Self::Repair => {
                "Order builders to repair damaged friendly unit or assist incomplete structure"
            }
            Self::Reclaim => "Order builders to reclaim wreckage or structures back into credits",
            Self::Upgrade => {
                "Upgrade selected structures to next tier (branching upgrades selectable in sidebar)"
            }
            Self::SellStructure => {
                "Sell selected structure(s) for refund (Shift+Alt+V reverts branched T3 Extractors)"
            }
            Self::CancelAction => {
                "Cancel incomplete construction, active upgrade, or last queued factory item (100% refund)"
            }
            Self::UseAbility1 => "Activate the focused unit's first special ability",
            Self::UseAbility2 => "Activate the focused unit's second special ability",
            Self::ToggleSubmerge => {
                "Dive or surface selected submarines (surfaceable subs only; deep water to dive)"
            }
            Self::LoadTransport => {
                "Board selected mobile units into clicked friendly transport (Shift queues)"
            }
            Self::LaunchNuke => {
                "Launch stored thermonuclear warhead from selected silo at clicked target"
            }
            Self::CycleStance => {
                "Enable the stance cycle hotkey in Settings → Controls to cycle all six stances."
            }
            Self::OpenBuildMenu => {
                "Enter Build Placement mode with live valid/invalid ghost (Shift queues structures)"
            }
            Self::CancelOrClear => {
                "Cancel modal cursor or close overlay; clear selection, or toggle Pause Menu (F10 opens Pause Menu directly)"
            }
            Self::TogglePause => {
                "Pause/Unpause single-player, sandbox, or replay (orders remain queueable)"
            }
            Self::SpeedUp => {
                "Increase simulation speed with adaptive RW steps (0.1x..5.0x SP, up to 64.0x Replay)"
            }
            Self::SpeedDown => "Decrease simulation speed with adaptive RW steps (snap to 1.0x)",
            Self::MapPing => {
                "Drop a pulsing tactical ping on battlefield or minimap (11 ping types)"
            }
            Self::ToggleChat => "Open or submit All-Chat message visible to everyone",
            Self::ToggleTeamChat => "Open or submit Team-Only chat message visible to allies",
            Self::QuickSave => "Immediately save active match to saves/quicksave.rws",
            Self::NextMusicTrack => "Advance procedural cyberpunk soundtrack to the next track",
            Self::HideUiTemp => {
                "Temporarily hide the in-game HUD for 3 seconds (press Ctrl+H or Esc to restore)"
            }
            Self::ToggleHideUi => "Toggle full Hide Interface mode for clean screenshots/recording",
            Self::SandboxToggleInvincible => {
                "Toggle Sandbox invincible units across the battlefield"
            }
            Self::CaptureScreenshot => "Save a PNG screenshot to screenshots/",
            Self::CaptureHiResScreenshot => "Save a 2x Hi-Res PNG screenshot to screenshots/",
            Self::ToggleKeybindsOverlay => "Show or hide the Keybinds & Controls Cheat-Sheet",
            Self::ToggleProfilerOverlay => "Show or hide live FPS, VRAM/RAM & Luau mod profiler",
        }
    }
}

/// Primary + optional secondary binding pair for one [`KeyAction`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct KeyBindingPair {
    /// Primary default or user-bound chord.
    pub primary: KeyChord,
    /// Optional secondary chord (e.g., `Numpad8` alongside `ArrowUp`, `T` alongside `Enter`).
    pub secondary: Option<KeyChord>,
}

/// Row emitted for the `F1` Keybinds Overlay and Settings table.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KeybindDocRow {
    /// Action identifier.
    pub action: KeyAction,
    /// Category heading.
    pub category: KeybindCategory,
    /// Human-readable title.
    pub name: &'static str,
    /// Formatted primary shortcut label (`"Unbound"` when cleared).
    pub primary_label: String,
    /// Optional formatted secondary shortcut label.
    pub secondary_label: Option<String>,
    /// Concise tooltip explanation.
    pub description: &'static str,
}

/// Immutable descriptor of a canonical PC mouse / modifier interaction.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct MouseBinding {
    /// Mouse + modifier chord label.
    pub input: &'static str,
    /// Concise action name.
    pub action: &'static str,
    /// Behavioral details shown in `F1` overlay.
    pub details: &'static str,
}

/// PC mouse & modifier interactions displayed in the `F1` overlay.
pub const CANONICAL_MOUSE_BINDINGS: &[MouseBinding] = &[
    MouseBinding {
        input: "LMB / Drag",
        action: "Select / Box Select",
        details: "Single select or drag box (mobile prioritized; Ctrl+Drag includes structures; configurable in Mouse Orders)",
    },
    MouseBinding {
        input: "Ctrl + LMB",
        action: "Select Type (Map)",
        details: "Select all friendly units of the same type across the entire map",
    },
    MouseBinding {
        input: "Double LMB",
        action: "Select Type (Screen)",
        details: "Select all friendly units of the same type currently visible on screen",
    },
    MouseBinding {
        input: "Triple LMB",
        action: "Select Type (Map)",
        details: "Select all friendly units of the same type across the entire map",
    },
    MouseBinding {
        input: "Minimap LMB / RMB",
        action: "Pan / Order / Alt+LMB Ping",
        details: "LMB pans camera, RMB issues Move/active order, Alt+LMB sends selected tactical ping",
    },
    MouseBinding {
        input: "Shift + LMB",
        action: "Add / Remove Selection",
        details: "Toggle unit in selection, add box-select units, or Shift+Click subgroup chip to remove type",
    },
    MouseBinding {
        input: "RMB (Ground)",
        action: "0ms Smart Move",
        details: "Optimistic move + Smart-Pathing flank (Shift+RMB chains visible waypoints)",
    },
    MouseBinding {
        input: "RMB Drag (>=1.5t)",
        action: "Line Formation Facing",
        details: "Drag right-mouse to spread squad into an evenly spaced line perpendicular to drag",
    },
    MouseBinding {
        input: "Alt+RMB / 2x RMB",
        action: "Force Direct / 2x Attack",
        details: "Bypass Smart-Pathing (or issue Attack-Move on 2x RMB when Double-Click Attack Move is enabled)",
    },
    MouseBinding {
        input: "RMB (Enemy)",
        action: "Attack Target",
        details: "Focus-fire clicked enemy unit or structure (Shift queues)",
    },
    MouseBinding {
        input: "RMB / Alt+R (Area)",
        action: "Repair / Area Repair",
        details: "Builders repair damaged allies or assist buildings (Alt+R grabs all damaged allies in area)",
    },
    MouseBinding {
        input: "RMB / E (Area)",
        action: "Reclaim / Area Reclaim",
        details: "Builders reclaim battlefield wreckage into credits (E grabs all wrecks in area)",
    },
    MouseBinding {
        input: "RMB (Transport)",
        action: "Load Into Transport",
        details: "Mobile units embark into clicked friendly transport",
    },
    MouseBinding {
        input: "RMB / R (Factory)",
        action: "Batch Rally Point",
        details: "Sets rally points for ALL selected factories simultaneously (Quick Rally toggleable in Controls)",
    },
    MouseBinding {
        input: "Factory Btn + Mod",
        action: "Load-Balanced Queue",
        details: "Shortest-queue-first across selected factories: LMB +1, Shift +5, Ctrl +10, RMB Cancel",
    },
    MouseBinding {
        input: "MMB Drag / Wheel",
        action: "Pan & Strategic Zoom",
        details: "Middle-mouse drag pans camera; Scroll Wheel zooms continuously (speed tunable in Controls)",
    },
    MouseBinding {
        input: "0..9 / Mod+0..9",
        action: "Control Groups",
        details: "Ctrl+N assign, Shift+N add group N to selection, Ctrl+Shift+N append into group, Alt+N steal, Ctrl+Alt+N clear, N recall, 2x N (700ms) center",
    },
];

/// Camera pan control preset selectable in Settings and the `F1` overlay.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum ControlsPreset {
    /// Classic desktop RTS PC default: Arrow Keys + Numpad 8/2/4/6 + MMB Drag + Edge Scroll.
    #[default]
    RwArrows,
    /// Alternative WASD + Arrow Keys camera panning (moves Attack-Move/Stop off A/S cleanly).
    WasdCamera,
}

impl ControlsPreset {
    /// Human-readable label displayed in Settings and the `F1` Keybinds overlay.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::RwArrows => "RW Arrows (Default)",
            Self::WasdCamera => "WASD Camera",
        }
    }
}

/// Complete customizable PC keybind profile with classic desktop RTS defaults.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct KeybindConfig {
    /// Active bindings keyed by [`KeyAction`].
    pub bindings: BTreeMap<KeyAction, KeyBindingPair>,
    /// Actions whose primary slot has been explicitly cleared (unbound) by the user.
    #[serde(default)]
    pub unbound_primary: BTreeSet<KeyAction>,
    /// Optional RW single-player preference: when `true`, pressing `Space` toggles Pause instead
    /// of deselecting (`Pause` and `Backspace` always remain active).
    pub space_toggles_pause: bool,
    /// Camera panning control preset (`RwArrows` default vs optional `WasdCamera`).
    pub camera_preset: ControlsPreset,
    /// Customizable control-group modifier & digit-binding rules (`UI-028`).
    #[serde(default)]
    pub control_groups: ControlGroupKeybindConfig,
}

/// Modifier & digit-row / numpad binding configuration for Control Groups 0–9 (`UI-028`).
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ControlGroupKeybindConfig {
    /// Whether top-row digits `0..=9` trigger control groups (default `true`).
    pub enable_number_row: bool,
    /// Whether physical numpad digits `Numpad0..=9` also trigger control groups (default `false`
    /// when Arrow/Numpad camera pan is active so `Numpad2/4/6/8` never collide).
    pub enable_numpad_groups: bool,
    /// Primary modifier used to create/assign a control group (default `Ctrl`).
    pub create_uses_alt: bool,
    /// Modifier used to append/add selected units to a control group (default `Shift`).
    pub add_uses_ctrl_shift: bool,
}

impl Default for ControlGroupKeybindConfig {
    fn default() -> Self {
        Self {
            enable_number_row: true,
            enable_numpad_groups: false,
            create_uses_alt: false,
            add_uses_ctrl_shift: false,
        }
    }
}

/// Explicit orthogonal control-group operation resolved from modifier settings (`UI-028`, `P2CU-053`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ControlGroupOp {
    /// Recall control group (double-tap centers camera).
    Recall,
    /// Assign/replace control group with current selection.
    Assign,
    /// Add control group members to current selection.
    AddToSelection,
    /// Append current selection into control group without replacing existing members.
    AppendToGroup,
    /// Move selection into group, removing them from all other groups.
    StealMove,
    /// Clear control group.
    Clear,
}

/// Resolved control-group operation for a key press (`UI-028`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ControlGroupPress {
    /// Target group slot (`0..=9`).
    pub slot: usize,
    /// Create/assign group (`Ctrl+N` by default).
    pub create: bool,
    /// Append to group (`Shift+N` by default).
    pub append: bool,
    /// Steal / remove (`Alt+N` by default).
    pub steal: bool,
}

impl Default for KeybindConfig {
    fn default() -> Self {
        Self::rusted_warfare_defaults()
    }
}

impl KeybindConfig {
    /// Constructs the default desktop PC keybind profile
    /// (Arrow Keys + Numpad pan, `Space` Deselect, `Ctrl+Space` Last Notification, `Z..L` Command
    /// Card Slots 1–10, `Enter`/`T` All Chat, `Shift+Enter`/`Y` Team Chat, `R` Set Rally,
    /// `Ctrl+U` Unload, `Ctrl+B/E/F/L/K` Economy & Production cyclers, zero overlaps).
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn rusted_warfare_defaults() -> Self {
        let mut bindings = BTreeMap::new();
        for action in KeyAction::ALL {
            bindings.insert(action, Self::default_pair(action, ControlsPreset::RwArrows));
        }
        Self {
            bindings,
            unbound_primary: BTreeSet::new(),
            space_toggles_pause: false,
            camera_preset: ControlsPreset::RwArrows,
            control_groups: ControlGroupKeybindConfig::default(),
        }
    }

    /// Switches camera panning bindings between authentic RW Arrow Keys and WASD+Arrows,
    /// remapping `AttackMove` (`A` -> `Alt+A`) and `Stop` (`S` -> `Alt+S`) cleanly off `A`/`S`
    /// under `WasdCamera` so `W/A/S/D` always pans smoothly without colliding with `Z..L` slots.
    pub fn apply_camera_preset(&mut self, preset: ControlsPreset) {
        use KeyAction::{
            AttackMove, CameraPanDown, CameraPanLeft, CameraPanRight, CameraPanUp, Stop,
        };
        let mut changes = Vec::new();
        for action in [
            CameraPanUp,
            CameraPanDown,
            CameraPanLeft,
            CameraPanRight,
            AttackMove,
            Stop,
        ] {
            let mut pair = Self::default_pair(action, preset);
            if matches!(action, AttackMove | Stop) {
                if self.active_primary(action)
                    != Some(Self::default_pair(action, self.camera_preset).primary)
                {
                    continue;
                }
                pair.secondary = self.secondary(action);
            }
            changes.push((action, pair));
        }
        self.camera_preset = preset;
        // Release the old layout as a group before assigning any of its keys.
        for &(action, _) in &changes {
            self.clear_action(action);
        }
        for (action, pair) in changes.into_iter().rev() {
            self.replace_pair(action, pair);
        }
    }

    fn replace_pair(&mut self, action: KeyAction, pair: KeyBindingPair) {
        self.clear_action(action);
        self.rebind_slot_checked(action, false, pair.primary);
        if let Some(second) = pair.secondary {
            self.rebind_slot_checked(action, true, second);
        }
    }

    /// Resets a single [`KeyAction`] back to the default chord pair for the active preset.
    pub fn reset_action(&mut self, action: KeyAction) {
        let pair = Self::default_pair(action, self.camera_preset);
        self.replace_pair(action, pair);
    }

    /// Returns the default binding pair for `action` under `preset` without heap allocation.
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub const fn default_pair(action: KeyAction, preset: ControlsPreset) -> KeyBindingPair {
        let wasd = matches!(preset, ControlsPreset::WasdCamera);
        let (primary, secondary) = match action {
            // --- Camera ---
            KeyAction::CameraPanUp if wasd => (
                KeyChord::plain(KeyCode::W),
                Some(KeyChord::plain(KeyCode::ArrowUp)),
            ),
            KeyAction::CameraPanUp => (
                KeyChord::plain(KeyCode::ArrowUp),
                Some(KeyChord::plain(KeyCode::Numpad8)),
            ),
            KeyAction::CameraPanDown if wasd => (
                KeyChord::plain(KeyCode::S),
                Some(KeyChord::plain(KeyCode::ArrowDown)),
            ),
            KeyAction::CameraPanDown => (
                KeyChord::plain(KeyCode::ArrowDown),
                Some(KeyChord::plain(KeyCode::Numpad2)),
            ),
            KeyAction::CameraPanLeft if wasd => (
                KeyChord::plain(KeyCode::A),
                Some(KeyChord::plain(KeyCode::ArrowLeft)),
            ),
            KeyAction::CameraPanLeft => (
                KeyChord::plain(KeyCode::ArrowLeft),
                Some(KeyChord::plain(KeyCode::Numpad4)),
            ),
            KeyAction::CameraPanRight if wasd => (
                KeyChord::plain(KeyCode::D),
                Some(KeyChord::plain(KeyCode::ArrowRight)),
            ),
            KeyAction::CameraPanRight => (
                KeyChord::plain(KeyCode::ArrowRight),
                Some(KeyChord::plain(KeyCode::Numpad6)),
            ),
            KeyAction::CameraZoomIn => (
                KeyChord::plain(KeyCode::PageUp),
                Some(KeyChord::plain(KeyCode::CloseBracket)),
            ),
            KeyAction::CameraZoomOut => (
                KeyChord::plain(KeyCode::PageDown),
                Some(KeyChord::plain(KeyCode::OpenBracket)),
            ),
            KeyAction::CenterCommandCenter => (
                KeyChord::plain(KeyCode::H),
                Some(KeyChord::plain(KeyCode::Home)),
            ),
            KeyAction::DeselectAll => (KeyChord::plain(KeyCode::Space), None),
            KeyAction::JumpToLastEvent => (KeyChord::ctrl(KeyCode::Space), None),
            KeyAction::CenterOnSelected => (KeyChord::alt(KeyCode::C), None),

            // --- Selection & Economy Cycling ---
            KeyAction::SelectCommandCenter => (KeyChord::ctrl(KeyCode::C), None),
            KeyAction::SelectIdleBuilder => (
                KeyChord::ctrl(KeyCode::B),
                Some(KeyChord::plain(KeyCode::Period)),
            ),
            KeyAction::CycleExtractors => (KeyChord::ctrl(KeyCode::E), None),
            KeyAction::CycleFabricators => (KeyChord::ctrl(KeyCode::F), None),
            KeyAction::CycleLandFactories => (KeyChord::ctrl(KeyCode::L), None),
            KeyAction::CycleAirFactories => (KeyChord::ctrl(KeyCode::K), None),
            KeyAction::SelectAllCombatUnits => (KeyChord::ctrl(KeyCode::A), None),
            KeyAction::SelectAllSameTypeOnMap => (KeyChord::ctrl_shift(KeyCode::Z), None),
            KeyAction::SelectAllLandUnits => (
                KeyChord::ctrl_shift(KeyCode::L),
                Some(KeyChord::plain(KeyCode::F5)),
            ),
            KeyAction::SelectAllAirUnits => (
                KeyChord::ctrl_shift(KeyCode::F),
                Some(KeyChord::plain(KeyCode::F6)),
            ),
            KeyAction::SelectAllNavalUnits => (
                KeyChord::ctrl_shift(KeyCode::N),
                Some(KeyChord::plain(KeyCode::F7)),
            ),
            KeyAction::SelectAllBuilders => (KeyChord::plain(KeyCode::F8), None),
            KeyAction::SelectAllFactories => (KeyChord::plain(KeyCode::F9), None),
            KeyAction::CycleSelectionSubgroup => (KeyChord::plain(KeyCode::Tab), None),
            KeyAction::CycleSelectionSubgroupReverse => (KeyChord::shift(KeyCode::Tab), None),
            KeyAction::UngroupSelected => (KeyChord::alt(KeyCode::U), None),

            // --- Command-Card Slots 1..10 (`Z, X, C, V, B, N, M, J, K, L`) ---
            KeyAction::CommandSlot1 => (KeyChord::plain(KeyCode::Z), None),
            KeyAction::CommandSlot2 => (KeyChord::plain(KeyCode::X), None),
            KeyAction::CommandSlot3 => (KeyChord::plain(KeyCode::C), None),
            KeyAction::CommandSlot4 => (KeyChord::plain(KeyCode::V), None),
            KeyAction::CommandSlot5 => (KeyChord::plain(KeyCode::B), None),
            KeyAction::CommandSlot6 => (KeyChord::plain(KeyCode::N), None),
            KeyAction::CommandSlot7 => (KeyChord::plain(KeyCode::M), None),
            KeyAction::CommandSlot8 => (KeyChord::plain(KeyCode::J), None),
            KeyAction::CommandSlot9 => (KeyChord::plain(KeyCode::K), None),
            KeyAction::CommandSlot10 => (KeyChord::plain(KeyCode::L), None),

            // --- Tactical Orders ---
            KeyAction::AttackMove if wasd => (KeyChord::alt(KeyCode::A), None),
            KeyAction::AttackMove => (KeyChord::plain(KeyCode::A), None),
            KeyAction::Stop if wasd => (KeyChord::alt(KeyCode::S), None),
            KeyAction::Stop => (KeyChord::plain(KeyCode::S), None),
            KeyAction::Patrol => (KeyChord::plain(KeyCode::P), None),
            KeyAction::Guard => (KeyChord::plain(KeyCode::G), None),
            KeyAction::SetRally => (KeyChord::plain(KeyCode::R), None),
            KeyAction::UnloadTransport => (KeyChord::ctrl(KeyCode::U), None),
            KeyAction::Repair => (KeyChord::alt(KeyCode::R), None),
            KeyAction::Reclaim => (KeyChord::plain(KeyCode::E), None),
            KeyAction::Upgrade => (KeyChord::plain(KeyCode::U), None),
            KeyAction::SellStructure => (KeyChord::alt(KeyCode::V), None),
            KeyAction::CancelAction => (KeyChord::plain(KeyCode::Delete), None),
            KeyAction::UseAbility1 => (KeyChord::plain(KeyCode::Q), None),
            KeyAction::UseAbility2 => (KeyChord::plain(KeyCode::F), None),
            KeyAction::ToggleSubmerge => (KeyChord::alt(KeyCode::Z), None),
            KeyAction::LoadTransport => (KeyChord::alt(KeyCode::L), None),
            KeyAction::LaunchNuke => (KeyChord::alt(KeyCode::N), None),
            KeyAction::CycleStance => (KeyChord::plain(KeyCode::O), None),
            KeyAction::OpenBuildMenu => (KeyChord::alt(KeyCode::B), None),
            KeyAction::CancelOrClear => (
                KeyChord::plain(KeyCode::Escape),
                Some(KeyChord::plain(KeyCode::F10)),
            ),

            // --- System & Match Controls ---
            KeyAction::TogglePause => (
                KeyChord::plain(KeyCode::Pause),
                Some(KeyChord::plain(KeyCode::Backspace)),
            ),
            KeyAction::SpeedUp => (
                KeyChord::plain(KeyCode::Plus),
                Some(KeyChord::plain(KeyCode::NumpadAdd)),
            ),
            KeyAction::SpeedDown => (
                KeyChord::plain(KeyCode::Minus),
                Some(KeyChord::plain(KeyCode::NumpadSubtract)),
            ),
            KeyAction::MapPing => (KeyChord::ctrl(KeyCode::P), Some(KeyChord::ctrl(KeyCode::M))),
            KeyAction::ToggleChat => (
                KeyChord::plain(KeyCode::Enter),
                Some(KeyChord::plain(KeyCode::T)),
            ),
            KeyAction::ToggleTeamChat => (
                KeyChord::shift(KeyCode::Enter),
                Some(KeyChord::plain(KeyCode::Y)),
            ),
            KeyAction::QuickSave => (KeyChord::ctrl(KeyCode::S), None),
            KeyAction::NextMusicTrack => (KeyChord::ctrl(KeyCode::N), None),
            KeyAction::HideUiTemp => (KeyChord::ctrl(KeyCode::H), None),
            KeyAction::ToggleHideUi => (KeyChord::ctrl_shift(KeyCode::H), None),
            KeyAction::SandboxToggleInvincible => (KeyChord::ctrl_shift(KeyCode::I), None),
            KeyAction::CaptureScreenshot => (KeyChord::ctrl_shift_alt(KeyCode::S), None),
            KeyAction::CaptureHiResScreenshot => (KeyChord::ctrl_shift_alt(KeyCode::D), None),
            KeyAction::ToggleKeybindsOverlay => (KeyChord::plain(KeyCode::F1), None),
            KeyAction::ToggleProfilerOverlay => (KeyChord::plain(KeyCode::F3), None),
        };
        KeyBindingPair { primary, secondary }
    }

    /// Ensures every [`KeyAction`] in [`KeyAction::ALL`] exists in [`Self::bindings`], filling in
    /// any newly added defaults without overwriting existing user customizations.
    pub fn ensure_all_actions_present(&mut self) {
        let preset = self.camera_preset;
        for action in KeyAction::ALL {
            self.bindings
                .entry(action)
                .or_insert_with(|| Self::default_pair(action, preset));
        }
    }

    /// Resets all bindings back to canonical desktop PC defaults.
    pub fn reset_defaults(&mut self) {
        *self = Self::rusted_warfare_defaults();
    }

    /// Returns `true` if a non-repeat [`egui::Event::Key`] with matching `physical_key` was
    /// pressed this frame (handles shifted top-row digits like `Shift+1` -> logical `"!"` with
    /// physical `Key::Num1` on QWERTY and international layouts).
    #[must_use]
    pub fn has_physical_egui_key_press(input: &egui::InputState, key: egui::Key) -> bool {
        input.events.iter().any(|ev| {
            matches!(
                ev,
                egui::Event::Key {
                    physical_key: Some(pk),
                    pressed: true,
                    repeat: false,
                    ..
                } if *pk == key
            )
        })
    }

    /// Evaluates whether `code` was freshly pressed this frame, distinguishing physical Numpad
    /// keys from top-row digits and matching shifted physical digits (`Shift+1`, `Ctrl+Shift+1`).
    #[must_use]
    pub fn is_code_pressed_in_egui(
        code: KeyCode,
        input: &egui::InputState,
        numpad: &crate::app::NumpadInputState,
    ) -> bool {
        if code.is_numpad() {
            return numpad.is_pressed(code);
        }
        if let Some(slot) = code.digit_slot() {
            if u8::try_from(slot).is_ok_and(|d| numpad.is_numpad_digit_pressed(d)) {
                return false;
            }
            let ek = code.to_egui_key();
            return pressed_once(input, ek) || Self::has_physical_egui_key_press(input, ek);
        }
        if code == KeyCode::Plus && numpad.is_pressed(KeyCode::NumpadAdd) {
            return false;
        }
        if code == KeyCode::Minus && numpad.is_pressed(KeyCode::NumpadSubtract) {
            return false;
        }
        pressed_once(input, code.to_egui_key())
    }

    /// Evaluates whether `code` is currently held down, distinguishing physical Numpad keys from
    /// top-row Control Group digits.
    #[must_use]
    pub fn is_code_down_in_egui(
        code: KeyCode,
        input: &egui::InputState,
        numpad: &crate::app::NumpadInputState,
    ) -> bool {
        if code.is_numpad() {
            return numpad.is_down(code);
        }
        if let Some(slot) = code.digit_slot()
            && u8::try_from(slot).is_ok_and(|d| numpad.is_numpad_digit_down(d))
        {
            return false;
        }
        input.key_down(code.to_egui_key())
    }

    /// Captures the first newly pressed key chord in `input` for interactive click-to-rebind UI.
    ///
    /// Returns `Some(None)` if `Escape` was pressed (cancel rebind), `Some(Some(chord))` when a
    /// bindable chord was pressed, or `None` while waiting for input (reserved `0..=9` control
    /// group digits are rejected cleanly so they can never create dead bindings or trap modals).
    #[must_use]
    pub fn capture_rebind_press(input: &egui::InputState) -> Option<Option<KeyChord>> {
        Self::capture_rebind_press_with_numpad(input, &crate::app::NumpadInputState::default())
    }

    /// Captures the first newly pressed key chord in `input` + physical [`crate::app::NumpadInputState`]
    /// honoring active [`Self::control_groups`] reservations so unchecking Number Row frees `0..=9`
    /// for rebinding (`P2CU-053`).
    #[must_use]
    pub fn capture_rebind_press_for_config(
        &self,
        input: &egui::InputState,
        numpad: &crate::app::NumpadInputState,
    ) -> Option<Option<KeyChord>> {
        if pressed_once(input, egui::Key::Escape) {
            return Some(None);
        }
        let mods = KeyModifiers::from_egui(input.modifiers);
        for &code in &KeyCode::ALL {
            if code.is_numpad() && numpad.is_pressed(code) {
                if self.control_groups.enable_numpad_groups && code.is_numpad_digit() {
                    continue;
                }
                return Some(Some(KeyChord::new(code, mods)));
            }
        }
        for &code in &KeyCode::ALL {
            if code == KeyCode::Escape
                || code.is_numpad()
                || (self.control_groups.enable_number_row && code.digit_slot().is_some())
            {
                continue;
            }
            if Self::is_code_pressed_in_egui(code, input, numpad) {
                return Some(Some(KeyChord::new(code, mods)));
            }
        }
        None
    }

    /// Returns `true` if a currently reserved control-group digit key was pressed this frame
    /// according to [`Self::control_groups`] (`P2CU-053`).
    #[must_use]
    pub fn pressed_reserved_digit_for_config(
        &self,
        input: &egui::InputState,
        numpad: &crate::app::NumpadInputState,
    ) -> bool {
        KeyCode::ALL.iter().any(|&code| {
            let reserved = (self.control_groups.enable_number_row && code.digit_slot().is_some())
                || (self.control_groups.enable_numpad_groups && code.is_numpad_digit());
            reserved && Self::is_code_pressed_in_egui(code, input, numpad)
        })
    }

    /// Captures the first newly pressed key chord in `input` + physical [`crate::app::NumpadInputState`]
    /// for interactive click-to-rebind UI (allows binding distinct Numpad keys while reserving
    /// top-row `0..=9` for Control Groups).
    #[must_use]
    pub fn capture_rebind_press_with_numpad(
        input: &egui::InputState,
        numpad: &crate::app::NumpadInputState,
    ) -> Option<Option<KeyChord>> {
        if pressed_once(input, egui::Key::Escape) {
            return Some(None);
        }
        let mods = KeyModifiers::from_egui(input.modifiers);
        for &code in &KeyCode::ALL {
            if code.is_numpad() && numpad.is_pressed(code) {
                return Some(Some(KeyChord::new(code, mods)));
            }
        }
        for &code in &KeyCode::ALL {
            if code == KeyCode::Escape || code.digit_slot().is_some() || code.is_numpad() {
                continue;
            }
            if Self::is_code_pressed_in_egui(code, input, numpad) {
                return Some(Some(KeyChord::new(code, mods)));
            }
        }
        None
    }

    /// Returns `true` if a reserved top-row `0..=9` control-group digit key was pressed this frame.
    #[must_use]
    pub fn pressed_reserved_digit(input: &egui::InputState) -> bool {
        Self::pressed_reserved_digit_with_numpad(input, &crate::app::NumpadInputState::default())
    }

    /// Returns `true` if a reserved top-row `0..=9` control-group digit key was pressed this frame
    /// (excluding distinct physical Numpad digits reported via [`crate::app::NumpadInputState`]).
    #[must_use]
    pub fn pressed_reserved_digit_with_numpad(
        input: &egui::InputState,
        numpad: &crate::app::NumpadInputState,
    ) -> bool {
        KeyCode::ALL.iter().any(|&code| {
            code.digit_slot().is_some() && Self::is_code_pressed_in_egui(code, input, numpad)
        })
    }

    /// Returns `true` if any action explicitly binds `(key, mods)` with exact modifier matching.
    #[must_use]
    pub fn has_exact_binding(&self, key: KeyCode, mods: KeyModifiers) -> bool {
        KeyAction::ALL.into_iter().any(|act| {
            let pri_hit = self
                .active_primary(act)
                .is_some_and(|p| p.matches(key, mods));
            let sec_hit = self.secondary(act).is_some_and(|s| s.matches(key, mods));
            pri_hit || sec_hit
        })
    }

    /// Returns `true` if a queueable modal order action (`A/P/G/R/E/U/Alt+R/Alt+L/Alt+B`, etc.)
    /// matches `(key, mods)`, allowing `Shift` pass-through on both plain and `Alt`-modified
    /// bindings whenever no explicit `KeyAction` claims `(key, mods)`.
    #[must_use]
    pub fn matches_queueable_order_press(
        &self,
        action: KeyAction,
        key: KeyCode,
        mods: KeyModifiers,
    ) -> bool {
        if self.matches_press(action, key, mods) {
            return true;
        }
        mods.shift
            && !self.has_exact_binding(key, mods)
            && self.matches_press(
                action,
                key,
                KeyModifiers {
                    shift: false,
                    ..mods
                },
            )
    }

    /// Returns `true` if a `CommandSlot1..=10` action matches `(key, mods)`, permitting `Shift`
    /// (`+5` batch queue) or `Ctrl` (`+10` batch queue) pass-through whenever no explicit
    /// `KeyAction` claims `(key, mods)`.
    #[must_use]
    pub fn matches_command_slot_press(
        &self,
        action: KeyAction,
        key: KeyCode,
        mods: KeyModifiers,
    ) -> bool {
        if self.matches_queueable_order_press(action, key, mods) {
            return true;
        }
        mods.ctrl
            && !self.has_exact_binding(key, mods)
            && self.matches_press(
                action,
                key,
                KeyModifiers {
                    ctrl: false,
                    shift: false,
                    ..mods
                },
            )
    }

    /// Formats the dynamic Revert shortcut badge derived from the currently bound `SellStructure`
    /// primary key (e.g. `Shift+Alt+V` by default, or `Shift+U` if rebound to `U`).
    #[must_use]
    pub fn revert_shortcut_label(&self) -> String {
        let Some(pri) = self.active_primary(KeyAction::SellStructure) else {
            return String::new();
        };
        if pri.modifiers.shift {
            pri.display_label()
        } else {
            KeyChord::new(
                pri.key,
                KeyModifiers {
                    shift: true,
                    ..pri.modifiers
                },
            )
            .display_label()
        }
    }

    /// Returns `true` if `action` is held down (including physical Numpad `8/2/4/6` pan keys)
    /// without colliding with suppressed keys or modified discrete shortcuts.
    #[must_use]
    pub fn is_pan_down_egui_with_numpad(
        &self,
        action: KeyAction,
        input: &egui::InputState,
        numpad: &crate::app::NumpadInputState,
        suppressed_keys: &BTreeSet<KeyCode>,
    ) -> bool {
        let mods = KeyModifiers::from_egui(input.modifiers);
        let chord_ok = |chord: KeyChord| {
            if self.control_groups.enable_numpad_groups && chord.key.is_numpad_digit() {
                return false;
            }
            if suppressed_keys.contains(&chord.key)
                || !chord.down_in_egui_with_numpad(input, numpad)
            {
                return false;
            }
            if chord.modifiers == KeyModifiers::NONE
                && (mods.ctrl || mods.alt)
                && self.has_exact_binding(chord.key, mods)
            {
                return false;
            }
            true
        };
        self.active_primary(action).is_some_and(chord_ok)
            || self.secondary(action).is_some_and(chord_ok)
    }

    /// Returns `true` if `(key, mods)` matches any of the 4 camera pan actions.
    #[must_use]
    pub fn is_camera_pan_chord(&self, key: KeyCode, mods: KeyModifiers) -> bool {
        [
            KeyAction::CameraPanUp,
            KeyAction::CameraPanDown,
            KeyAction::CameraPanLeft,
            KeyAction::CameraPanRight,
        ]
        .into_iter()
        .any(|act| self.matches_press(act, key, mods))
    }

    /// Returns `true` if `(key, mods)` matches an active unit-order action that should suppress
    /// overlapping camera pan keys while units are selected (e.g. `A`/`S` under `WasdCamera`).
    #[must_use]
    pub fn is_selection_order_chord(&self, key: KeyCode, mods: KeyModifiers) -> bool {
        KeyAction::ALL
            .into_iter()
            .filter(|a| {
                a.category() == KeybindCategory::UnitOrders && *a != KeyAction::CancelOrClear
            })
            .any(|act| self.matches_press(act, key, mods))
    }

    /// Rebinds `action` to a custom primary (and optional secondary) chord, marking primary active.
    pub fn rebind(&mut self, action: KeyAction, primary: KeyChord, secondary: Option<KeyChord>) {
        self.unbound_primary.remove(&action);
        self.bindings
            .insert(action, KeyBindingPair { primary, secondary });
    }

    /// Clears the primary binding of `action` (unbinding it to `None` while keeping secondary intact).
    pub fn clear_primary(&mut self, action: KeyAction) {
        self.unbound_primary.insert(action);
    }

    /// Clears BOTH primary and secondary bindings for `action` (fully unbound).
    pub fn clear_action(&mut self, action: KeyAction) {
        self.clear_primary(action);
        self.clear_secondary(action);
    }

    /// Returns `true` when `action` has neither an active primary nor secondary chord.
    #[must_use]
    pub fn is_unbound(&self, action: KeyAction) -> bool {
        self.active_primary(action).is_none() && self.secondary(action).is_none()
    }

    /// Returns every active [`KeyChord`] shared by 2 or more distinct [`KeyAction`]s so the
    /// Settings -> Controls editor and `F1` overlay can display an overlapping-keybind warning banner.
    #[must_use]
    pub fn overlapping_bindings(&self) -> Vec<(KeyChord, Vec<KeyAction>)> {
        let mut by_chord: BTreeMap<KeyChord, Vec<KeyAction>> = BTreeMap::new();
        for action in KeyAction::ALL {
            if let Some(pri) = self.active_primary(action) {
                let entry = by_chord.entry(pri.canonical()).or_default();
                if !entry.contains(&action) {
                    entry.push(action);
                }
            }
            if let Some(sec) = self.secondary(action) {
                let entry = by_chord.entry(sec.canonical()).or_default();
                if !entry.contains(&action) {
                    entry.push(action);
                }
            }
        }
        by_chord
            .into_iter()
            .filter(|(_, actions)| actions.len() > 1)
            .collect()
    }

    /// Formats a live active shortcut hint for `action` (e.g. `"F3"`, `"Pause / Backspace"`, or
    /// `"Unbound"` when cleared) so HUD tooltips and titles never drift after rebinding (`UI-028`).
    #[must_use]
    pub fn active_hint_label(&self, action: KeyAction) -> String {
        let mut parts = Vec::new();
        if let Some(pri) = self.active_primary(action) {
            parts.push(pri.display_label());
        }
        if let Some(sec) = self.secondary(action) {
            let lbl = sec.display_label();
            if !parts.contains(&lbl) {
                parts.push(lbl);
            }
        }
        if parts.is_empty() {
            String::from("Unbound")
        } else {
            parts.join(" / ")
        }
    }

    /// Formats a concise parenthesized live shortcut suffix (e.g. `" (F3)"`, or `""` when unbound).
    #[must_use]
    pub fn active_hint_suffix(&self, action: KeyAction) -> String {
        self.active_primary(action)
            .or_else(|| self.secondary(action))
            .map_or_else(String::new, |c| format!(" ({})", c.display_label()))
    }

    /// Resolves a control-group key press into an explicit `(slot, ControlGroupOp)` covering all
    /// four `(create_uses_alt, add_uses_ctrl_shift)` modifier combinations orthogonally (`P2CU-053`).
    #[must_use]
    pub fn match_control_group_op(
        &self,
        key: KeyCode,
        mods: KeyModifiers,
    ) -> Option<(usize, ControlGroupOp)> {
        let slot = self.control_group_slot_for_key(key)?;
        let op = match (
            self.control_groups.create_uses_alt,
            self.control_groups.add_uses_ctrl_shift,
        ) {
            (false, false) => {
                if mods.ctrl && mods.alt {
                    ControlGroupOp::Clear
                } else if mods.ctrl && mods.shift {
                    ControlGroupOp::AppendToGroup
                } else if mods.ctrl {
                    ControlGroupOp::Assign
                } else if mods.shift && !mods.alt {
                    ControlGroupOp::AddToSelection
                } else if mods.alt {
                    ControlGroupOp::StealMove
                } else {
                    ControlGroupOp::Recall
                }
            }
            (false, true) => {
                if mods.ctrl && mods.alt {
                    ControlGroupOp::Clear
                } else if mods.ctrl && mods.shift {
                    ControlGroupOp::AddToSelection
                } else if mods.alt && mods.shift {
                    ControlGroupOp::AppendToGroup
                } else if mods.ctrl {
                    ControlGroupOp::Assign
                } else if mods.alt {
                    ControlGroupOp::StealMove
                } else if mods.shift {
                    return None;
                } else {
                    ControlGroupOp::Recall
                }
            }
            (true, false) => {
                if mods.ctrl && mods.alt {
                    ControlGroupOp::Clear
                } else if mods.alt && mods.shift {
                    ControlGroupOp::AppendToGroup
                } else if mods.alt {
                    ControlGroupOp::Assign
                } else if mods.shift && !mods.ctrl {
                    ControlGroupOp::AddToSelection
                } else if mods.ctrl {
                    ControlGroupOp::StealMove
                } else {
                    ControlGroupOp::Recall
                }
            }
            (true, true) => {
                if mods.ctrl && mods.alt {
                    ControlGroupOp::Clear
                } else if mods.ctrl && mods.shift {
                    ControlGroupOp::AddToSelection
                } else if mods.alt && mods.shift {
                    ControlGroupOp::AppendToGroup
                } else if mods.alt {
                    ControlGroupOp::Assign
                } else if mods.ctrl {
                    ControlGroupOp::StealMove
                } else if mods.shift {
                    return None;
                } else {
                    ControlGroupOp::Recall
                }
            }
        };
        Some((slot, op))
    }

    fn control_group_slot_for_key(&self, key: KeyCode) -> Option<usize> {
        if let Some(s) = key.digit_slot() {
            return self.control_groups.enable_number_row.then_some(s);
        }
        if key.is_numpad_digit() && self.control_groups.enable_numpad_groups {
            return match key {
                KeyCode::Numpad0 => Some(0),
                KeyCode::Numpad1 => Some(1),
                KeyCode::Numpad2 => Some(2),
                KeyCode::Numpad3 => Some(3),
                KeyCode::Numpad4 => Some(4),
                KeyCode::Numpad5 => Some(5),
                KeyCode::Numpad6 => Some(6),
                KeyCode::Numpad7 => Some(7),
                KeyCode::Numpad8 => Some(8),
                KeyCode::Numpad9 => Some(9),
                _ => None,
            };
        }
        None
    }

    /// Resolves a control-group key press honoring [`Self::control_groups`] number-row / numpad
    /// settings and create/select/add modifier configuration (`UI-028`).
    #[must_use]
    pub fn match_control_group_press(
        &self,
        key: KeyCode,
        mods: KeyModifiers,
    ) -> Option<ControlGroupPress> {
        let slot = self.control_group_slot_for_key(key)?;
        let (create, append, steal) = match (
            self.control_groups.create_uses_alt,
            self.control_groups.add_uses_ctrl_shift,
        ) {
            (true, true) => (mods.alt, mods.ctrl && mods.shift, mods.ctrl && !mods.shift),
            (true, false) => (mods.alt, mods.shift, mods.ctrl),
            (false, true) => (mods.ctrl && !mods.shift, mods.ctrl && mods.shift, mods.alt),
            (false, false) => (mods.ctrl, mods.shift, mods.alt),
        };
        Some(ControlGroupPress {
            slot,
            create,
            append,
            steal,
        })
    }

    /// Returns a concise human-readable description of active control-group create/select/add
    /// bindings (`UI-028`).
    #[must_use]
    pub fn control_group_hint_summary(&self) -> String {
        let keys = match (
            self.control_groups.enable_number_row,
            self.control_groups.enable_numpad_groups,
        ) {
            (true, true) => "0–9 / Numpad 0–9",
            (true, false) => "0–9",
            (false, true) => "Numpad 0–9",
            (false, false) => "Disabled",
        };
        if keys == "Disabled" {
            return String::from("Groups: Disabled");
        }
        let create = if self.control_groups.create_uses_alt {
            "Alt"
        } else {
            "Ctrl"
        };
        let add = if self.control_groups.add_uses_ctrl_shift {
            "Ctrl+Shift"
        } else {
            "Shift"
        };
        format!("Select: {keys} · Create: {create}+{keys} · Add: {add}+{keys}")
    }

    /// Explains shortcuts intercepted before user actions are dispatched.
    #[must_use]
    pub fn reserved_reason(&self, action: KeyAction, chord: KeyChord) -> Option<&'static str> {
        let mods = chord.modifiers;
        if self.control_groups.enable_number_row && chord.key.digit_slot().is_some() {
            return Some("Number keys 0–9 are reserved for control groups.");
        }
        if self.control_groups.enable_numpad_groups
            && matches!(
                chord.key,
                KeyCode::Numpad0
                    | KeyCode::Numpad1
                    | KeyCode::Numpad2
                    | KeyCode::Numpad3
                    | KeyCode::Numpad4
                    | KeyCode::Numpad5
                    | KeyCode::Numpad6
                    | KeyCode::Numpad7
                    | KeyCode::Numpad8
                    | KeyCode::Numpad9
            )
        {
            return Some("Numpad 0–9 keys are reserved for control groups.");
        }
        if matches!(
            chord.key,
            KeyCode::F5 | KeyCode::F6 | KeyCode::F7 | KeyCode::F8
        ) && !mods.alt
            && (mods.ctrl ^ mods.shift)
        {
            return Some("Ctrl or Shift with F5–F8 is reserved for camera bookmarks.");
        }
        if self.space_toggles_pause
            && action != KeyAction::TogglePause
            && chord == KeyChord::plain(KeyCode::Space)
        {
            return Some("Space is reserved while Space toggles pause is enabled.");
        }
        None
    }

    /// Finds another action (excluding `exclude_action`) that already actively binds `chord`.
    #[must_use]
    pub fn find_conflict(
        &self,
        exclude_action: KeyAction,
        chord: KeyChord,
    ) -> Option<(KeyAction, bool)> {
        for act in KeyAction::ALL {
            if act == exclude_action {
                continue;
            }
            if self.active_primary(act).map(KeyChord::canonical) == Some(chord.canonical()) {
                return Some((act, false));
            }
            if self.secondary(act).map(KeyChord::canonical) == Some(chord.canonical()) {
                return Some((act, true));
            }
        }
        None
    }

    /// Rebinds either the primary (`is_secondary == false`) or secondary (`is_secondary == true`)
    /// slot of `action`, automatically resolving ALL conflicts with other actions via clean swap
    /// (only when replacing the primary slot or an already-bound alternate slot) or unbinding so
    /// assigning an alternate slot can NEVER create duplicate overlap conflicts.
    pub fn rebind_slot_checked(
        &mut self,
        action: KeyAction,
        is_secondary: bool,
        chord: KeyChord,
    ) -> Option<KeyAction> {
        if self.reserved_reason(action, chord).is_some() {
            return None;
        }
        let chord = chord.canonical();
        let prev_pri = self.active_primary(action).map(KeyChord::canonical);
        let prev_sec = self.secondary(action).map(KeyChord::canonical);
        // Only swap the chord being displaced out of the target slot (never copy `prev_pri` onto a
        // conflicting action when `is_secondary == true`, which would immediately duplicate `prev_pri`!).
        let mut swap_available = if is_secondary {
            prev_sec.filter(|&s| s != chord && prev_pri != Some(s))
        } else {
            prev_pri.filter(|&p| p != chord && prev_sec != Some(p))
        };

        let mut conflicted_action = None;
        while let Some((other, other_is_sec)) = self.find_conflict(action, chord) {
            if conflicted_action.is_none() {
                conflicted_action = Some(other);
            }
            let other_pair = self.pair(other);
            if other_is_sec {
                self.clear_secondary(other);
            } else if let Some(swap_chord) = swap_available.take().filter(|&sc| {
                self.reserved_reason(other, sc).is_none()
                    && self.find_conflict(action, sc).is_none()
            }) {
                let new_other_sec = other_pair
                    .secondary
                    .filter(|s| s.canonical() != swap_chord && s.canonical() != chord);
                self.rebind(other, swap_chord, new_other_sec);
            } else if let Some(other_sec) = other_pair.secondary.filter(|s| s.canonical() != chord)
            {
                self.rebind(other, other_sec, None);
            } else {
                self.clear_primary(other);
            }
        }

        if is_secondary {
            let new_sec = (prev_pri != Some(chord)).then_some(chord);
            let pair = self.pair(action);
            self.bindings.insert(
                action,
                KeyBindingPair {
                    primary: pair.primary,
                    secondary: new_sec,
                },
            );
        } else {
            let new_sec = prev_sec.filter(|&s| s != chord);
            self.rebind(action, chord, new_sec);
        }
        conflicted_action
    }

    /// Rebinds either the primary (`is_secondary == false`) or secondary (`is_secondary == true`)
    /// slot of `action`, preserving the other slot cleanly and resolving duplicates.
    pub fn rebind_slot(&mut self, action: KeyAction, is_secondary: bool, chord: KeyChord) {
        let _ = self.rebind_slot_checked(action, is_secondary, chord);
    }

    /// Clears the optional secondary chord bound to `action`, keeping its primary state intact.
    pub fn clear_secondary(&mut self, action: KeyAction) {
        let pair = self.pair(action);
        self.bindings.insert(
            action,
            KeyBindingPair {
                primary: pair.primary,
                secondary: None,
            },
        );
    }

    /// Returns the stored binding pair for `action`, falling back to the canonical default pair
    /// for the active preset if missing.
    #[must_use]
    pub fn pair(&self, action: KeyAction) -> KeyBindingPair {
        self.bindings
            .get(&action)
            .copied()
            .unwrap_or_else(|| Self::default_pair(action, self.camera_preset))
    }

    /// Returns the active primary chord for `action`, or `None` if explicitly cleared/unbound.
    #[must_use]
    pub fn active_primary(&self, action: KeyAction) -> Option<KeyChord> {
        if self.unbound_primary.contains(&action) {
            None
        } else {
            Some(self.pair(action).primary)
        }
    }

    /// Returns the stored primary chord for `action`.
    #[must_use]
    pub fn primary(&self, action: KeyAction) -> KeyChord {
        self.pair(action).primary
    }

    /// Returns the optional secondary chord bound to `action`.
    #[must_use]
    pub fn secondary(&self, action: KeyAction) -> Option<KeyChord> {
        self.pair(action).secondary
    }

    /// Formats a compact bracketed keycap badge (e.g. `"[A]"`, `"[Z]"`, `"[Ctrl+P]"`), or `""` when unbound.
    #[must_use]
    pub fn badge_text(&self, action: KeyAction) -> String {
        if let Some(pri) = self.active_primary(action) {
            format!("[{}]", pri.display_label())
        } else if let Some(sec) = self.secondary(action) {
            format!("[{}]", sec.display_label())
        } else {
            String::new()
        }
    }

    /// Formats the short command-card slot corner letter for `slot_index` (`0..10`), e.g. `"Z".."L"`.
    #[must_use]
    pub fn command_slot_badge(&self, slot_index: usize) -> String {
        let Some(&action) = KeyAction::COMMAND_SLOTS.get(slot_index) else {
            return String::new();
        };
        if let Some(pri) = self.active_primary(action) {
            pri.display_label()
        } else if let Some(sec) = self.secondary(action) {
            sec.display_label()
        } else {
            String::new()
        }
    }

    /// Builds a formatted command-card tooltip showing the live keybind + description.
    #[must_use]
    pub fn tooltip_for(&self, action: KeyAction) -> String {
        let key_str = match (self.active_primary(action), self.secondary(action)) {
            (Some(pri), Some(sec)) => format!("{} / {}", pri.display_label(), sec.display_label()),
            (Some(pri), None) => pri.display_label(),
            (None, Some(sec)) => sec.display_label(),
            (None, None) => String::from("Unbound"),
        };
        format!(
            "{} [{}]\n{}",
            action.display_name(),
            key_str,
            action.tooltip_description()
        )
    }

    /// Returns `true` if `(key, mods)` matches either the active primary or secondary chord for `action`.
    #[must_use]
    pub fn matches_press(&self, action: KeyAction, key: KeyCode, mods: KeyModifiers) -> bool {
        if self.space_toggles_pause && KeyChord::plain(KeyCode::Space).matches(key, mods) {
            return action == KeyAction::TogglePause;
        }
        // On US ANSI keyboards, unshifted `=` shares the `+` physical key: honor it for SpeedUp
        // whenever `SpeedUp` binds plain `+` and no other action explicitly claims `=`.
        if action == KeyAction::SpeedUp
            && key == KeyCode::Equals
            && mods == KeyModifiers::NONE
            && self.active_primary(KeyAction::SpeedUp) == Some(KeyChord::plain(KeyCode::Plus))
            && !self.has_exact_binding(KeyCode::Equals, KeyModifiers::NONE)
        {
            return true;
        }
        self.active_primary(action)
            .is_some_and(|p| p.matches(key, mods))
            || self.secondary(action).is_some_and(|s| s.matches(key, mods))
    }

    /// Returns `true` if `action` was pressed in the current `egui::InputState`.
    #[must_use]
    pub fn is_pressed_egui(&self, action: KeyAction, input: &egui::InputState) -> bool {
        if self.space_toggles_pause && KeyChord::plain(KeyCode::Space).pressed_in_egui(input) {
            return action == KeyAction::TogglePause;
        }
        if action == KeyAction::SpeedUp
            && self.active_primary(KeyAction::SpeedUp) == Some(KeyChord::plain(KeyCode::Plus))
            && !self.has_exact_binding(KeyCode::Equals, KeyModifiers::NONE)
            && KeyChord::plain(KeyCode::Equals).pressed_in_egui(input)
        {
            return true;
        }
        self.active_primary(action)
            .is_some_and(|p| p.pressed_in_egui(input))
            || self
                .secondary(action)
                .is_some_and(|s| s.pressed_in_egui(input))
    }

    /// Returns `true` if `action` is held down in the current `egui::InputState` (including physical
    /// Numpad keys).
    #[must_use]
    pub fn is_down_egui_with_numpad(
        &self,
        action: KeyAction,
        input: &egui::InputState,
        numpad: &crate::app::NumpadInputState,
    ) -> bool {
        self.active_primary(action)
            .is_some_and(|p| p.down_in_egui_with_numpad(input, numpad))
            || self
                .secondary(action)
                .is_some_and(|s| s.down_in_egui_with_numpad(input, numpad))
    }

    /// Formats the unified `(primary, secondary)` display labels for `action`, reflecting
    /// `space_toggles_pause` dynamically without hardcoding cleared bindings like `Backspace`.
    #[must_use]
    pub fn effective_display_labels(&self, action: KeyAction) -> (String, Option<String>) {
        let pri = self.active_primary(action);
        let sec = self.secondary(action);
        if self.space_toggles_pause {
            if action == KeyAction::TogglePause {
                let primary_label =
                    pri.map_or_else(|| String::from("Unbound"), KeyChord::display_label);
                let secondary_label = if pri == Some(KeyChord::plain(KeyCode::Space)) {
                    sec.map(KeyChord::display_label)
                } else {
                    match sec {
                        Some(s) if s == KeyChord::plain(KeyCode::Space) => {
                            Some(String::from("Space"))
                        }
                        Some(s) => Some(format!("Space / {}", s.display_label())),
                        None => Some(String::from("Space")),
                    }
                };
                return (primary_label, secondary_label);
            }
            // P2CU-149: Reflect `space_toggles_pause` interception on ANY action bound to plain
            // `Space` (not just `DeselectAll`).
            if pri == Some(KeyChord::plain(KeyCode::Space))
                || sec == Some(KeyChord::plain(KeyCode::Space))
            {
                let primary_label = match pri {
                    Some(p) if p == KeyChord::plain(KeyCode::Space) => String::from("Off (Pause)"),
                    Some(p) => p.display_label(),
                    None => String::from("Unbound"),
                };
                let secondary_label = sec
                    .filter(|&s| s != KeyChord::plain(KeyCode::Space))
                    .map(KeyChord::display_label);
                return (primary_label, secondary_label);
            }
        }
        (
            pri.map_or_else(|| String::from("Unbound"), KeyChord::display_label),
            sec.map(KeyChord::display_label),
        )
    }

    /// Returns all keyboard bindings formatted as display rows for the `F1` overlay & Settings.
    #[must_use]
    pub fn all_doc_rows(&self) -> Vec<KeybindDocRow> {
        KeyAction::ALL
            .iter()
            .map(|&action| {
                let (primary_label, secondary_label) = self.effective_display_labels(action);
                KeybindDocRow {
                    action,
                    category: action.category(),
                    name: action.display_name(),
                    primary_label,
                    secondary_label,
                    description: action.tooltip_description(),
                }
            })
            .collect()
    }

    /// Returns the verified canonical PC mouse & modifier bindings.
    #[must_use]
    pub const fn mouse_bindings() -> &'static [MouseBinding] {
        CANONICAL_MOUSE_BINDINGS
    }
}
