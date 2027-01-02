//! Compact `postcard`-serialized `.rwr` replay recording, playback, verification, and
//! deterministic mid-match [`MatchSave`] save/load.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read as _, Write as _};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rw_modding::{
    LuauRuntime, LuauRuntimeConfig, ModLoadOptions, ModLoader, ModMapEntry, normalize_game_mode_id,
    seed_game_mode_state,
};
use rw_sim::fog::{FogState, UnitVisibility};
use rw_sim::tmx::{load_all_playable_maps_isolated, load_tmx_map};
use rw_sim::world::TreeEdit;
use rw_sim::{
    AiDirective, MapData, ModEventSink, RallyMode, SimCommand, SimWorld, VisualEffectKind,
    WorldRenderSnapshot, default_cyberpunk_registry,
};
use rw_types::{
    AiPosture, BakedRegistry, BiomeKind, Fixed, Formation, MatchConfig, ModularSlotAction,
    MoveDomain, OrderId, PlayerCommand, PlayerId, RoutePolicy, SIM_TICK_HZ, SimChecksums, SquadId,
    StampedCommand, StartingUnitsPreset, TargetPriority, TeamId, TerrainKind, Tick, TilePos,
    UnitId, UnitTypeId, Vec2Fx,
};
use serde::{Deserialize, Serialize};

use crate::error::{NetError, hex32, unix_timestamp_secs};
use crate::lockstep::{
    CHECKSUM_INTERVAL_TICKS, DesyncReport, MAX_COMMAND_UNITS, MAX_COMMAND_WAYPOINTS,
    compare_checksums, validate_player_command_bounds,
};
use crate::mod_bridge::LuauModBridgeCore;
use crate::transport::{ModDigestEntry, format_mod_mismatch_diff};

/// 4-byte binary magic prefix for `.rwr` replay files.
pub const REPLAY_MAGIC: [u8; 4] = *b"RWR1";

/// Current `.rwr` replay format version.
pub const REPLAY_FORMAT_VERSION: u16 = 1;

/// 4-byte binary magic prefix for `.rws` deterministic match save files.
pub const SAVE_MAGIC: [u8; 4] = *b"RWS1";

/// Current `.rws` match save format version.
pub const SAVE_FORMAT_VERSION: u16 = 1;

/// Fixed length of the mandatory trailing BLAKE3 integrity digest on every `.rwr`/`.rws` envelope.
const ENVELOPE_FOOTER_LEN: usize = 32;

/// Hard upper bound on simulated `60 Hz` ticks allowed in a `.rwr` replay or `.rws` save
/// (`2_160_000` ticks = `10` hours at `60 Hz`, blocking unbounded CPU-hang `DoS` headers).
pub const MAX_REPLAY_TICKS: u64 = 2_160_000;

/// Maximum `.rwr` replay or `.rws` save file size accepted from disk or raw byte decode (`64 MiB`).
pub const MAX_REPLAY_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum live mod hot-reload registry transitions allowed in a single `.rwr` / `.rws`.
pub const MAX_REGISTRY_TRANSITIONS: usize = 32;

/// Maximum per-team income multiplier transitions allowed in a single `.rwr` / `.rws`.
pub const MAX_INCOME_TRANSITIONS: usize = 4_096;

/// Maximum distinct future ticks of queued pending commands persisted in a `.rws` save.
pub const MAX_PENDING_COMMAND_TICKS: usize = 4_096;

/// Maximum serialized AI commander state blobs persisted in a `.rws` save.
pub const MAX_AI_STATE_BLOBS: usize = 32;

/// Maximum size in bytes of a single serialized AI commander state blob (`4 MiB`).
pub const MAX_AI_STATE_BLOB_BYTES: usize = 4 * 1024 * 1024;

/// Maximum player slots permitted in a `.rwr` replay or `.rws` save configuration.
pub const MAX_REPLAY_PLAYERS: usize = rw_types::MAX_MATCH_PLAYERS;

/// Maximum distinct player teams permitted in a `.rwr` replay or `.rws` save configuration
/// (strictly `< 255` so `TeamId(255)` neutral team can never be allocated as a player team
/// and Fog-of-War memory cannot be amplified to 255 full-map grids).
pub const MAX_TEAMS: u8 = 16;

/// Maximum world-owned pending commands persisted in a `.rws` save.
pub const MAX_WORLD_PENDING_COMMANDS: usize = 4_096;

/// Maximum explicit destructible-tree spawn/damage edits allowed in a single `.rwr` / `.rws`.
pub const MAX_TREE_EDITS: usize = 65_536;

/// Maximum unit handles stored in any single saved control group.
pub const MAX_SAVED_VIEW_GROUP_UNITS: usize = 4_096;

/// Maximum builders tracked in saved desktop area-order queues.
pub const MAX_SAVED_VIEW_AREA_ORDER_BUILDERS: usize = 4_096;

/// Maximum queued area orders per builder in a saved desktop view.
pub const MAX_SAVED_VIEW_AREA_ORDERS_PER_BUILDER: usize = 1_024;

/// Maximum total queued area orders across all builders in a saved desktop view.
pub const MAX_SAVED_VIEW_AREA_ORDERS_TOTAL: usize = 16_384;

/// Maximum sparse command frames permitted in a single `.rwr` replay or `.rws` save.
pub const MAX_REPLAY_FRAMES: usize = 262_144;

/// Maximum checksum checkpoints permitted in a single `.rwr` replay or `.rws` save.
pub const MAX_REPLAY_CHECKPOINTS: usize = 262_144;

/// Maximum commands permitted inside a single [`ReplayTickFrame`] or pending command tick.
pub const MAX_REPLAY_COMMANDS_PER_FRAME: usize = 16_384;

/// Maximum total commands across all frames of a single `.rwr` replay or `.rws` save.
pub const MAX_REPLAY_TOTAL_COMMANDS: usize = 524_288;

/// Maximum total queued commands across all pending ticks in a `.rws` save.
pub const MAX_PENDING_COMMANDS_TOTAL: usize = 65_536;

/// Maximum per-mod digest entries permitted in a [`ReplayHeader`].
pub const MAX_REPLAY_MOD_HASHES: usize = 256;

/// Maximum unit count permitted in any single sandbox spawn/clone [`ReplayCommand`]
/// (`SandboxSpawnUnit`, `SandboxSpawnUnitOwned`, `SandboxCloneAt`).
pub const MAX_REPLAY_SANDBOX_SPAWN_COUNT: u16 = 256;

/// Maximum cumulative sandbox-spawned units permitted across a single `.rwr` replay or `.rws`
/// save (bounding entity-spawn amplification from repeated sandbox spawn/clone/brush commands).
pub const MAX_REPLAY_SANDBOX_SPAWNS: usize = 16_384;

/// Maximum units spawned by a single [`rw_types::SandboxBrush::Clone`] brush command
/// (`5` nearest non-structure sources × `50` copies each).
const MAX_SANDBOX_BRUSH_CLONE_SPAWNS: usize = 250;

/// Upper cap on initial `Vec::with_capacity` during streaming postcard deserialization so
/// truncated payloads advertising large varint counts cannot pre-allocate unbounded memory.
const MAX_INITIAL_VEC_CAPACITY: usize = 1_024;

/// Validates per-command inner vector bounds (`MAX_COMMAND_UNITS`, `MAX_COMMAND_WAYPOINTS`) and
/// sandbox entity-spawn bounds (`MAX_REPLAY_SANDBOX_SPAWN_COUNT`, `MAX_REPLAY_SANDBOX_SPAWNS`)
/// for a single [`ReplayCommand`], updating `sandbox_spawn_budget` cumulatively across commands.
///
/// Shared by bounded streaming deserialization and structural replay/save validation so oversized
/// command payloads and entity-spawn amplification bombs are rejected consistently.
///
/// # Errors
/// Returns [`NetError::InvalidFrame`] if any inner handle/waypoint vector or sandbox spawn count /
/// cumulative budget exceeds its hard bound.
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive match validating every ReplayCommand variant's inner vec and sandbox spawn bounds"
)]
pub fn validate_replay_command_bounds(
    cmd: &ReplayCommand,
    sandbox_spawn_budget: &mut usize,
) -> Result<(), NetError> {
    match cmd {
        ReplayCommand::Stamped(sc) | ReplayCommand::EnqueuePending(sc) => {
            validate_player_command_bounds(&sc.command)?;
        }
        ReplayCommand::RefineRoute {
            units, waypoints, ..
        } => {
            if units.len() > MAX_COMMAND_UNITS {
                return Err(NetError::InvalidFrame(format!(
                    "replay RefineRoute units count {} exceeds MAX_COMMAND_UNITS ({MAX_COMMAND_UNITS})",
                    units.len()
                )));
            }
            if waypoints.len() > MAX_COMMAND_WAYPOINTS {
                return Err(NetError::InvalidFrame(format!(
                    "replay RefineRoute waypoints count {} exceeds MAX_COMMAND_WAYPOINTS ({MAX_COMMAND_WAYPOINTS})",
                    waypoints.len()
                )));
            }
        }
        ReplayCommand::SetSubmerged { units, .. }
        | ReplayCommand::MoveSquad { units, .. }
        | ReplayCommand::GuardQueued { units, .. }
        | ReplayCommand::RepairQueued {
            builders: units, ..
        }
        | ReplayCommand::ReclaimQueued {
            builders: units, ..
        }
        | ReplayCommand::LoadTransportQueued {
            passengers: units, ..
        } => {
            if units.len() > MAX_COMMAND_UNITS {
                return Err(NetError::InvalidFrame(format!(
                    "replay command handle count {} exceeds MAX_COMMAND_UNITS ({MAX_COMMAND_UNITS})",
                    units.len()
                )));
            }
        }
        ReplayCommand::SandboxSpawnUnit { count, .. }
        | ReplayCommand::SandboxSpawnUnitOwned { count, .. }
        | ReplayCommand::SandboxCloneAt { count, .. } => {
            if *count > MAX_REPLAY_SANDBOX_SPAWN_COUNT {
                return Err(NetError::InvalidFrame(format!(
                    "replay sandbox spawn count {count} exceeds MAX_REPLAY_SANDBOX_SPAWN_COUNT ({MAX_REPLAY_SANDBOX_SPAWN_COUNT})"
                )));
            }
            let spawns = usize::from((*count).max(1));
            *sandbox_spawn_budget = sandbox_spawn_budget.saturating_add(spawns);
            if *sandbox_spawn_budget > MAX_REPLAY_SANDBOX_SPAWNS {
                return Err(NetError::InvalidFrame(format!(
                    "replay cumulative sandbox spawns {} exceeds MAX_REPLAY_SANDBOX_SPAWNS ({MAX_REPLAY_SANDBOX_SPAWNS})",
                    *sandbox_spawn_budget
                )));
            }
        }
        ReplayCommand::SandboxBrush {
            tool: rw_types::SandboxBrush::Clone,
            ..
        } => {
            *sandbox_spawn_budget =
                sandbox_spawn_budget.saturating_add(MAX_SANDBOX_BRUSH_CLONE_SPAWNS);
            if *sandbox_spawn_budget > MAX_REPLAY_SANDBOX_SPAWNS {
                return Err(NetError::InvalidFrame(format!(
                    "replay cumulative sandbox spawns {} exceeds MAX_REPLAY_SANDBOX_SPAWNS ({MAX_REPLAY_SANDBOX_SPAWNS})",
                    *sandbox_spawn_budget
                )));
            }
        }
        ReplayCommand::UpgradeStructure { .. }
        | ReplayCommand::RevertStructure { .. }
        | ReplayCommand::SellStructure { .. }
        | ReplayCommand::SetRallyMode { .. }
        | ReplayCommand::SetRallyTarget { .. }
        | ReplayCommand::QueueNukeMissile { .. }
        | ReplayCommand::QueueAntiNuke { .. }
        | ReplayCommand::SandboxGrantCredits { .. }
        | ReplayCommand::AiDirectiveUpdate { .. }
        | ReplayCommand::SandboxCompleteConstruction { .. }
        | ReplayCommand::SandboxDestroyUnit { .. }
        | ReplayCommand::SandboxSetTeam { .. }
        | ReplayCommand::SandboxRevealFog { .. }
        | ReplayCommand::SandboxSetHealth { .. }
        | ReplayCommand::SandboxStockpileOrdnance { .. }
        | ReplayCommand::ModularSlotAction { .. }
        | ReplayCommand::SandboxKillAt { .. }
        | ReplayCommand::SandboxDeleteAt { .. }
        | ReplayCommand::SandboxFinishQueueAt { .. }
        | ReplayCommand::SandboxDropNuke { .. }
        | ReplayCommand::SandboxSetInvincible { .. }
        | ReplayCommand::SandboxSetFreezeAi { .. }
        | ReplayCommand::SandboxSetUnitTeamAt { .. }
        | ReplayCommand::CancelUpgrade { .. }
        | ReplayCommand::CancelConstruction { .. }
        | ReplayCommand::UnloadTransportQueued { .. }
        | ReplayCommand::SandboxBrush {
            tool:
                rw_types::SandboxBrush::Kill
                | rw_types::SandboxBrush::Delete
                | rw_types::SandboxBrush::FinishQueue,
            ..
        }
        | ReplayCommand::SandboxCycleAlliance { .. } => {}
    }
    Ok(())
}

/// Deserializer wrapper enforcing [`MAX_COMMAND_UNITS`] on every inner `deserialize_seq` call
/// (failing before allocation when `size_hint()` exceeds the bound) while transparently forwarding
/// fixed-arity structs, tuples, enums, options, and newtypes.
struct BoundedCommandDeserializer<D>(D);

struct BoundedSeed<T>(T);

impl<'de, T: serde::de::DeserializeSeed<'de>> serde::de::DeserializeSeed<'de> for BoundedSeed<T> {
    type Value = T::Value;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        self.0.deserialize(BoundedCommandDeserializer(deserializer))
    }
}

struct CheckingSeqVisitor<V>(V);

impl<'de, V: serde::de::Visitor<'de>> serde::de::Visitor<'de> for CheckingSeqVisitor<V> {
    type Value = V::Value;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.expecting(formatter)
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        if let Some(hint) = seq.size_hint()
            && hint > MAX_COMMAND_UNITS
        {
            return Err(serde::de::Error::custom(format!(
                "command sequence length {hint} exceeds MAX_COMMAND_UNITS ({MAX_COMMAND_UNITS})"
            )));
        }
        self.0.visit_seq(CountingSeqAccess {
            inner: seq,
            count: 0,
        })
    }
}

struct CountingSeqAccess<A> {
    inner: A,
    count: usize,
}

impl<'de, A: serde::de::SeqAccess<'de>> serde::de::SeqAccess<'de> for CountingSeqAccess<A> {
    type Error = A::Error;

    fn next_element_seed<T: serde::de::DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, Self::Error> {
        match self.inner.next_element_seed(BoundedSeed(seed))? {
            Some(val) => {
                if self.count >= MAX_COMMAND_UNITS {
                    return Err(serde::de::Error::custom(format!(
                        "command sequence length exceeds MAX_COMMAND_UNITS ({MAX_COMMAND_UNITS})"
                    )));
                }
                self.count = self.count.saturating_add(1);
                Ok(Some(val))
            }
            None => Ok(None),
        }
    }

    fn size_hint(&self) -> Option<usize> {
        self.inner.size_hint().map(|n| n.min(MAX_COMMAND_UNITS))
    }
}

struct PropagatingSeqAccess<A>(A);

impl<'de, A: serde::de::SeqAccess<'de>> serde::de::SeqAccess<'de> for PropagatingSeqAccess<A> {
    type Error = A::Error;

    fn next_element_seed<T: serde::de::DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, Self::Error> {
        self.0.next_element_seed(BoundedSeed(seed))
    }

    fn size_hint(&self) -> Option<usize> {
        self.0.size_hint()
    }
}

struct PropagatingMapAccess<A>(A);

impl<'de, A: serde::de::MapAccess<'de>> serde::de::MapAccess<'de> for PropagatingMapAccess<A> {
    type Error = A::Error;

    fn next_key_seed<K: serde::de::DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Self::Error> {
        self.0.next_key_seed(BoundedSeed(seed))
    }

    fn next_value_seed<V: serde::de::DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.next_value_seed(BoundedSeed(seed))
    }

    fn size_hint(&self) -> Option<usize> {
        self.0.size_hint()
    }
}

struct PropagatingVariantAccess<A>(A);

impl<'de, A: serde::de::VariantAccess<'de>> serde::de::VariantAccess<'de>
    for PropagatingVariantAccess<A>
{
    type Error = A::Error;

    fn unit_variant(self) -> Result<(), Self::Error> {
        self.0.unit_variant()
    }

    fn newtype_variant_seed<T: serde::de::DeserializeSeed<'de>>(
        self,
        seed: T,
    ) -> Result<T::Value, Self::Error> {
        self.0.newtype_variant_seed(BoundedSeed(seed))
    }

    fn tuple_variant<V: serde::de::Visitor<'de>>(
        self,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.tuple_variant(len, PropagatingVisitor(visitor))
    }

    fn struct_variant<V: serde::de::Visitor<'de>>(
        self,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.struct_variant(fields, PropagatingVisitor(visitor))
    }
}

struct PropagatingEnumAccess<A>(A);

impl<'de, A: serde::de::EnumAccess<'de>> serde::de::EnumAccess<'de> for PropagatingEnumAccess<A> {
    type Error = A::Error;
    type Variant = PropagatingVariantAccess<A::Variant>;

    fn variant_seed<V: serde::de::DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> Result<(V::Value, Self::Variant), Self::Error> {
        let (val, variant) = self.0.variant_seed(BoundedSeed(seed))?;
        Ok((val, PropagatingVariantAccess(variant)))
    }
}

struct PropagatingVisitor<V>(V);

impl<'de, V: serde::de::Visitor<'de>> serde::de::Visitor<'de> for PropagatingVisitor<V> {
    type Value = V::Value;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.expecting(formatter)
    }

    fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Self::Value, E> {
        self.0.visit_bool(v)
    }

    fn visit_i8<E: serde::de::Error>(self, v: i8) -> Result<Self::Value, E> {
        self.0.visit_i8(v)
    }

    fn visit_i16<E: serde::de::Error>(self, v: i16) -> Result<Self::Value, E> {
        self.0.visit_i16(v)
    }

    fn visit_i32<E: serde::de::Error>(self, v: i32) -> Result<Self::Value, E> {
        self.0.visit_i32(v)
    }

    fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
        self.0.visit_i64(v)
    }

    fn visit_i128<E: serde::de::Error>(self, v: i128) -> Result<Self::Value, E> {
        self.0.visit_i128(v)
    }

    fn visit_u8<E: serde::de::Error>(self, v: u8) -> Result<Self::Value, E> {
        self.0.visit_u8(v)
    }

    fn visit_u16<E: serde::de::Error>(self, v: u16) -> Result<Self::Value, E> {
        self.0.visit_u16(v)
    }

    fn visit_u32<E: serde::de::Error>(self, v: u32) -> Result<Self::Value, E> {
        self.0.visit_u32(v)
    }

    fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
        self.0.visit_u64(v)
    }

    fn visit_u128<E: serde::de::Error>(self, v: u128) -> Result<Self::Value, E> {
        self.0.visit_u128(v)
    }

    fn visit_f32<E: serde::de::Error>(self, v: f32) -> Result<Self::Value, E> {
        self.0.visit_f32(v)
    }

    fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
        self.0.visit_f64(v)
    }

    fn visit_char<E: serde::de::Error>(self, v: char) -> Result<Self::Value, E> {
        self.0.visit_char(v)
    }

    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
        self.0.visit_str(v)
    }

    fn visit_borrowed_str<E: serde::de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
        self.0.visit_borrowed_str(v)
    }

    fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
        self.0.visit_string(v)
    }

    fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
        self.0.visit_bytes(v)
    }

    fn visit_borrowed_bytes<E: serde::de::Error>(self, v: &'de [u8]) -> Result<Self::Value, E> {
        self.0.visit_borrowed_bytes(v)
    }

    fn visit_byte_buf<E: serde::de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
        self.0.visit_byte_buf(v)
    }

    fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        self.0.visit_none()
    }

    fn visit_some<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        self.0.visit_some(BoundedCommandDeserializer(deserializer))
    }

    fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        self.0.visit_unit()
    }

    fn visit_newtype_struct<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        self.0
            .visit_newtype_struct(BoundedCommandDeserializer(deserializer))
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        self.0.visit_seq(PropagatingSeqAccess(seq))
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        self.0.visit_map(PropagatingMapAccess(map))
    }

    fn visit_enum<A: serde::de::EnumAccess<'de>>(self, data: A) -> Result<Self::Value, A::Error> {
        self.0.visit_enum(PropagatingEnumAccess(data))
    }
}

impl<'de, D: serde::Deserializer<'de>> serde::Deserializer<'de> for BoundedCommandDeserializer<D> {
    type Error = D::Error;

    fn is_human_readable(&self) -> bool {
        self.0.is_human_readable()
    }

    fn deserialize_any<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_any(PropagatingVisitor(visitor))
    }

    fn deserialize_bool<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_bool(visitor)
    }

    fn deserialize_i8<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_i8(visitor)
    }

    fn deserialize_i16<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_i16(visitor)
    }

    fn deserialize_i32<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_i32(visitor)
    }

    fn deserialize_i64<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_i64(visitor)
    }

    fn deserialize_i128<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_i128(visitor)
    }

    fn deserialize_u8<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_u8(visitor)
    }

    fn deserialize_u16<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_u16(visitor)
    }

    fn deserialize_u32<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_u32(visitor)
    }

    fn deserialize_u64<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_u64(visitor)
    }

    fn deserialize_u128<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_u128(visitor)
    }

    fn deserialize_f32<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_f32(visitor)
    }

    fn deserialize_f64<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_f64(visitor)
    }

    fn deserialize_char<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_char(visitor)
    }

    fn deserialize_str<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_str(visitor)
    }

    fn deserialize_string<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_string(visitor)
    }

    fn deserialize_bytes<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_bytes(visitor)
    }

    fn deserialize_byte_buf<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_byte_buf(visitor)
    }

    fn deserialize_option<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_option(PropagatingVisitor(visitor))
    }

    fn deserialize_unit<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_unit(visitor)
    }

    fn deserialize_unit_struct<V: serde::de::Visitor<'de>>(
        self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_unit_struct(name, visitor)
    }

    fn deserialize_newtype_struct<V: serde::de::Visitor<'de>>(
        self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0
            .deserialize_newtype_struct(name, PropagatingVisitor(visitor))
    }

    fn deserialize_seq<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_seq(CheckingSeqVisitor(visitor))
    }

    fn deserialize_tuple<V: serde::de::Visitor<'de>>(
        self,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_tuple(len, PropagatingVisitor(visitor))
    }

    fn deserialize_tuple_struct<V: serde::de::Visitor<'de>>(
        self,
        name: &'static str,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0
            .deserialize_tuple_struct(name, len, PropagatingVisitor(visitor))
    }

    fn deserialize_map<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_map(PropagatingVisitor(visitor))
    }

    fn deserialize_struct<V: serde::de::Visitor<'de>>(
        self,
        name: &'static str,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0
            .deserialize_struct(name, fields, PropagatingVisitor(visitor))
    }

    fn deserialize_enum<V: serde::de::Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0
            .deserialize_enum(name, variants, PropagatingVisitor(visitor))
    }

    fn deserialize_identifier<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_identifier(visitor)
    }

    fn deserialize_ignored_any<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.deserialize_ignored_any(PropagatingVisitor(visitor))
    }
}

fn deserialize_bounded_stamped_command<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<StampedCommand, D::Error> {
    let sc = StampedCommand::deserialize(BoundedCommandDeserializer(deserializer))?;
    validate_player_command_bounds(&sc.command).map_err(serde::de::Error::custom)?;
    Ok(sc)
}

struct BoundedStampedCommand(StampedCommand);

impl<'de> Deserialize<'de> for BoundedStampedCommand {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserialize_bounded_stamped_command(deserializer).map(Self)
    }
}

fn deserialize_command_units<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<UnitId>, D::Error> {
    deserialize_bounded_vec::<D, UnitId, MAX_COMMAND_UNITS>(deserializer)
}

fn deserialize_command_waypoints<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<Vec2Fx>, D::Error> {
    deserialize_bounded_vec::<D, Vec2Fx, MAX_COMMAND_WAYPOINTS>(deserializer)
}

fn map_postcard_decode_err(err: &postcard::Error, context: &str) -> NetError {
    if matches!(err, postcard::Error::SerdeDeCustom) {
        NetError::InvalidFrame(format!(
            "{context} exceeds structural deserialization bounds"
        ))
    } else {
        NetError::Codec(err.to_string())
    }
}

fn deserialize_bounded_vec<'de, D, T, const MAX: usize>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct BoundedVecVisitor<T, const MAX: usize>(std::marker::PhantomData<T>);

    impl<'de, T: Deserialize<'de>, const MAX: usize> serde::de::Visitor<'de>
        for BoundedVecVisitor<T, MAX>
    {
        type Value = Vec<T>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "sequence of at most {MAX} elements")
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            if let Some(hint) = seq.size_hint()
                && hint > MAX
            {
                return Err(serde::de::Error::custom(format!(
                    "sequence length {hint} exceeds maximum ({MAX})"
                )));
            }
            let cap = seq
                .size_hint()
                .unwrap_or(0)
                .min(MAX)
                .min(MAX_INITIAL_VEC_CAPACITY);
            let mut out = Vec::with_capacity(cap);
            while let Some(elem) = seq.next_element()? {
                if out.len() >= MAX {
                    return Err(serde::de::Error::custom(format!(
                        "sequence length exceeds maximum ({MAX})"
                    )));
                }
                out.push(elem);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(BoundedVecVisitor::<T, MAX>(std::marker::PhantomData))
}

struct BoundedVec<T, const MAX: usize>(Vec<T>);

impl<'de, T: Deserialize<'de>, const MAX: usize> Deserialize<'de> for BoundedVec<T, MAX> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserialize_bounded_vec::<D, T, MAX>(deserializer).map(Self)
    }
}

fn deserialize_mod_hashes<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<(String, [u8; 32])>, D::Error> {
    deserialize_bounded_vec::<D, (String, [u8; 32]), MAX_REPLAY_MOD_HASHES>(deserializer)
}

fn deserialize_frame_commands<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<ReplayCommand>, D::Error> {
    struct FrameCommandsVisitor;

    impl<'de> serde::de::Visitor<'de> for FrameCommandsVisitor {
        type Value = Vec<ReplayCommand>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(
                formatter,
                "sequence of at most {MAX_REPLAY_COMMANDS_PER_FRAME} bounded ReplayCommands"
            )
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            if let Some(hint) = seq.size_hint()
                && hint > MAX_REPLAY_COMMANDS_PER_FRAME
            {
                return Err(serde::de::Error::custom(format!(
                    "frame command count {hint} exceeds MAX_REPLAY_COMMANDS_PER_FRAME ({MAX_REPLAY_COMMANDS_PER_FRAME})"
                )));
            }
            let cap = seq
                .size_hint()
                .unwrap_or(0)
                .min(MAX_REPLAY_COMMANDS_PER_FRAME)
                .min(MAX_INITIAL_VEC_CAPACITY);
            let mut out = Vec::with_capacity(cap);
            let mut sandbox_spawn_budget = 0_usize;
            while let Some(cmd) = seq.next_element::<ReplayCommand>()? {
                if out.len() >= MAX_REPLAY_COMMANDS_PER_FRAME {
                    return Err(serde::de::Error::custom(format!(
                        "frame command count exceeds MAX_REPLAY_COMMANDS_PER_FRAME ({MAX_REPLAY_COMMANDS_PER_FRAME})"
                    )));
                }
                validate_replay_command_bounds(&cmd, &mut sandbox_spawn_budget)
                    .map_err(serde::de::Error::custom)?;
                out.push(cmd);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(FrameCommandsVisitor)
}

fn deserialize_replay_frames<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<ReplayTickFrame>, D::Error> {
    struct ReplayFramesVisitor;

    impl<'de> serde::de::Visitor<'de> for ReplayFramesVisitor {
        type Value = Vec<ReplayTickFrame>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(
                formatter,
                "at most {MAX_REPLAY_FRAMES} replay frames with at most {MAX_REPLAY_TOTAL_COMMANDS} total commands"
            )
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            if let Some(hint) = seq.size_hint()
                && hint > MAX_REPLAY_FRAMES
            {
                return Err(serde::de::Error::custom(format!(
                    "replay frames count {hint} exceeds MAX_REPLAY_FRAMES ({MAX_REPLAY_FRAMES})"
                )));
            }
            let cap = seq
                .size_hint()
                .unwrap_or(0)
                .min(MAX_REPLAY_FRAMES)
                .min(MAX_INITIAL_VEC_CAPACITY);
            let mut out = Vec::with_capacity(cap);
            let mut total_commands = 0_usize;
            let mut sandbox_spawn_budget = 0_usize;
            while let Some(frame) = seq.next_element::<ReplayTickFrame>()? {
                if out.len() >= MAX_REPLAY_FRAMES {
                    return Err(serde::de::Error::custom(format!(
                        "replay frames count exceeds MAX_REPLAY_FRAMES ({MAX_REPLAY_FRAMES})"
                    )));
                }
                total_commands = total_commands.saturating_add(frame.commands.len());
                if total_commands > MAX_REPLAY_TOTAL_COMMANDS {
                    return Err(serde::de::Error::custom(format!(
                        "replay total commands {total_commands} exceeds MAX_REPLAY_TOTAL_COMMANDS ({MAX_REPLAY_TOTAL_COMMANDS})"
                    )));
                }
                for cmd in &frame.commands {
                    validate_replay_command_bounds(cmd, &mut sandbox_spawn_budget)
                        .map_err(serde::de::Error::custom)?;
                }
                out.push(frame);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(ReplayFramesVisitor)
}

fn deserialize_replay_checkpoints<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<SimChecksums>, D::Error> {
    deserialize_bounded_vec::<D, SimChecksums, MAX_REPLAY_CHECKPOINTS>(deserializer)
}

fn deserialize_registry_transitions<'de, D, R>(deserializer: D) -> Result<Vec<(Tick, R)>, D::Error>
where
    D: serde::Deserializer<'de>,
    R: Deserialize<'de>,
{
    deserialize_bounded_vec::<D, (Tick, R), MAX_REGISTRY_TRANSITIONS>(deserializer)
}

fn deserialize_income_transitions<'de, D, Id>(
    deserializer: D,
) -> Result<Vec<(Tick, Id, u16)>, D::Error>
where
    D: serde::Deserializer<'de>,
    Id: Deserialize<'de>,
{
    deserialize_bounded_vec::<D, (Tick, Id, u16), MAX_INCOME_TRANSITIONS>(deserializer)
}

fn deserialize_exact_replay_version<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<u16, D::Error> {
    let version = u16::deserialize(deserializer)?;
    if version != REPLAY_FORMAT_VERSION {
        return Err(serde::de::Error::custom(format!(
            "unsupported .rwr version {version} (expected {REPLAY_FORMAT_VERSION})"
        )));
    }
    Ok(version)
}

fn deserialize_tree_edits<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<(Tick, TreeEdit)>, D::Error> {
    deserialize_bounded_vec::<D, (Tick, TreeEdit), MAX_TREE_EDITS>(deserializer)
}

fn deserialize_world_pending_commands<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<StampedCommand>, D::Error> {
    deserialize_bounded_vec::<D, BoundedStampedCommand, MAX_WORLD_PENDING_COMMANDS>(deserializer)
        .map(|items| items.into_iter().map(|b| b.0).collect())
}

fn deserialize_ai_difficulties<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<u8>, D::Error> {
    deserialize_bounded_vec::<D, u8, MAX_REPLAY_PLAYERS>(deserializer)
}

struct BoundedFrameCommands(Vec<ReplayCommand>);

impl<'de> Deserialize<'de> for BoundedFrameCommands {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserialize_frame_commands(deserializer).map(Self)
    }
}

fn deserialize_pending_commands<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<(Tick, Vec<ReplayCommand>)>, D::Error> {
    struct PendingCommandsVisitor;

    impl<'de> serde::de::Visitor<'de> for PendingCommandsVisitor {
        type Value = Vec<(Tick, Vec<ReplayCommand>)>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(
                formatter,
                "at most {MAX_PENDING_COMMAND_TICKS} pending command ticks"
            )
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            if let Some(hint) = seq.size_hint()
                && hint > MAX_PENDING_COMMAND_TICKS
            {
                return Err(serde::de::Error::custom(format!(
                    "save pending_commands tick count {hint} exceeds MAX_PENDING_COMMAND_TICKS ({MAX_PENDING_COMMAND_TICKS})"
                )));
            }
            let cap = seq
                .size_hint()
                .unwrap_or(0)
                .min(MAX_PENDING_COMMAND_TICKS)
                .min(MAX_INITIAL_VEC_CAPACITY);
            let mut out = Vec::with_capacity(cap);
            let mut total_cmds = 0_usize;
            let mut sandbox_spawn_budget = 0_usize;
            let mut by_tick: BTreeMap<Tick, usize> = BTreeMap::new();
            while let Some((tick, cmds)) = seq.next_element::<(Tick, BoundedFrameCommands)>()? {
                if out.len() >= MAX_PENDING_COMMAND_TICKS {
                    return Err(serde::de::Error::custom(format!(
                        "save pending_commands tick count exceeds MAX_PENDING_COMMAND_TICKS ({MAX_PENDING_COMMAND_TICKS})"
                    )));
                }
                let tick_total = by_tick.entry(tick).or_insert(0);
                *tick_total = tick_total.saturating_add(cmds.0.len());
                if *tick_total > MAX_REPLAY_COMMANDS_PER_FRAME {
                    return Err(serde::de::Error::custom(format!(
                        "save pending_commands at tick {} aggregate count {} exceeds MAX_REPLAY_COMMANDS_PER_FRAME ({MAX_REPLAY_COMMANDS_PER_FRAME})",
                        tick.0, *tick_total
                    )));
                }
                total_cmds = total_cmds.saturating_add(cmds.0.len());
                if total_cmds > MAX_PENDING_COMMANDS_TOTAL {
                    return Err(serde::de::Error::custom(format!(
                        "save pending_commands total count {total_cmds} exceeds MAX_PENDING_COMMANDS_TOTAL ({MAX_PENDING_COMMANDS_TOTAL})"
                    )));
                }
                for cmd in &cmds.0 {
                    validate_replay_command_bounds(cmd, &mut sandbox_spawn_budget)
                        .map_err(serde::de::Error::custom)?;
                }
                out.push((tick, cmds.0));
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(PendingCommandsVisitor)
}

fn deserialize_pending_respect_fog<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<(Tick, Vec<bool>)>, D::Error> {
    struct PendingFogPolicyVisitor;

    impl<'de> serde::de::Visitor<'de> for PendingFogPolicyVisitor {
        type Value = Vec<(Tick, Vec<bool>)>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(
                formatter,
                "at most {MAX_PENDING_COMMAND_TICKS} pending fog policy entries"
            )
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            if let Some(hint) = seq.size_hint()
                && hint > MAX_PENDING_COMMAND_TICKS
            {
                return Err(serde::de::Error::custom(format!(
                    "save pending_respect_fog tick count {hint} exceeds MAX_PENDING_COMMAND_TICKS ({MAX_PENDING_COMMAND_TICKS})"
                )));
            }
            let cap = seq
                .size_hint()
                .unwrap_or(0)
                .min(MAX_PENDING_COMMAND_TICKS)
                .min(MAX_INITIAL_VEC_CAPACITY);
            let mut out = Vec::with_capacity(cap);
            let mut total_flags = 0_usize;
            let mut by_tick: BTreeMap<Tick, usize> = BTreeMap::new();
            while let Some((tick, flags)) =
                seq.next_element::<(Tick, BoundedVec<bool, MAX_REPLAY_COMMANDS_PER_FRAME>)>()?
            {
                if out.len() >= MAX_PENDING_COMMAND_TICKS {
                    return Err(serde::de::Error::custom(format!(
                        "save pending_respect_fog tick count exceeds MAX_PENDING_COMMAND_TICKS ({MAX_PENDING_COMMAND_TICKS})"
                    )));
                }
                let tick_total = by_tick.entry(tick).or_insert(0);
                *tick_total = tick_total.saturating_add(flags.0.len());
                if *tick_total > MAX_REPLAY_COMMANDS_PER_FRAME {
                    return Err(serde::de::Error::custom(format!(
                        "save pending_respect_fog at tick {} aggregate count {} exceeds MAX_REPLAY_COMMANDS_PER_FRAME ({MAX_REPLAY_COMMANDS_PER_FRAME})",
                        tick.0, *tick_total
                    )));
                }
                total_flags = total_flags.saturating_add(flags.0.len());
                if total_flags > MAX_PENDING_COMMANDS_TOTAL {
                    return Err(serde::de::Error::custom(format!(
                        "save pending_respect_fog total flags {total_flags} exceeds MAX_PENDING_COMMANDS_TOTAL ({MAX_PENDING_COMMANDS_TOTAL})"
                    )));
                }
                out.push((tick, flags.0));
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(PendingFogPolicyVisitor)
}

fn deserialize_ai_commander_states<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<(PlayerId, Vec<u8>)>, D::Error> {
    struct AiStatesVisitor;

    impl<'de> serde::de::Visitor<'de> for AiStatesVisitor {
        type Value = Vec<(PlayerId, Vec<u8>)>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "at most {MAX_AI_STATE_BLOBS} AI state blobs")
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            if let Some(hint) = seq.size_hint()
                && hint > MAX_AI_STATE_BLOBS
            {
                return Err(serde::de::Error::custom(format!(
                    "save ai_commander_states count {hint} exceeds MAX_AI_STATE_BLOBS ({MAX_AI_STATE_BLOBS})"
                )));
            }
            let cap = seq.size_hint().unwrap_or(0).min(MAX_AI_STATE_BLOBS);
            let mut out = Vec::with_capacity(cap);
            while let Some((player, blob)) =
                seq.next_element::<(PlayerId, BoundedVec<u8, MAX_AI_STATE_BLOB_BYTES>)>()?
            {
                if out.len() >= MAX_AI_STATE_BLOBS {
                    return Err(serde::de::Error::custom(format!(
                        "save ai_commander_states count exceeds MAX_AI_STATE_BLOBS ({MAX_AI_STATE_BLOBS})"
                    )));
                }
                out.push((player, blob.0));
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(AiStatesVisitor)
}

fn deserialize_saved_view_groups<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<[Vec<UnitId>; 10], D::Error> {
    let bounded =
        <[BoundedVec<UnitId, MAX_SAVED_VIEW_GROUP_UNITS>; 10]>::deserialize(deserializer)?;
    Ok(bounded.map(|group| group.0))
}

fn deserialize_saved_view_area_orders<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<UnitId, Vec<PendingAreaOrder>>, D::Error> {
    struct AreaOrdersVisitor;

    impl<'de> serde::de::Visitor<'de> for AreaOrdersVisitor {
        type Value = BTreeMap<UnitId, Vec<PendingAreaOrder>>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(
                formatter,
                "at most {MAX_SAVED_VIEW_AREA_ORDER_BUILDERS} saved view area order builders"
            )
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            if let Some(hint) = map.size_hint()
                && hint > MAX_SAVED_VIEW_AREA_ORDER_BUILDERS
            {
                return Err(serde::de::Error::custom(format!(
                    "save view area_orders builder count {hint} exceeds MAX_SAVED_VIEW_AREA_ORDER_BUILDERS ({MAX_SAVED_VIEW_AREA_ORDER_BUILDERS})"
                )));
            }
            let mut out = BTreeMap::new();
            let mut seen_builders = 0_usize;
            let mut total_orders = 0_usize;
            while let Some((builder, orders)) = map.next_entry::<UnitId, BoundedVec<
                PendingAreaOrder,
                MAX_SAVED_VIEW_AREA_ORDERS_PER_BUILDER,
            >>()? {
                seen_builders = seen_builders.saturating_add(1);
                if seen_builders > MAX_SAVED_VIEW_AREA_ORDER_BUILDERS {
                    return Err(serde::de::Error::custom(format!(
                        "save view area_orders builder count exceeds MAX_SAVED_VIEW_AREA_ORDER_BUILDERS ({MAX_SAVED_VIEW_AREA_ORDER_BUILDERS})"
                    )));
                }
                total_orders = total_orders.saturating_add(orders.0.len());
                if total_orders > MAX_SAVED_VIEW_AREA_ORDERS_TOTAL {
                    return Err(serde::de::Error::custom(format!(
                        "save view total area_orders count {total_orders} exceeds MAX_SAVED_VIEW_AREA_ORDERS_TOTAL ({MAX_SAVED_VIEW_AREA_ORDERS_TOTAL})"
                    )));
                }
                out.insert(builder, orders.0);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_map(AreaOrdersVisitor)
}

/// Serializable subset of [`SimCommand`] recorded inside `.rwr` replays and `.rws` saves.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ReplayCommand {
    /// Standard lockstep player command (`rw_types::StampedCommand`).
    Stamped(#[serde(deserialize_with = "deserialize_bounded_stamped_command")] StampedCommand),
    /// Smooth mid-flight route refinement.
    RefineRoute {
        /// Issuing team.
        team: TeamId,
        /// Active order identifier.
        order_id: OrderId,
        /// Specific units to refine.
        #[serde(deserialize_with = "deserialize_command_units")]
        units: Vec<UnitId>,
        /// Refined waypoints.
        #[serde(deserialize_with = "deserialize_command_waypoints")]
        waypoints: Vec<Vec2Fx>,
        /// Tactical route policy.
        policy: RoutePolicy,
    },
    /// Upgrade structure to `target_type`.
    UpgradeStructure {
        /// Owning team.
        team: TeamId,
        /// Structure handle.
        structure: UnitId,
        /// Target prototype ID.
        target_type: UnitTypeId,
    },
    /// Revert a specialized T3 structure.
    RevertStructure {
        /// Owning team.
        team: TeamId,
        /// Structure handle.
        structure: UnitId,
    },
    /// Sell a friendly structure.
    SellStructure {
        /// Owning team.
        team: TeamId,
        /// Structure handle.
        structure: UnitId,
    },
    /// Configure factory rally mode (`0` = `Move`, `1` = `AttackMove`, `2` = `Patrol`).
    SetRallyMode {
        /// Owning team.
        team: TeamId,
        /// Factory handle.
        factory: UnitId,
        /// Rally world coordinate.
        destination: Vec2Fx,
        /// Rally mode tag (`0`/`1`/`2`).
        mode: u8,
    },
    /// Configure factory rally point targeting a live friendly unit (guard or board transport).
    SetRallyTarget {
        /// Owning team.
        team: TeamId,
        /// Factory handle.
        factory: UnitId,
        /// Friendly target unit handle.
        target: UnitId,
    },
    /// Queue nuclear missile construction.
    QueueNukeMissile {
        /// Owning team.
        team: TeamId,
        /// Nuke silo handle.
        silo: UnitId,
        /// Missile count.
        count: u16,
    },
    /// Queue anti-nuke interceptor construction.
    QueueAntiNuke {
        /// Owning team.
        team: TeamId,
        /// Anti-nuke launcher handle.
        launcher: UnitId,
        /// Interceptor count.
        count: u16,
    },
    /// Toggle submarine submerge state.
    SetSubmerged {
        /// Owning team.
        team: TeamId,
        /// Submarine handles.
        #[serde(deserialize_with = "deserialize_command_units")]
        units: Vec<UnitId>,
        /// Target submerge state.
        submerged: bool,
    },
    /// Deterministic sandbox unit spawn.
    SandboxSpawnUnit {
        /// Owning team.
        team: TeamId,
        /// Unit prototype ID.
        unit_type: UnitTypeId,
        /// World position.
        pos: Vec2Fx,
        /// Number of copies.
        count: u16,
    },
    /// Deterministic sandbox credit delta.
    SandboxGrantCredits {
        /// Target team.
        team: TeamId,
        /// Signed credit delta.
        delta: i32,
    },
    /// Coordinated squad movement preserving explicit [`Formation`] and routing policy.
    MoveSquad {
        /// Issuing team.
        team: TeamId,
        /// Order identifier (bindable by [`Self::RefineRoute`]).
        order_id: OrderId,
        /// Optional squad identifier.
        squad_id: Option<SquadId>,
        /// Target unit handles.
        #[serde(deserialize_with = "deserialize_command_units")]
        units: Vec<UnitId>,
        /// World-space destination.
        destination: Vec2Fx,
        /// Tactical routing policy.
        policy: RoutePolicy,
        /// Squad formation geometry.
        formation: Formation,
        /// Append to existing waypoint queue when `true`.
        queued: bool,
    },
    /// Strategic AI directive update emitted by Loop 3.
    AiDirectiveUpdate {
        /// Target team.
        team: TeamId,
        /// Macro posture.
        posture: AiPosture,
        /// Preferred focus-fire priority.
        target_priority: TargetPriority,
        /// Optional primary attack sector coordinate.
        attack_sector: Option<TilePos>,
        /// Optional primary defense sector coordinate.
        defend_sector: Option<TilePos>,
        /// Optional preferred movement domain.
        preferred_domain: Option<MoveDomain>,
        /// Simulation tick when this directive was applied.
        updated_tick: Tick,
    },
    /// Sandbox: instantly complete construction or upgrade on `unit`.
    SandboxCompleteConstruction {
        /// Structure handle.
        unit: UnitId,
    },
    /// Sandbox: destroy a unit immediately.
    SandboxDestroyUnit {
        /// Target unit handle.
        unit: UnitId,
    },
    /// Sandbox: transfer ownership of a unit to `new_team`.
    SandboxSetTeam {
        /// Target unit handle.
        unit: UnitId,
        /// Destination team.
        new_team: TeamId,
    },
    /// Sandbox: toggle full map fog reveal for `team`.
    SandboxRevealFog {
        /// Target team.
        team: TeamId,
        /// `true` to disable shroud/fog for `team`.
        enabled: bool,
    },
    /// Sandbox: directly override HP and optional shield on a unit.
    SandboxSetHealth {
        /// Target unit handle.
        unit: UnitId,
        /// New hit points (clamped to `[1, max_hp]`).
        hp: i32,
        /// Optional new shield value (clamped to `[0, max_shield]`).
        shield: Option<i32>,
    },
    /// Sandbox: immediately stock stored nuclear warheads or anti-nuke interceptors.
    SandboxStockpileOrdnance {
        /// Silo or anti-nuke handle.
        unit: UnitId,
        /// Number of warheads/interceptors to add.
        count: u16,
    },
    /// Install, upgrade, or reclaim a specific Modular Spider mounting slot (`0..6`).
    ModularSlotAction {
        /// Owning team.
        team: TeamId,
        /// Modular Spider handle.
        spider: UnitId,
        /// Target mounting slot index (`0..6`).
        slot_index: u8,
        /// Slot installation, upgrade, or reclaim operation.
        action: ModularSlotAction,
    },
    /// Sandbox: kill all units within `radius` of `pos` (triggering normal death effects/nukes).
    SandboxKillAt {
        /// Center world coordinate.
        pos: Vec2Fx,
        /// Effect radius in tiles.
        radius: Fixed,
    },
    /// Sandbox: silently delete all units within `radius` of `pos` without death explosions or wrecks.
    SandboxDeleteAt {
        /// Center world coordinate.
        pos: Vec2Fx,
        /// Effect radius in tiles.
        radius: Fixed,
    },
    /// Sandbox: clone the unit nearest `pos` `count` times for the same team.
    SandboxCloneAt {
        /// Search coordinate.
        pos: Vec2Fx,
        /// Number of copies to create (`>= 1`).
        count: u16,
    },
    /// Sandbox: instantly complete construction, upgrades, and production queues near `pos`.
    SandboxFinishQueueAt {
        /// Center world coordinate.
        pos: Vec2Fx,
        /// Effect radius in tiles.
        radius: Fixed,
    },
    /// Sandbox: immediately drop a nuclear detonation at `pos` attributed to `team`.
    SandboxDropNuke {
        /// World-space detonation coordinate.
        pos: Vec2Fx,
        /// Attributing team (receives impact fog reveal).
        team: TeamId,
    },
    /// Sandbox: toggle god-mode invincibility for `team` (`None` = all teams).
    SandboxSetInvincible {
        /// Target team, or `None` to apply to every team.
        team: Option<TeamId>,
        /// `true` to make units immune to damage.
        enabled: bool,
    },
    /// Sandbox: freeze AI actions for `team` (`None` = all teams) for `ticks` (`0` = unfreeze, `u32::MAX` = indefinite).
    SandboxSetFreezeAi {
        /// Target team, or `None` to apply to every team.
        team: Option<TeamId>,
        /// Duration in `60 Hz` ticks (`0` = unfreeze, `u32::MAX` = indefinite freeze).
        ticks: u32,
    },
    /// Sandbox: transfer all units within `radius` of `pos` to `new_team`.
    SandboxSetUnitTeamAt {
        /// Center world coordinate.
        pos: Vec2Fx,
        /// Effect radius in tiles.
        radius: Fixed,
        /// Destination team.
        new_team: TeamId,
    },
    /// Deterministic sandbox/starting-force unit spawn preserving an explicit owning [`PlayerId`].
    /// (`owner: None` stays on [`Self::SandboxSpawnUnit`].)
    SandboxSpawnUnitOwned {
        /// Owning team.
        team: TeamId,
        /// Explicit owning player slot.
        owner: PlayerId,
        /// Unit prototype ID.
        unit_type: UnitTypeId,
        /// World position.
        pos: Vec2Fx,
        /// Number of copies.
        count: u16,
    },
    /// World-owned command enqueued via `SimWorld::queue_command` at the enclosing frame's tick
    /// so queued commands spanning intermediate checkpoints reproduce bit-identically.
    EnqueuePending(
        #[serde(deserialize_with = "deserialize_bounded_stamped_command")] StampedCommand,
    ),
    /// Team-scoped cancel of an in-progress structure upgrade (`discriminant 31`).
    CancelUpgrade {
        /// Owning team.
        team: TeamId,
        /// Structure handle.
        structure: UnitId,
    },
    /// Team-scoped cancel of an under-construction structure (`discriminant 32`).
    CancelConstruction {
        /// Owning team.
        team: TeamId,
        /// Structure handle.
        structure: UnitId,
    },
    /// Team-scoped repair order with explicit Shift-queue control (`discriminant 33`).
    RepairQueued {
        /// Owning team.
        team: TeamId,
        /// Builder unit handles.
        #[serde(deserialize_with = "deserialize_command_units")]
        builders: Vec<UnitId>,
        /// Damaged friendly unit or structure handle.
        target: UnitId,
        /// Append behind existing orders when `true`.
        queued: bool,
    },
    /// Team-scoped reclaim order with explicit Shift-queue control (`discriminant 34`).
    ReclaimQueued {
        /// Owning team.
        team: TeamId,
        /// Builder unit handles.
        #[serde(deserialize_with = "deserialize_command_units")]
        builders: Vec<UnitId>,
        /// Target world-space reclaim coordinate.
        point: Vec2Fx,
        /// Append behind existing orders when `true`.
        queued: bool,
    },
    /// Team-scoped guard order with explicit Shift-queue control (`discriminant 35`).
    GuardQueued {
        /// Owning team.
        team: TeamId,
        /// Escorting unit handles.
        #[serde(deserialize_with = "deserialize_command_units")]
        units: Vec<UnitId>,
        /// Friendly target unit handle.
        target: UnitId,
        /// Append behind existing orders when `true`.
        queued: bool,
    },
    /// Team-scoped load-transport order with explicit Shift-queue control (`discriminant 36`).
    LoadTransportQueued {
        /// Owning team.
        team: TeamId,
        /// Transport unit handle.
        transport: UnitId,
        /// Passenger unit handles.
        #[serde(deserialize_with = "deserialize_command_units")]
        passengers: Vec<UnitId>,
        /// Append behind existing orders when `true`.
        queued: bool,
    },
    /// Team-scoped unload-transport order with explicit Shift-queue control (`discriminant 37`).
    UnloadTransportQueued {
        /// Owning team.
        team: TeamId,
        /// Transport unit handle.
        transport: UnitId,
        /// Drop-zone world coordinate.
        destination: Vec2Fx,
        /// Append behind existing orders when `true`.
        queued: bool,
    },
    /// Apply the stock editor brush to a world point.
    SandboxBrush {
        /// Brush center.
        pos: Vec2Fx,
        /// Selected operation.
        tool: rw_types::SandboxBrush,
    },
    /// Cycle one player's alliance without changing ownership.
    SandboxCycleAlliance {
        /// Selected player.
        player: PlayerId,
    },
}

impl ReplayCommand {
    /// Returns `true` if this command is a privileged Sandbox cheat/editor command.
    #[must_use]
    pub const fn is_sandbox_command(&self) -> bool {
        matches!(
            self,
            Self::SandboxSpawnUnit { .. }
                | Self::SandboxSpawnUnitOwned { .. }
                | Self::SandboxGrantCredits { .. }
                | Self::SandboxCompleteConstruction { .. }
                | Self::SandboxDestroyUnit { .. }
                | Self::SandboxSetTeam { .. }
                | Self::SandboxRevealFog { .. }
                | Self::SandboxSetHealth { .. }
                | Self::SandboxStockpileOrdnance { .. }
                | Self::SandboxKillAt { .. }
                | Self::SandboxDeleteAt { .. }
                | Self::SandboxCloneAt { .. }
                | Self::SandboxFinishQueueAt { .. }
                | Self::SandboxDropNuke { .. }
                | Self::SandboxSetInvincible { .. }
                | Self::SandboxSetFreezeAi { .. }
                | Self::SandboxBrush { .. }
                | Self::SandboxCycleAlliance { .. }
                | Self::SandboxSetUnitTeamAt { .. }
        )
    }

    /// Converts this recorded command into a live [`SimCommand`] for [`SimWorld::step`].
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "1:1 deterministic mapping across all ReplayCommand variants"
    )]
    pub fn to_sim_command(&self) -> SimCommand {
        match self {
            Self::Stamped(sc) | Self::EnqueuePending(sc) => SimCommand::from(sc.clone()),
            Self::RefineRoute {
                team,
                order_id,
                units,
                waypoints,
                policy,
            } => SimCommand::RefineRoute {
                team: *team,
                order_id: *order_id,
                units: units.clone(),
                waypoints: waypoints.clone(),
                policy: *policy,
            },
            Self::UpgradeStructure {
                team,
                structure,
                target_type,
            } => SimCommand::UpgradeStructure {
                team: *team,
                structure: *structure,
                target_type: *target_type,
            },
            Self::RevertStructure { team, structure } => SimCommand::RevertStructure {
                team: *team,
                structure: *structure,
            },
            Self::SellStructure { team, structure } => SimCommand::SellStructure {
                team: *team,
                structure: *structure,
            },
            Self::SetRallyMode {
                team,
                factory,
                destination,
                mode,
            } => SimCommand::SetRallyMode {
                team: *team,
                factory: *factory,
                destination: *destination,
                mode: match mode {
                    1 => RallyMode::AttackMove,
                    2 => RallyMode::Patrol,
                    _ => RallyMode::Move,
                },
            },
            Self::SetRallyTarget {
                team,
                factory,
                target,
            } => SimCommand::SetRallyTarget {
                team: *team,
                factory: *factory,
                target: *target,
            },
            Self::QueueNukeMissile { team, silo, count } => SimCommand::QueueNukeMissile {
                team: *team,
                silo: *silo,
                count: *count,
            },
            Self::QueueAntiNuke {
                team,
                launcher,
                count,
            } => SimCommand::QueueAntiNuke {
                team: *team,
                launcher: *launcher,
                count: *count,
            },
            Self::SetSubmerged {
                team,
                units,
                submerged,
            } => SimCommand::SetSubmerged {
                team: *team,
                units: units.clone(),
                submerged: *submerged,
            },
            Self::SandboxSpawnUnit {
                team,
                unit_type,
                pos,
                count,
            } => SimCommand::SandboxSpawnUnit {
                team: *team,
                owner: None,
                unit_type: *unit_type,
                pos: *pos,
                count: *count,
            },
            Self::SandboxSpawnUnitOwned {
                team,
                owner,
                unit_type,
                pos,
                count,
            } => SimCommand::SandboxSpawnUnit {
                team: *team,
                owner: Some(*owner),
                unit_type: *unit_type,
                pos: *pos,
                count: *count,
            },
            Self::SandboxGrantCredits { team, delta } => SimCommand::SandboxGrantCredits {
                team: *team,
                delta: *delta,
            },
            Self::MoveSquad {
                team,
                order_id,
                squad_id,
                units,
                destination,
                policy,
                formation,
                queued,
            } => SimCommand::MoveSquad {
                team: *team,
                order_id: *order_id,
                squad_id: *squad_id,
                units: units.clone(),
                destination: *destination,
                policy: *policy,
                formation: *formation,
                queued: *queued,
            },
            Self::AiDirectiveUpdate {
                team,
                posture,
                target_priority,
                attack_sector,
                defend_sector,
                preferred_domain,
                updated_tick,
            } => SimCommand::AiDirectiveUpdate {
                team: *team,
                directive: AiDirective {
                    posture: *posture,
                    target_priority: *target_priority,
                    attack_sector: *attack_sector,
                    defend_sector: *defend_sector,
                    preferred_domain: *preferred_domain,
                    updated_tick: *updated_tick,
                },
            },
            Self::SandboxCompleteConstruction { unit } => {
                SimCommand::SandboxCompleteConstruction { unit: *unit }
            }
            Self::SandboxDestroyUnit { unit } => SimCommand::SandboxDestroyUnit { unit: *unit },
            Self::SandboxSetTeam { unit, new_team } => SimCommand::SandboxSetTeam {
                unit: *unit,
                new_team: *new_team,
            },
            Self::SandboxRevealFog { team, enabled } => SimCommand::SandboxRevealFog {
                team: *team,
                enabled: *enabled,
            },
            Self::SandboxSetHealth { unit, hp, shield } => SimCommand::SandboxSetHealth {
                unit: *unit,
                hp: *hp,
                shield: *shield,
            },
            Self::SandboxStockpileOrdnance { unit, count } => {
                SimCommand::SandboxStockpileOrdnance {
                    unit: *unit,
                    count: *count,
                }
            }
            Self::ModularSlotAction {
                team,
                spider,
                slot_index,
                action,
            } => SimCommand::ModularSlotAction {
                team: *team,
                spider: *spider,
                slot_index: *slot_index,
                action: *action,
            },
            Self::SandboxKillAt { pos, radius } => SimCommand::SandboxKillAt {
                pos: *pos,
                radius: *radius,
            },
            Self::SandboxDeleteAt { pos, radius } => SimCommand::SandboxDeleteAt {
                pos: *pos,
                radius: *radius,
            },
            Self::SandboxCloneAt { pos, count } => SimCommand::SandboxCloneAt {
                pos: *pos,
                count: *count,
            },
            Self::SandboxFinishQueueAt { pos, radius } => SimCommand::SandboxFinishQueueAt {
                pos: *pos,
                radius: *radius,
            },
            Self::SandboxDropNuke { pos, team } => SimCommand::SandboxDropNuke {
                pos: *pos,
                team: *team,
            },
            Self::SandboxSetInvincible { team, enabled } => SimCommand::SandboxSetInvincible {
                team: *team,
                enabled: *enabled,
            },
            Self::SandboxSetFreezeAi { team, ticks } => SimCommand::SandboxSetFreezeAi {
                team: *team,
                ticks: *ticks,
            },
            Self::SandboxBrush { pos, tool } => SimCommand::SandboxBrush {
                pos: *pos,
                tool: *tool,
            },
            Self::SandboxCycleAlliance { player } => {
                SimCommand::SandboxCycleAlliance { player: *player }
            }
            Self::SandboxSetUnitTeamAt {
                pos,
                radius,
                new_team,
            } => SimCommand::SandboxSetUnitTeamAt {
                pos: *pos,
                radius: *radius,
                new_team: *new_team,
            },
            Self::CancelUpgrade { team, structure } => SimCommand::CancelUpgrade {
                team: *team,
                structure: *structure,
            },
            Self::CancelConstruction { team, structure } => SimCommand::CancelConstruction {
                team: *team,
                structure: *structure,
            },
            Self::RepairQueued {
                team,
                builders,
                target,
                queued,
            } => SimCommand::RepairQueued {
                team: *team,
                builders: builders.clone(),
                target: *target,
                queued: *queued,
            },
            Self::ReclaimQueued {
                team,
                builders,
                point,
                queued,
            } => SimCommand::ReclaimQueued {
                team: *team,
                builders: builders.clone(),
                point: *point,
                queued: *queued,
            },
            Self::GuardQueued {
                team,
                units,
                target,
                queued,
            } => SimCommand::GuardQueued {
                team: *team,
                units: units.clone(),
                target: *target,
                queued: *queued,
            },
            Self::LoadTransportQueued {
                team,
                transport,
                passengers,
                queued,
            } => SimCommand::LoadTransportQueued {
                team: *team,
                transport: *transport,
                passengers: passengers.clone(),
                queued: *queued,
            },
            Self::UnloadTransportQueued {
                team,
                transport,
                destination,
                queued,
            } => SimCommand::UnloadTransportQueued {
                team: *team,
                transport: *transport,
                destination: *destination,
                queued: *queued,
            },
        }
    }

    /// Converts any live [`SimCommand`] into a `.rwr`/`.rws`-recordable [`ReplayCommand`].
    ///
    /// Commands represented via [`ReplayCommand::Stamped`] use `(tick, player, sequence)` (or
    /// `SimCommand::Player`'s / `SimCommand::TeamPing`'s explicit `player` slot).
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "1:1 deterministic mapping across all SimCommand variants"
    )]
    pub fn from_sim_command(
        tick: Tick,
        _player: PlayerId,
        sequence: u32,
        cmd: &SimCommand,
    ) -> Self {
        match cmd {
            SimCommand::Player { player, command } => Self::Stamped(StampedCommand {
                tick,
                player: *player,
                sequence,
                command: command.clone(),
            }),
            SimCommand::MoveSquad {
                team,
                order_id,
                squad_id,
                units,
                destination,
                policy,
                formation,
                queued,
            } => Self::MoveSquad {
                team: *team,
                order_id: *order_id,
                squad_id: *squad_id,
                units: units.clone(),
                destination: *destination,
                policy: *policy,
                formation: *formation,
                queued: *queued,
            },
            SimCommand::RefineRoute {
                team,
                order_id,
                units,
                waypoints,
                policy,
            } => Self::RefineRoute {
                team: *team,
                order_id: *order_id,
                units: units.clone(),
                waypoints: waypoints.clone(),
                policy: *policy,
            },
            SimCommand::UpgradeStructure {
                team,
                structure,
                target_type,
            } => Self::UpgradeStructure {
                team: *team,
                structure: *structure,
                target_type: *target_type,
            },
            SimCommand::RevertStructure { team, structure } => Self::RevertStructure {
                team: *team,
                structure: *structure,
            },
            SimCommand::SellStructure { team, structure } => Self::SellStructure {
                team: *team,
                structure: *structure,
            },
            SimCommand::CancelUpgrade { team, structure } => Self::CancelUpgrade {
                team: *team,
                structure: *structure,
            },
            SimCommand::CancelConstruction { team, structure } => Self::CancelConstruction {
                team: *team,
                structure: *structure,
            },
            SimCommand::RepairQueued {
                team,
                builders,
                target,
                queued,
            } => Self::RepairQueued {
                team: *team,
                builders: builders.clone(),
                target: *target,
                queued: *queued,
            },
            SimCommand::ReclaimQueued {
                team,
                builders,
                point,
                queued,
            } => Self::ReclaimQueued {
                team: *team,
                builders: builders.clone(),
                point: *point,
                queued: *queued,
            },
            SimCommand::SetRallyMode {
                team,
                factory,
                destination,
                mode,
            } => Self::SetRallyMode {
                team: *team,
                factory: *factory,
                destination: *destination,
                mode: match mode {
                    RallyMode::Move => 0,
                    RallyMode::AttackMove => 1,
                    RallyMode::Patrol => 2,
                },
            },
            SimCommand::SetRallyTarget {
                team,
                factory,
                target,
            } => Self::SetRallyTarget {
                team: *team,
                factory: *factory,
                target: *target,
            },
            SimCommand::TeamPing {
                player,
                point,
                kind,
                ..
            } => Self::Stamped(StampedCommand {
                tick,
                player: *player,
                sequence,
                command: PlayerCommand::TeamPing {
                    point: *point,
                    kind: *kind,
                },
            }),
            SimCommand::GuardQueued {
                team,
                units,
                target,
                queued,
            } => Self::GuardQueued {
                team: *team,
                units: units.clone(),
                target: *target,
                queued: *queued,
            },
            SimCommand::LoadTransportQueued {
                team,
                transport,
                passengers,
                queued,
            } => Self::LoadTransportQueued {
                team: *team,
                transport: *transport,
                passengers: passengers.clone(),
                queued: *queued,
            },
            SimCommand::UnloadTransportQueued {
                team,
                transport,
                destination,
                queued,
            } => Self::UnloadTransportQueued {
                team: *team,
                transport: *transport,
                destination: *destination,
                queued: *queued,
            },
            SimCommand::QueueNukeMissile { team, silo, count } => Self::QueueNukeMissile {
                team: *team,
                silo: *silo,
                count: *count,
            },
            SimCommand::QueueAntiNuke {
                team,
                launcher,
                count,
            } => Self::QueueAntiNuke {
                team: *team,
                launcher: *launcher,
                count: *count,
            },
            SimCommand::SetSubmerged {
                team,
                units,
                submerged,
            } => Self::SetSubmerged {
                team: *team,
                units: units.clone(),
                submerged: *submerged,
            },
            SimCommand::AiDirectiveUpdate { team, directive } => Self::AiDirectiveUpdate {
                team: *team,
                posture: directive.posture,
                target_priority: directive.target_priority,
                attack_sector: directive.attack_sector,
                defend_sector: directive.defend_sector,
                preferred_domain: directive.preferred_domain,
                updated_tick: directive.updated_tick,
            },
            SimCommand::SandboxSpawnUnit {
                team,
                owner: Some(owner),
                unit_type,
                pos,
                count,
            } => Self::SandboxSpawnUnitOwned {
                team: *team,
                owner: *owner,
                unit_type: *unit_type,
                pos: *pos,
                count: *count,
            },
            SimCommand::SandboxSpawnUnit {
                team,
                owner: None,
                unit_type,
                pos,
                count,
            } => Self::SandboxSpawnUnit {
                team: *team,
                unit_type: *unit_type,
                pos: *pos,
                count: *count,
            },
            SimCommand::SandboxDestroyUnit { unit } => Self::SandboxDestroyUnit { unit: *unit },
            SimCommand::SandboxGrantCredits { team, delta } => Self::SandboxGrantCredits {
                team: *team,
                delta: *delta,
            },
            SimCommand::SandboxSetTeam { unit, new_team } => Self::SandboxSetTeam {
                unit: *unit,
                new_team: *new_team,
            },
            SimCommand::SandboxRevealFog { team, enabled } => Self::SandboxRevealFog {
                team: *team,
                enabled: *enabled,
            },
            SimCommand::SandboxSetHealth { unit, hp, shield } => Self::SandboxSetHealth {
                unit: *unit,
                hp: *hp,
                shield: *shield,
            },
            SimCommand::SandboxCompleteConstruction { unit } => {
                Self::SandboxCompleteConstruction { unit: *unit }
            }
            SimCommand::SandboxStockpileOrdnance { unit, count } => {
                Self::SandboxStockpileOrdnance {
                    unit: *unit,
                    count: *count,
                }
            }
            SimCommand::ModularSlotAction {
                team,
                spider,
                slot_index,
                action,
            } => Self::ModularSlotAction {
                team: *team,
                spider: *spider,
                slot_index: *slot_index,
                action: *action,
            },
            SimCommand::SandboxKillAt { pos, radius } => Self::SandboxKillAt {
                pos: *pos,
                radius: *radius,
            },
            SimCommand::SandboxDeleteAt { pos, radius } => Self::SandboxDeleteAt {
                pos: *pos,
                radius: *radius,
            },
            SimCommand::SandboxCloneAt { pos, count } => Self::SandboxCloneAt {
                pos: *pos,
                count: *count,
            },
            SimCommand::SandboxFinishQueueAt { pos, radius } => Self::SandboxFinishQueueAt {
                pos: *pos,
                radius: *radius,
            },
            SimCommand::SandboxDropNuke { pos, team } => Self::SandboxDropNuke {
                pos: *pos,
                team: *team,
            },
            SimCommand::SandboxSetInvincible { team, enabled } => Self::SandboxSetInvincible {
                team: *team,
                enabled: *enabled,
            },
            SimCommand::SandboxSetFreezeAi { team, ticks } => Self::SandboxSetFreezeAi {
                team: *team,
                ticks: *ticks,
            },
            SimCommand::SandboxBrush { pos, tool } => Self::SandboxBrush {
                pos: *pos,
                tool: *tool,
            },
            SimCommand::SandboxCycleAlliance { player } => {
                Self::SandboxCycleAlliance { player: *player }
            }
            SimCommand::SandboxSetUnitTeamAt {
                pos,
                radius,
                new_team,
            } => Self::SandboxSetUnitTeamAt {
                pos: *pos,
                radius: *radius,
                new_team: *new_team,
            },
        }
    }
}

impl From<StampedCommand> for ReplayCommand {
    fn from(cmd: StampedCommand) -> Self {
        Self::Stamped(cmd)
    }
}

/// Metadata header stored at the start of every `.rwr` replay file.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ReplayHeader {
    /// Format version (`REPLAY_FORMAT_VERSION`).
    #[serde(deserialize_with = "deserialize_exact_replay_version")]
    pub version: u16,
    /// Master deterministic `64`-bit RNG seed.
    pub seed: u64,
    /// Map BLAKE3 digest.
    pub map_hash: [u8; 32],
    /// Baked mod registry BLAKE3 digest.
    pub mod_registry_hash: [u8; 32],
    /// Per-mod `(mod_id, bundle_hash)` list active during recording.
    #[serde(deserialize_with = "deserialize_mod_hashes")]
    pub mod_hashes: Vec<(String, [u8; 32])>,
    /// Full match configuration (players, fog, starting credits, biome, income mult).
    pub config: MatchConfig,
    /// Total number of simulated `60 Hz` ticks recorded.
    pub total_ticks: u64,
    /// Periodic checksum checkpoint cadence in ticks.
    pub checkpoint_interval: u64,
    /// Optional world rule override relative to resolved `config.mode_rules` (`None` when equal).
    pub world_rules: Option<SavedWorldRules>,
}

/// Sparse command frame for a single tick in a `.rwr` replay.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ReplayTickFrame {
    /// Simulation tick when `commands` execute.
    pub tick: Tick,
    /// Deterministically ordered commands executed at `tick`.
    #[serde(deserialize_with = "deserialize_frame_commands")]
    pub commands: Vec<ReplayCommand>,
}

/// Complete compact `.rwr` replay artifact containing header, tree edits, sparse commands,
/// checkpoints, and deterministic mid-match state transitions (e.g. sandbox hot-reloads or
/// income multiplier changes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayFile {
    /// Match metadata and deterministic bootstrap header.
    pub header: ReplayHeader,
    /// Ordered out-of-tick destructible-tree spawn/damage edits.
    #[serde(deserialize_with = "deserialize_tree_edits")]
    pub tree_edits: Vec<(Tick, TreeEdit)>,
    /// Non-empty per-tick command frames sorted strictly by ascending tick.
    #[serde(deserialize_with = "deserialize_replay_frames")]
    pub frames: Vec<ReplayTickFrame>,
    /// Periodic and terminal [`SimChecksums`] checkpoints for integrity/desync verification.
    #[serde(deserialize_with = "deserialize_replay_checkpoints")]
    pub checkpoints: Vec<SimChecksums>,
    /// Initial [`BakedRegistry`] active at tick `0` whenever at least one mid-match hot-reload
    /// transition occurred (`None` for standard non-reloaded matches).
    pub initial_registry: Option<BakedRegistry>,
    /// Ordered `(tick, registry)` hot-reload transitions applied deterministically at `tick`.
    #[serde(deserialize_with = "deserialize_registry_transitions")]
    pub registry_transitions: Vec<(Tick, BakedRegistry)>,
    /// Ordered `(tick, team, multiplier_pct)` income-multiplier transitions applied at `tick`.
    #[serde(deserialize_with = "deserialize_income_transitions")]
    pub income_multiplier_transitions: Vec<(Tick, TeamId, u16)>,
    /// Ordered `(tick, player, multiplier_pct)` per-player income-multiplier transitions
    /// applied deterministically at `tick` without modifying allied teammates.
    #[serde(deserialize_with = "deserialize_income_transitions")]
    pub player_income_multiplier_transitions: Vec<(Tick, PlayerId, u16)>,
}

type TreeEdits = Vec<(Tick, TreeEdit)>;

fn encode_v1_envelope(
    magic: [u8; 4],
    payload: &impl Serialize,
    kind: &str,
) -> Result<Vec<u8>, NetError> {
    let body = postcard::to_stdvec(payload).map_err(|e| NetError::Codec(e.to_string()))?;
    let total_len = magic
        .len()
        .saturating_add(body.len())
        .saturating_add(ENVELOPE_FOOTER_LEN);
    if total_len as u64 > MAX_REPLAY_FILE_BYTES {
        return Err(NetError::InvalidFrame(format!(
            "{kind} payload {total_len} bytes exceeds MAX_REPLAY_FILE_BYTES ({MAX_REPLAY_FILE_BYTES})"
        )));
    }
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&magic);
    out.extend_from_slice(&body);
    let digest = blake3::hash(&out);
    out.extend_from_slice(digest.as_bytes());
    Ok(out)
}

fn verify_v1_envelope_body<'a>(
    bytes: &'a [u8],
    expected_magic: [u8; 4],
    expected_version: u16,
    kind: &str,
) -> Result<&'a [u8], NetError> {
    if bytes.len() as u64 > MAX_REPLAY_FILE_BYTES {
        return Err(NetError::InvalidFrame(format!(
            "{kind} payload {} bytes exceeds MAX_REPLAY_FILE_BYTES ({MAX_REPLAY_FILE_BYTES})",
            bytes.len()
        )));
    }
    let Some(magic) = bytes.get(..expected_magic.len()) else {
        return Err(NetError::InvalidFrame(format!(
            "{kind} file too short for magic header"
        )));
    };
    if magic != expected_magic.as_slice() {
        return Err(NetError::InvalidFrame(format!(
            "invalid {kind} magic header"
        )));
    }
    let min_len = expected_magic.len() + 1 + ENVELOPE_FOOTER_LEN;
    if bytes.len() < min_len {
        return Err(NetError::InvalidFrame(format!(
            "{kind} file too short ({} bytes, minimum {min_len} for v1 envelope and 32-byte BLAKE3 footer)",
            bytes.len()
        )));
    }
    let (content, footer) = bytes.split_at(bytes.len() - ENVELOPE_FOOTER_LEN);
    if blake3::hash(content).as_bytes() != footer {
        return Err(NetError::InvalidFrame(format!(
            "{kind} BLAKE3 integrity footer mismatch"
        )));
    }
    let body = &content[expected_magic.len()..];
    let (version, after_ver) = postcard::take_from_bytes::<u16>(body)
        .map_err(|e| NetError::InvalidFrame(format!("invalid {kind} version prefix: {e}")))?;
    let consumed = body.len().saturating_sub(after_ver.len());
    if version != expected_version || consumed != 1 || body.first() != Some(&1_u8) {
        return Err(NetError::InvalidFrame(format!(
            "unsupported {kind} version {version} (expected canonical v{expected_version})"
        )));
    }
    Ok(body)
}

fn decode_v1_body<'a, T: Deserialize<'a>>(body: &'a [u8], kind: &str) -> Result<T, NetError> {
    let (value, remainder): (T, &[u8]) =
        postcard::take_from_bytes(body).map_err(|e| map_postcard_decode_err(&e, kind))?;
    if !remainder.is_empty() {
        return Err(NetError::InvalidFrame(format!(
            "trailing {} byte(s) after {kind} payload",
            remainder.len()
        )));
    }
    Ok(value)
}

fn verify_nested_replay_version_canonical(body: &[u8]) -> Result<(), NetError> {
    // Leading `MatchSave` fields in postcard wire order:
    // `version: u16` (already verified as canonical 1-byte `0x01`),
    // `save_name: String`, `saved_at_unix_s: u64`, then `replay.header.version: u16`.
    let after_ver = body.get(1..).ok_or_else(|| {
        NetError::InvalidFrame(String::from("save body truncated after outer version"))
    })?;
    let (_, after_name) = postcard::take_from_bytes::<&str>(after_ver)
        .map_err(|e| map_postcard_decode_err(&e, "save"))?;
    let (_, after_ts) = postcard::take_from_bytes::<u64>(after_name)
        .map_err(|e| map_postcard_decode_err(&e, "save"))?;
    let (nested_ver, after_nested_ver) = postcard::take_from_bytes::<u16>(after_ts)
        .map_err(|e| NetError::InvalidFrame(format!("invalid nested .rwr version prefix: {e}")))?;
    let consumed = after_ts.len().saturating_sub(after_nested_ver.len());
    if nested_ver != REPLAY_FORMAT_VERSION || consumed != 1 || after_ts.first() != Some(&1_u8) {
        return Err(NetError::InvalidFrame(format!(
            "unsupported nested .rwr version {nested_ver} (expected canonical v{REPLAY_FORMAT_VERSION})"
        )));
    }
    Ok(())
}

impl ReplayFile {
    /// Checks the recorded map digest against `map` using exact [`MapData::content_hash`] equality.
    #[must_use]
    pub fn matches_map_hash(&self, map: &MapData) -> bool {
        map.content_hash() == self.header.map_hash
    }

    /// Returns `true` when `self.header.mod_hashes` matches `registry.mods` in exact ID,
    /// load order, and per-mod content-hash bytes.
    #[must_use]
    pub fn mod_file_hashes_match(&self, registry: &BakedRegistry) -> bool {
        self.header.mod_hashes.len() == registry.mods.len()
            && self.header.mod_hashes.iter().zip(registry.mods.iter()).all(
                |((expected_id, expected_hash), loaded)| {
                    expected_id == &loaded.mod_id && expected_hash == &loaded.content_hash
                },
            )
    }

    /// Checks that `registry` passes [`BakedRegistry::validate`], matches the recorded
    /// `mod_registry_hash`, and agrees with recorded `mod_hashes` (when non-empty).
    #[must_use]
    pub fn matches_registry_hash(&self, registry: &BakedRegistry) -> bool {
        registry.validate().is_ok()
            && registry.content_hash == self.header.mod_registry_hash
            && (self.header.mod_hashes.is_empty() || self.mod_file_hashes_match(registry))
    }

    /// Formats a human-readable [`NetError::ModRegistryMismatch`] diagnostic comparing recorded
    /// mod hashes and registry digest against `actual`.
    #[must_use]
    pub fn format_registry_mismatch_diff(&self, actual: &BakedRegistry) -> String {
        let expected_mod_digests: Vec<ModDigestEntry> = self
            .header
            .mod_hashes
            .iter()
            .map(|(mod_id, hash)| ModDigestEntry {
                mod_id: mod_id.clone(),
                version: String::new(),
                hash_hex: hex32(hash),
            })
            .collect();
        let local_mod_digests: Vec<ModDigestEntry> = actual
            .mods
            .iter()
            .map(|m| ModDigestEntry {
                mod_id: m.mod_id.clone(),
                version: m.version.clone(),
                hash_hex: hex32(&m.content_hash),
            })
            .collect();
        format_mod_mismatch_diff(
            self.header.mod_registry_hash,
            actual.content_hash,
            &expected_mod_digests,
            &local_mod_digests,
        )
    }

    /// Encodes this replay into canonical v1 `postcard` binary format wrapped in
    /// `[REPLAY_MAGIC][body][BLAKE3(REPLAY_MAGIC || body)]`.
    ///
    /// # Errors
    /// Returns [`NetError::InvalidFrame`] if structural or size bounds are exceeded, or
    /// [`NetError::Codec`] if `postcard` serialization fails.
    pub fn to_bytes(&self) -> Result<Vec<u8>, NetError> {
        validate_replay_structure(self)?;
        encode_v1_envelope(REPLAY_MAGIC, self, "replay")
    }

    /// Decodes a `.rwr` byte buffer after validating size bounds, [`REPLAY_MAGIC`],
    /// 32-byte BLAKE3 integrity footer, canonical v1 version prefix, and structural invariants.
    ///
    /// # Errors
    /// Returns [`NetError::InvalidFrame`] or [`NetError::Codec`] if malformed, corrupted, or oversized.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NetError> {
        let body = verify_v1_envelope_body(bytes, REPLAY_MAGIC, REPLAY_FORMAT_VERSION, "replay")?;
        let replay: Self = decode_v1_body(body, "replay")?;
        validate_replay_structure(&replay)?;
        Ok(replay)
    }

    /// Writes this `.rwr` replay atomically to `path` via a sibling temp file + rename.
    ///
    /// # Errors
    /// Returns [`NetError`] on encoding or file I/O failure.
    pub fn save_to_path(&self, path: &Path) -> Result<(), NetError> {
        let bytes = self.to_bytes()?;
        write_bytes_atomically(path, &bytes)
    }

    /// Loads and decodes a `.rwr` replay from `path`, requiring a regular file bounded by
    /// [`MAX_REPLAY_FILE_BYTES`].
    ///
    /// # Errors
    /// Returns [`NetError`] on file I/O, non-regular/oversized file rejection, or decoding failure.
    pub fn load_from_path(path: &Path) -> Result<Self, NetError> {
        let bytes = read_bounded_regular_file(path, MAX_REPLAY_FILE_BYTES)?;
        Self::from_bytes(&bytes)
    }

    /// Computes a canonical BLAKE3 digest of the serialized `.rwr` replay artifact.
    ///
    /// # Errors
    /// Returns [`NetError::Codec`] if serialization fails.
    pub fn blake3_hash(&self) -> Result<[u8; 32], NetError> {
        let bytes = self.to_bytes()?;
        Ok(*blake3::hash(&bytes).as_bytes())
    }
}

/// Incremental recorder accumulating commands and periodic [`SimChecksums`] into a [`ReplayFile`].
#[derive(Clone, Debug)]
pub struct ReplayRecorder {
    tree_edits: TreeEdits,
    queued_commands: Vec<(Tick, StampedCommand)>,
    header: ReplayHeader,
    frames: Vec<ReplayTickFrame>,
    checkpoints: Vec<SimChecksums>,
    initial_registry: Option<BakedRegistry>,
    registry_transitions: Vec<(Tick, BakedRegistry)>,
    income_multiplier_transitions: Vec<(Tick, TeamId, u16)>,
    player_income_multiplier_transitions: Vec<(Tick, PlayerId, u16)>,
    dropped_transitions: u64,
    resumed_boundary: Option<ResumedBoundaryCheckpoint>,
}

/// Snapshot of pre-step mutations present at a resumed save's boundary tick.
/// If a resumed save's boundary tick already contained pre-step mutations (so its
/// saved checkpoint reflects that post-mutation state) and additional mutations are
/// added at that same tick before stepping past it, the stale mid-tick checkpoint
/// is retired once the replay advances past `tick`.
#[derive(Clone, Debug)]
struct ResumedBoundaryCheckpoint {
    tick: Tick,
    had_mutations: bool,
    tree_edits_at_tick: Vec<TreeEdit>,
    queued_at_tick: Vec<StampedCommand>,
    registry_hashes_at_tick: Vec<[u8; 32]>,
    income_at_tick: Vec<(TeamId, u16)>,
    player_income_at_tick: Vec<(PlayerId, u16)>,
}

impl ResumedBoundaryCheckpoint {
    fn capture(
        tick: Tick,
        tree_edits: &[(Tick, TreeEdit)],
        queued_commands: &[(Tick, StampedCommand)],
        registry_transitions: &[(Tick, BakedRegistry)],
        income_transitions: &[(Tick, TeamId, u16)],
        player_income_transitions: &[(Tick, PlayerId, u16)],
    ) -> Self {
        let tree_edits_at_tick: Vec<TreeEdit> = tree_edits
            .iter()
            .filter(|(t, _)| *t == tick)
            .map(|(_, e)| *e)
            .collect();
        let queued_at_tick: Vec<StampedCommand> = queued_commands
            .iter()
            .filter(|(t, _)| *t == tick)
            .map(|(_, sc)| sc.clone())
            .collect();
        let registry_hashes_at_tick: Vec<[u8; 32]> = registry_transitions
            .iter()
            .filter(|(t, _)| *t == tick)
            .map(|(_, reg)| reg.content_hash)
            .collect();
        let income_at_tick: Vec<(TeamId, u16)> = income_transitions
            .iter()
            .filter(|(t, _, _)| *t == tick)
            .map(|(_, team, mult)| (*team, *mult))
            .collect();
        let player_income_at_tick: Vec<(PlayerId, u16)> = player_income_transitions
            .iter()
            .filter(|(t, _, _)| *t == tick)
            .map(|(_, p, mult)| (*p, *mult))
            .collect();
        let had_mutations = !tree_edits_at_tick.is_empty()
            || !queued_at_tick.is_empty()
            || !registry_hashes_at_tick.is_empty()
            || !income_at_tick.is_empty()
            || !player_income_at_tick.is_empty();
        Self {
            tick,
            had_mutations,
            tree_edits_at_tick,
            queued_at_tick,
            registry_hashes_at_tick,
            income_at_tick,
            player_income_at_tick,
        }
    }

    fn is_stale_mid_tick(
        &self,
        final_tick: Tick,
        tree_edits: &[(Tick, TreeEdit)],
        queued_commands: &[(Tick, StampedCommand)],
        registry_transitions: &[(Tick, BakedRegistry)],
        income_transitions: &[(Tick, TeamId, u16)],
        player_income_transitions: &[(Tick, PlayerId, u16)],
    ) -> bool {
        if !self.had_mutations || final_tick <= self.tick {
            return false;
        }
        let now = Self::capture(
            self.tick,
            tree_edits,
            queued_commands,
            registry_transitions,
            income_transitions,
            player_income_transitions,
        );
        self.tree_edits_at_tick != now.tree_edits_at_tick
            || self.queued_at_tick != now.queued_at_tick
            || self.registry_hashes_at_tick != now.registry_hashes_at_tick
            || self.income_at_tick != now.income_at_tick
            || self.player_income_at_tick != now.player_income_at_tick
    }
}

fn sync_config_from_world(config: &mut MatchConfig, world_cfg: &MatchConfig) {
    config.starting_units = world_cfg.starting_units;
    config.revealed_map = world_cfg.revealed_map;
    config.shared_control = world_cfg.shared_control;
    if let Some(world_mode_rules) = world_cfg.mode_rules {
        config.mode_rules = Some(world_mode_rules);
    }
}

fn effective_world_rules_override(
    world: &SimWorld,
    mode_rules: Option<rw_types::ModeRules>,
) -> Option<SavedWorldRules> {
    let rules = SavedWorldRules {
        max_tech_level: world.max_tech_level(),
        reveal_on_fire: world.reveal_on_fire(),
        passive_requires_sight: world.passive_requires_sight(),
    };
    let baseline = baseline_world_rules(mode_rules);
    (rules != baseline).then_some(rules)
}

impl ReplayRecorder {
    /// Creates a new [`ReplayRecorder`] for a match.
    #[must_use]
    pub fn new(
        config: MatchConfig,
        map_hash: [u8; 32],
        mod_registry_hash: [u8; 32],
        mod_hashes: Vec<(String, [u8; 32])>,
        checkpoint_interval: u64,
    ) -> Self {
        let seed = config.seed;
        Self {
            tree_edits: Vec::new(),
            queued_commands: Vec::new(),
            header: ReplayHeader {
                version: REPLAY_FORMAT_VERSION,
                seed,
                map_hash,
                mod_registry_hash,
                mod_hashes,
                config,
                total_ticks: 0,
                checkpoint_interval: checkpoint_interval.max(1),
                world_rules: None,
            },
            frames: Vec::new(),
            checkpoints: Vec::new(),
            initial_registry: None,
            registry_transitions: Vec::new(),
            income_multiplier_transitions: Vec::new(),
            player_income_multiplier_transitions: Vec::new(),
            dropped_transitions: 0,
            resumed_boundary: None,
        }
    }

    /// Creates a recorder with default 60-tick checkpoints and no extra mod hash list.
    #[must_use]
    pub fn with_defaults(
        config: MatchConfig,
        map_hash: [u8; 32],
        mod_registry_hash: [u8; 32],
    ) -> Self {
        Self::new(
            config,
            map_hash,
            mod_registry_hash,
            Vec::new(),
            CHECKSUM_INTERVAL_TICKS,
        )
    }

    /// Whether the next post-step checksum is due at the recorded cadence.
    #[must_use]
    pub fn checkpoint_due(&self, tick: Tick) -> bool {
        tick.0
            .is_multiple_of(self.header.checkpoint_interval.max(1))
    }

    /// Whether another distinct registry can be recorded without losing history.
    #[must_use]
    pub const fn can_record_registry_transition(&self) -> bool {
        self.registry_transitions.len() < MAX_REGISTRY_TRANSITIONS
    }

    /// Whether another distinct per-team income transition can be recorded without hitting
    /// [`MAX_INCOME_TRANSITIONS`].
    #[must_use]
    pub const fn can_record_income_multiplier_transition(&self) -> bool {
        self.income_multiplier_transitions.len() < MAX_INCOME_TRANSITIONS
    }

    /// Whether another distinct per-player income transition can be recorded without hitting
    /// [`MAX_INCOME_TRANSITIONS`].
    #[must_use]
    pub const fn can_record_player_income_multiplier_transition(&self) -> bool {
        self.player_income_multiplier_transitions.len() < MAX_INCOME_TRANSITIONS
    }

    /// Returns the number of distinct transitions rejected because a format transition cap
    /// (`MAX_REGISTRY_TRANSITIONS` or `MAX_INCOME_TRANSITIONS`) was already reached.
    #[must_use]
    pub const fn dropped_transition_count(&self) -> u64 {
        self.dropped_transitions
    }

    /// Records the commands executed on `tick` and an optional post-tick [`SimChecksums`].
    pub fn record_tick(
        &mut self,
        tick: Tick,
        commands: &[ReplayCommand],
        post_tick_checksum: Option<SimChecksums>,
    ) {
        if !commands.is_empty() {
            if let Some(last) = self.frames.last_mut()
                && last.tick == tick
            {
                last.commands.extend_from_slice(commands);
            } else {
                self.frames.push(ReplayTickFrame {
                    tick,
                    commands: commands.to_vec(),
                });
            }
        }
        let next_total = tick.0.saturating_add(1);
        if next_total > self.header.total_ticks {
            self.header.total_ticks = next_total;
        }
        if let Some(cs) = post_tick_checksum {
            self.record_checkpoint(cs);
        }
    }

    /// Convenience wrapper recording standard lockstep [`StampedCommand`] slices.
    pub fn record_stamped_tick(
        &mut self,
        tick: Tick,
        commands: &[StampedCommand],
        post_tick_checksum: Option<SimChecksums>,
    ) {
        let converted: Vec<ReplayCommand> = commands
            .iter()
            .cloned()
            .map(ReplayCommand::Stamped)
            .collect();
        self.record_tick(tick, &converted, post_tick_checksum);
    }

    /// Appends a checkpoint [`SimChecksums`] (deduplicating identical ticks).
    pub fn record_checkpoint(&mut self, checksum: SimChecksums) {
        if let Some(last) = self.checkpoints.last_mut()
            && last.tick == checksum.tick
        {
            *last = checksum;
            return;
        }
        if checksum.tick.0 > self.header.total_ticks {
            self.header.total_ticks = checksum.tick.0;
        }
        self.checkpoints.push(checksum);
    }

    /// Records a live mod hot-reload registry transition at `tick`, preserving the initial tick-0
    /// registry so historical frames and checkpoints verify bit-identically across reloads.
    ///
    /// Prefer [`Self::try_record_registry_transition`] when callers need an explicit error on
    /// [`MAX_REGISTRY_TRANSITIONS`] overflow.
    pub fn record_registry_transition(
        &mut self,
        tick: Tick,
        prev_registry: &BakedRegistry,
        next_registry: &BakedRegistry,
    ) {
        let _ = self.try_record_registry_transition(tick, prev_registry, next_registry);
    }

    /// Fallible companion to [`Self::record_registry_transition`] returning `Ok(true)` when a
    /// transition was recorded, `Ok(false)` when `prev_registry == next_registry`, or
    /// `Err(NetError::InvalidFrame)` when [`MAX_REGISTRY_TRANSITIONS`] would be exceeded.
    ///
    /// # Errors
    /// Returns [`NetError::InvalidFrame`] if [`MAX_REGISTRY_TRANSITIONS`] has already been reached.
    pub fn try_record_registry_transition(
        &mut self,
        tick: Tick,
        prev_registry: &BakedRegistry,
        next_registry: &BakedRegistry,
    ) -> Result<bool, NetError> {
        if prev_registry == next_registry {
            return Ok(false);
        }
        if !self.can_record_registry_transition() {
            self.dropped_transitions = self.dropped_transitions.saturating_add(1);
            tracing::warn!(
                tick = tick.0,
                cap = MAX_REGISTRY_TRANSITIONS,
                "replay registry_transitions cap reached; dropping transition"
            );
            return Err(NetError::InvalidFrame(format!(
                "replay registry transition cap ({MAX_REGISTRY_TRANSITIONS}) exceeded at tick {}",
                tick.0
            )));
        }
        self.header.mod_registry_hash = next_registry.content_hash;
        self.header.mod_hashes = next_registry
            .mods
            .iter()
            .map(|m| (m.mod_id.clone(), m.content_hash))
            .collect();
        if self.initial_registry.is_none() {
            self.initial_registry = Some(prev_registry.clone());
        }
        self.registry_transitions
            .push((tick, next_registry.clone()));
        Ok(true)
    }

    /// Records a deterministic per-team passive income multiplier transition at `tick`.
    ///
    /// Prefer [`Self::try_record_income_multiplier_transition`] when callers need an explicit
    /// error on [`MAX_INCOME_TRANSITIONS`] overflow.
    pub fn record_income_multiplier_transition(
        &mut self,
        tick: Tick,
        team: TeamId,
        multiplier_pct: u16,
    ) {
        let _ = self.try_record_income_multiplier_transition(tick, team, multiplier_pct);
    }

    /// Fallible companion to [`Self::record_income_multiplier_transition`].
    ///
    /// Updating an existing `(tick, team)` entry succeeds even at [`MAX_INCOME_TRANSITIONS`];
    /// appending a distinct entry past the cap fails with [`NetError::InvalidFrame`] and
    /// increments [`Self::dropped_transition_count`].
    ///
    /// # Errors
    /// Returns [`NetError::InvalidFrame`] if [`MAX_INCOME_TRANSITIONS`] has already been reached.
    pub fn try_record_income_multiplier_transition(
        &mut self,
        tick: Tick,
        team: TeamId,
        multiplier_pct: u16,
    ) -> Result<(), NetError> {
        if let Some(last) = self
            .income_multiplier_transitions
            .iter_mut()
            .rev()
            .find(|(t, tm, _)| *t == tick && *tm == team)
        {
            last.2 = multiplier_pct;
            return Ok(());
        }
        if self.income_multiplier_transitions.len() >= MAX_INCOME_TRANSITIONS {
            self.dropped_transitions = self.dropped_transitions.saturating_add(1);
            tracing::warn!(
                tick = tick.0,
                team = team.0,
                cap = MAX_INCOME_TRANSITIONS,
                "replay income_multiplier_transitions cap reached; dropping transition"
            );
            return Err(NetError::InvalidFrame(format!(
                "replay team income transition cap ({MAX_INCOME_TRANSITIONS}) exceeded at tick {}",
                tick.0
            )));
        }
        self.income_multiplier_transitions
            .push((tick, team, multiplier_pct));
        Ok(())
    }

    /// Records a deterministic per-player passive income multiplier transition at `tick`.
    ///
    /// Prefer [`Self::try_record_player_income_multiplier_transition`] when callers need an
    /// explicit error on [`MAX_INCOME_TRANSITIONS`] overflow.
    pub fn record_player_income_multiplier_transition(
        &mut self,
        tick: Tick,
        player: PlayerId,
        multiplier_pct: u16,
    ) {
        let _ = self.try_record_player_income_multiplier_transition(tick, player, multiplier_pct);
    }

    /// Fallible companion to [`Self::record_player_income_multiplier_transition`].
    ///
    /// Updating an existing `(tick, player)` entry succeeds even at [`MAX_INCOME_TRANSITIONS`];
    /// appending a distinct entry past the cap fails with [`NetError::InvalidFrame`] and
    /// increments [`Self::dropped_transition_count`].
    ///
    /// # Errors
    /// Returns [`NetError::InvalidFrame`] if [`MAX_INCOME_TRANSITIONS`] has already been reached.
    pub fn try_record_player_income_multiplier_transition(
        &mut self,
        tick: Tick,
        player: PlayerId,
        multiplier_pct: u16,
    ) -> Result<(), NetError> {
        if let Some(last) = self
            .player_income_multiplier_transitions
            .iter_mut()
            .rev()
            .find(|(t, p, _)| *t == tick && *p == player)
        {
            last.2 = multiplier_pct;
            return Ok(());
        }
        if self.player_income_multiplier_transitions.len() >= MAX_INCOME_TRANSITIONS {
            self.dropped_transitions = self.dropped_transitions.saturating_add(1);
            tracing::warn!(
                tick = tick.0,
                player = player.0,
                cap = MAX_INCOME_TRANSITIONS,
                "replay player_income_multiplier_transitions cap reached; dropping transition"
            );
            return Err(NetError::InvalidFrame(format!(
                "replay player income transition cap ({MAX_INCOME_TRANSITIONS}) exceeded at tick {}",
                tick.0
            )));
        }
        self.player_income_multiplier_transitions
            .push((tick, player, multiplier_pct));
        Ok(())
    }

    fn has_transition_at(&self, tick: Tick) -> bool {
        self.registry_transitions.iter().any(|(t, _)| *t == tick)
            || self
                .income_multiplier_transitions
                .iter()
                .any(|(t, _, _)| *t == tick)
            || self
                .player_income_multiplier_transitions
                .iter()
                .any(|(t, _, _)| *t == tick)
    }

    /// Copies all explicit tree edits before exporting a standalone replay.
    /// Save capture does this automatically.
    pub fn record_tree_edits(&mut self, world: &SimWorld) {
        world.tree_edits().clone_into(&mut self.tree_edits);
    }

    /// Copies the world-owned `SimWorld::queue_command` log before exporting a standalone replay.
    /// Save capture and [`Self::snapshot_world`] do this automatically.
    pub fn record_queued_commands(&mut self, world: &SimWorld) {
        world
            .queued_command_log()
            .clone_into(&mut self.queued_commands);
    }

    /// Syncs world-owned tree edits, queued commands, and post-init rule overrides
    /// (`mode_rules`, `world_rules`, `starting_units`, `revealed_map`, `shared_control`) from `world`.
    pub fn sync_world_state(&mut self, world: &SimWorld) {
        self.record_tree_edits(world);
        self.record_queued_commands(world);
        sync_config_from_world(&mut self.header.config, world.config());
        self.header.world_rules =
            effective_world_rules_override(world, self.header.config.mode_rules);
    }

    /// Snapshots the recorded data so far into a [`ReplayFile`] without consuming the recorder.
    #[must_use]
    pub fn snapshot_replay(&self, final_checksum: SimChecksums) -> ReplayFile {
        self.snapshot_with_world_edits(
            final_checksum,
            &self.tree_edits,
            &self.queued_commands,
            None,
        )
    }

    /// Includes out-of-tick edits, world-queued commands, and runtime rule overrides even when
    /// no simulation tick has elapsed since the last edit.
    #[must_use]
    pub fn snapshot_world(&self, world: &SimWorld) -> ReplayFile {
        self.snapshot_with_world_edits(
            world.checksums(),
            world.tree_edits(),
            world.queued_command_log(),
            Some(world),
        )
    }

    fn snapshot_with_world_edits(
        &self,
        final_checksum: SimChecksums,
        tree_edits: &[(Tick, TreeEdit)],
        queued_commands: &[(Tick, StampedCommand)],
        world: Option<&SimWorld>,
    ) -> ReplayFile {
        let mut header = self.header.clone();
        if let Some(w) = world {
            sync_config_from_world(&mut header.config, w.config());
            header.world_rules = effective_world_rules_override(w, header.config.mode_rules);
        }
        header.total_ticks = header.total_ticks.max(final_checksum.tick.0);
        let mut checkpoints = self.checkpoints.clone();
        if let Some(boundary) = &self.resumed_boundary
            && boundary.is_stale_mid_tick(
                final_checksum.tick,
                tree_edits,
                queued_commands,
                &self.registry_transitions,
                &self.income_multiplier_transitions,
                &self.player_income_multiplier_transitions,
            )
        {
            checkpoints.retain(|cp| cp.tick != boundary.tick);
        }
        if let Some(last) = checkpoints.last_mut()
            && last.tick == final_checksum.tick
        {
            if self.has_transition_at(final_checksum.tick)
                || tree_edits
                    .last()
                    .is_some_and(|(t, _)| *t == final_checksum.tick)
                || queued_commands
                    .last()
                    .is_some_and(|(t, _)| *t == final_checksum.tick)
            {
                *last = final_checksum;
            }
        } else {
            checkpoints.push(final_checksum);
        }
        let mut frames = self.frames.clone();
        merge_queued_commands(&mut frames, queued_commands);
        ReplayFile {
            header,
            tree_edits: tree_edits.to_vec(),
            frames,
            checkpoints,
            initial_registry: self.initial_registry.clone(),
            registry_transitions: self.registry_transitions.clone(),
            income_multiplier_transitions: self.income_multiplier_transitions.clone(),
            player_income_multiplier_transitions: self.player_income_multiplier_transitions.clone(),
        }
    }

    /// Consumes the recorder and produces the finalized [`ReplayFile`].
    #[must_use]
    pub fn finish(mut self, final_checksum: SimChecksums) -> ReplayFile {
        if let Some(boundary) = &self.resumed_boundary
            && boundary.is_stale_mid_tick(
                final_checksum.tick,
                &self.tree_edits,
                &self.queued_commands,
                &self.registry_transitions,
                &self.income_multiplier_transitions,
                &self.player_income_multiplier_transitions,
            )
        {
            self.checkpoints.retain(|cp| cp.tick != boundary.tick);
        }
        self.record_checkpoint(final_checksum);
        self.header.total_ticks = self.header.total_ticks.max(final_checksum.tick.0);
        merge_queued_commands(&mut self.frames, &self.queued_commands);
        ReplayFile {
            header: self.header,
            tree_edits: self.tree_edits,
            frames: self.frames,
            checkpoints: self.checkpoints,
            initial_registry: self.initial_registry,
            registry_transitions: self.registry_transitions,
            income_multiplier_transitions: self.income_multiplier_transitions,
            player_income_multiplier_transitions: self.player_income_multiplier_transitions,
        }
    }

    /// Syncs world-owned tree edits, queued commands, and post-init rule overrides, then
    /// consumes the recorder and produces the finalized [`ReplayFile`].
    #[must_use]
    pub fn finish_world(mut self, world: &SimWorld) -> ReplayFile {
        self.sync_world_state(world);
        self.finish(world.checksums())
    }
}

fn merge_queued_commands(frames: &mut Vec<ReplayTickFrame>, queued: &[(Tick, StampedCommand)]) {
    if queued.is_empty() {
        return;
    }
    let mut by_tick: BTreeMap<Tick, Vec<ReplayCommand>> = BTreeMap::new();
    for frame in frames.drain(..) {
        by_tick
            .entry(frame.tick)
            .or_default()
            .extend(frame.commands);
    }
    let mut queued_by_tick: BTreeMap<Tick, Vec<StampedCommand>> = BTreeMap::new();
    for (enqueued_at, sc) in queued {
        queued_by_tick
            .entry(*enqueued_at)
            .or_default()
            .push(sc.clone());
    }
    // Preserve the authoritative `SimWorld::queued_command_log` order and multiplicity at every
    // tick while deduplicating already-recorded `EnqueuePending` entries by multiset and keeping
    // any unlogged `EnqueuePending` and direct commands in their original relative order.
    for (tick, logged) in queued_by_tick {
        let mut to_dedup = logged.clone();
        let existing = by_tick.remove(&tick).unwrap_or_default();
        let mut remaining = Vec::with_capacity(existing.len());
        for cmd in existing {
            if let ReplayCommand::EnqueuePending(sc) = &cmd
                && let Some(pos) = to_dedup.iter().position(|entry| entry == sc)
            {
                to_dedup.remove(pos);
                continue;
            }
            remaining.push(cmd);
        }
        let mut merged = Vec::with_capacity(logged.len().saturating_add(remaining.len()));
        merged.extend(logged.into_iter().map(ReplayCommand::EnqueuePending));
        merged.extend(remaining);
        by_tick.insert(tick, merged);
    }
    frames.extend(
        by_tick
            .into_iter()
            .map(|(tick, commands)| ReplayTickFrame { tick, commands }),
    );
}

/// Playback speed multiplier supported by [`ReplayPlayer`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum ReplaySpeed {
    /// Real-time `1x` playback (`1` tick per frame at `60 Hz`).
    #[default]
    X1,
    /// Fast-forward `2x` playback.
    X2,
    /// Fast-forward `4x` playback.
    X4,
    /// Fast-forward `8x` playback.
    X8,
}

impl ReplaySpeed {
    /// Returns the number of simulation ticks executed per playback step.
    #[must_use]
    pub const fn ticks_per_step(self) -> u64 {
        match self {
            Self::X1 => 1,
            Self::X2 => 2,
            Self::X4 => 4,
            Self::X8 => 8,
        }
    }
}

/// Execution-time player permissions shared by desktop turns and replay playback.
/// Concessions are derived from committed commands, never from unit counts.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CommandAuthority {
    conceded: BTreeSet<PlayerId>,
}

impl CommandAuthority {
    /// Rebuilds the committed participant state at the end of a verified recording.
    #[must_use]
    pub fn from_recording(file: &ReplayFile) -> Self {
        let mut authority = Self::default();
        for frame in &file.frames {
            for cmd in &frame.commands {
                let surrendered_player = match cmd {
                    ReplayCommand::Stamped(StampedCommand {
                        player,
                        command: PlayerCommand::Surrender,
                        ..
                    }) => Some(*player),
                    ReplayCommand::EnqueuePending(StampedCommand {
                        tick,
                        player,
                        command: PlayerCommand::Surrender,
                        ..
                    }) if frame.tick <= *tick && tick.0 < file.header.total_ticks => Some(*player),
                    _ => None,
                };
                if let Some(player) = surrendered_player
                    && file
                        .header
                        .config
                        .players
                        .iter()
                        .any(|p| p.id == player && p.control != rw_types::PlayerControl::Observer)
                {
                    authority.conceded.insert(player);
                }
            }
        }
        authority
    }

    /// Whether a seat has committed its concession.
    #[must_use]
    pub fn conceded(&self, player: PlayerId) -> bool {
        self.conceded.contains(&player)
    }

    /// Admits a command in its execution order, including earlier concessions in this turn.
    /// Expanding route candidates makes the simulation recheck each owner's sharing policy
    /// at dispatch, including changes made by an earlier command in the same turn.
    pub fn admit(&mut self, world: &SimWorld, cmd: &mut SimCommand) -> bool {
        match cmd {
            SimCommand::Player { player, command } => {
                if self.conceded(*player) || world.is_player_observer(*player) {
                    return false;
                }
                match command {
                    PlayerCommand::Surrender => {
                        if !world.config().players.iter().any(|p| p.id == *player) {
                            return false;
                        }
                        self.conceded.insert(*player);
                    }
                    PlayerCommand::RefineRoute { units, .. } if units.is_empty() => {
                        let team = world
                            .config()
                            .players
                            .iter()
                            .find(|p| p.id == *player)
                            .map(|slot| slot.team)
                            .or_else(|| {
                                world
                                    .resolved_ai_actors()
                                    .into_iter()
                                    .find(|a| a.player == *player)
                                    .map(|a| a.team)
                            });
                        let Some(team) = team else {
                            return false;
                        };
                        units.extend(
                            world
                                .units()
                                .dense_slice()
                                .iter()
                                .filter(|u| u.team == team)
                                .map(|u| u.id),
                        );
                        return !units.is_empty();
                    }
                    _ => {}
                }
            }
            SimCommand::TeamPing { player, .. } => {
                return !self.conceded(*player) && !world.is_player_observer(*player);
            }
            _ => {}
        }
        true
    }

    /// Admits a scheduled [`ReplayCommand`] with optional per-command Fog-of-War enforcement
    /// against a single-command snapshot (see [`Self::admit_with_fog_state`] when admitting an
    /// ordered batch of commands on the same tick).
    pub fn admit_with_fog(
        &mut self,
        world: &SimWorld,
        entry: &ReplayCommand,
        cmd: &mut SimCommand,
        respect_fog: bool,
    ) -> bool {
        let mut fog_state = FogAdmissionState::new();
        self.admit_with_fog_state(world, &mut fog_state, entry, cmd, respect_fog)
    }

    /// Admits a scheduled [`ReplayCommand`] inside an ordered same-tick batch with optional
    /// per-command Fog-of-War enforcement.
    ///
    /// When `respect_fog` is `true`, rejects sandbox cheats, hidden/removed/unowned units,
    /// hidden wrecks, and unexplored build/blink/pod destinations using the shared same-tick
    /// [`FogAdmissionState`] overlay so desktop and headless MCP evaluate every subsequent
    /// command on the tick against the exact same updated ownership, removal, spawn, alliance,
    /// and fog-reveal view. Surrender eligibility is enforced through
    /// [`FogAdmissionState::player_can_surrender`] before mutating concession state so desktop
    /// and headless MCP match regardless of `respect_fog`. Every admitted command (whether
    /// `respect_fog` is `true` or `false`) advances `fog_state` in order.
    pub fn admit_with_fog_state(
        &mut self,
        world: &SimWorld,
        fog_state: &mut FogAdmissionState,
        entry: &ReplayCommand,
        cmd: &mut SimCommand,
        respect_fog: bool,
    ) -> bool {
        if respect_fog && !replay_command_allowed_under_fog(world, fog_state, entry) {
            return false;
        }
        if let SimCommand::Player {
            player,
            command: PlayerCommand::Surrender,
        } = cmd
            && !fog_state.player_can_surrender(world, *player)
        {
            return false;
        }
        if !self.admit(world, cmd) {
            return false;
        }
        fog_state.record_admitted_command(world, entry);
        true
    }
}

/// Cached underlying fog layers for a team whose pre-step `reveal_all` flag was explicitly
/// revoked on the current tick via `SandboxRevealFog { enabled: false }`.
#[derive(Clone, Debug, Eq, PartialEq)]
struct RawTeamFog {
    mode: rw_types::FogMode,
    visible: Vec<u64>,
    explored: Vec<u64>,
}

/// Exact mirror of `rw_sim::PackedArena<UnitId, _>` handle allocation, slot reuse, generation
/// bumping, and packed dense-key ordering for same-tick command admission projection.
#[derive(Clone, Debug, Eq, PartialEq)]
struct ProjectedUnitAllocator {
    /// Per-slot `(generation, dense_index)` matching `PackedArena::slots`.
    slots: Vec<(u32, Option<u32>)>,
    /// LIFO stack of freed slot indices matching `PackedArena::free_slots`.
    free_slots: Vec<u32>,
    /// Packed live handles matching `PackedArena::dense_keys` (updated via `swap_remove`).
    dense_keys: Vec<UnitId>,
}

impl ProjectedUnitAllocator {
    fn from_world(world: &SimWorld) -> Self {
        let (slot_generations, free_slots) = world.units().allocator_snapshot();
        let dense_keys = world.units().dense_keys().to_vec();
        let mut slots: Vec<(u32, Option<u32>)> = slot_generations
            .into_iter()
            .map(|generation| (generation, None))
            .collect();
        for (dense_idx, &key) in dense_keys.iter().enumerate() {
            if let Some(slot) = slots.get_mut(key.index as usize)
                && let Ok(di) = u32::try_from(dense_idx)
            {
                slot.1 = Some(di);
            }
        }
        Self {
            slots,
            free_slots,
            dense_keys,
        }
    }

    fn alloc(&mut self) -> Option<UnitId> {
        let dense_idx = u32::try_from(self.dense_keys.len()).ok()?;
        let (slot_idx, generation) = if let Some(reused_idx) = self.free_slots.pop() {
            let slot = self.slots.get_mut(reused_idx as usize)?;
            slot.1 = Some(dense_idx);
            (reused_idx, slot.0)
        } else {
            let new_idx = u32::try_from(self.slots.len()).ok()?;
            self.slots.push((1, Some(dense_idx)));
            (new_idx, 1)
        };
        let key = UnitId::new(slot_idx, generation);
        self.dense_keys.push(key);
        Some(key)
    }

    fn dense_index_of(&self, key: UnitId) -> Option<usize> {
        let &(generation, dense_index) = self.slots.get(key.index as usize)?;
        if generation != key.generation {
            return None;
        }
        dense_index.map(|i| i as usize)
    }

    fn remove(&mut self, key: UnitId) -> bool {
        let Some(dense_idx) = self.dense_index_of(key) else {
            return false;
        };
        let Some(slot) = self.slots.get_mut(key.index as usize) else {
            return false;
        };
        slot.1 = None;
        slot.0 = slot.0.wrapping_add(1).max(1);
        self.free_slots.push(key.index);

        let _ = self.dense_keys.swap_remove(dense_idx);
        if let Some(&moved_key) = self.dense_keys.get(dense_idx)
            && let Some(moved_slot) = self.slots.get_mut(moved_key.index as usize)
            && let Ok(new_dense) = u32::try_from(dense_idx)
        {
            moved_slot.1 = Some(new_dense);
        }
        true
    }
}

/// Same-tick unit created by an earlier sandbox spawn or clone command, tracked with its exact
/// predicted [`UnitId`], creation order, position, and ownership so subsequent same-tick
/// individual transfers, removals, area commands, nearest-unit clones, alliance cycles, and
/// surrenders match [`SimWorld`] exactly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ProjectedVisibilityFlags {
    is_stealth: bool,
    is_submerged: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ProjectedSpawn {
    id: UnitId,
    spawn_order: u64,
    pos: Vec2Fx,
    team: TeamId,
    owner: PlayerId,
    unit_type: UnitTypeId,
    move_domain: rw_types::MoveDomain,
    is_structure: bool,
    under_construction: bool,
    visibility: ProjectedVisibilityFlags,
}

fn projected_spawn_visibility_flags(
    world: &SimWorld,
    unit_type: UnitTypeId,
    move_domain: MoveDomain,
    pos: Vec2Fx,
) -> ProjectedVisibilityFlags {
    let profile = world.unit_profile(unit_type);
    let clamped_pos = world.map().clamp_world_pos(pos);
    let is_water_or_bridge = {
        let raw_tile = world.map().world_to_tile(clamped_pos);
        world.map().tile_at(raw_tile).is_none_or(|terrain| {
            matches!(terrain, TerrainKind::ShallowWater | TerrainKind::DeepWater)
                || world.pathing().is_water_bridge_tile(raw_tile)
        })
    };
    let is_deep_water = {
        let tile = world
            .map()
            .clamp_tile(world.map().world_to_tile(clamped_pos));
        world.map().tile_at(tile) == Some(TerrainKind::DeepWater)
    };
    let can_dive_at_spawn = if move_domain == MoveDomain::Naval {
        if profile.dive_model == rw_sim::specs::DiveModel::Submarine {
            is_water_or_bridge
        } else {
            is_deep_water
        }
    } else {
        is_water_or_bridge
    };
    let custom_submerge_birth = world.work_rules(unit_type).submerge_bob.is_some();
    let starts_submerged = !custom_submerge_birth
        && (profile.submerged_only || (profile.starts_submerged && can_dive_at_spawn));
    ProjectedVisibilityFlags {
        is_stealth: profile.is_stealth,
        is_submerged: starts_submerged,
    }
}

fn projected_pos_passable_ext(
    world: &SimWorld,
    pos: Vec2Fx,
    domain: rw_types::MoveDomain,
    over_cliff: bool,
) -> bool {
    if domain == rw_types::MoveDomain::Air {
        return true;
    }
    let tile = world.map().clamp_tile(world.map().world_to_tile(pos));
    world
        .pathing()
        .is_tile_passable_ext(tile, domain, over_cliff)
}

fn projected_nearest_passable_pos_near_ext(
    world: &SimWorld,
    preferred: Vec2Fx,
    fallback_origin: Vec2Fx,
    domain: rw_types::MoveDomain,
    over_cliff: bool,
    max_radius: i32,
) -> Option<Vec2Fx> {
    let clamped_pref = world.map().clamp_world_pos(preferred);
    if projected_pos_passable_ext(world, clamped_pref, domain, over_cliff) {
        return Some(clamped_pref);
    }
    let clamped_orig = world.map().clamp_world_pos(fallback_origin);
    let orig_tile = world
        .map()
        .clamp_tile(world.map().world_to_tile(clamped_orig));
    let pref_tile = world
        .map()
        .clamp_tile(world.map().world_to_tile(clamped_pref));
    for r in 0..=max_radius {
        let mut best: Option<(TilePos, i64)> = None;
        for dy in -r..=r {
            for dx in -r..=r {
                if r > 0 && dx.abs() != r && dy.abs() != r {
                    continue;
                }
                let tile = TilePos::new(orig_tile.x + dx, orig_tile.y + dy);
                if world
                    .pathing()
                    .is_tile_passable_ext(tile, domain, over_cliff)
                {
                    let px = i64::from(tile.x - pref_tile.x);
                    let py = i64::from(tile.y - pref_tile.y);
                    let d2 = px * px + py * py;
                    if best.is_none_or(|(_, bd2)| d2 < bd2) {
                        best = Some((tile, d2));
                    }
                }
            }
        }
        if let Some((tile, _)) = best {
            return Some(world.map().tile_to_world_center(tile));
        }
    }
    None
}

/// Ordered same-tick projection of unit ownership, unit removals, same-tick spawns, surrenders,
/// player alliances, share opt-outs, and fog-reveal overrides shared by desktop
/// ([`CommandAuthority`]) and headless MCP admission.
///
/// Create one instance per simulation tick and feed every admitted command on that tick in
/// execution order so subsequent commands evaluate visibility, ownership, surrender eligibility,
/// hostility, and unit existence against the exact same same-tick view across both consumers.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct FogAdmissionState {
    unit_ownership: BTreeMap<UnitId, (TeamId, PlayerId)>,
    removed_units: BTreeSet<UnitId>,
    disembarked_units: BTreeSet<UnitId>,
    projected_spawns: BTreeMap<UnitId, ProjectedSpawn>,
    allocator: Option<ProjectedUnitAllocator>,
    deferred_allocator_removals: Vec<UnitId>,
    next_spawn_order: u64,
    surrendered_players: BTreeSet<PlayerId>,
    player_teams: BTreeMap<PlayerId, TeamId>,
    share_opt_out: BTreeMap<PlayerId, bool>,
    reveal_all_overrides: BTreeMap<TeamId, bool>,
    revoked_reveal_fog: BTreeMap<TeamId, RawTeamFog>,
}

impl FogAdmissionState {
    /// Creates an empty same-tick fog admission overlay anchored to the pre-step world.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            unit_ownership: BTreeMap::new(),
            removed_units: BTreeSet::new(),
            disembarked_units: BTreeSet::new(),
            projected_spawns: BTreeMap::new(),
            allocator: None,
            deferred_allocator_removals: Vec::new(),
            next_spawn_order: 0,
            surrendered_players: BTreeSet::new(),
            player_teams: BTreeMap::new(),
            share_opt_out: BTreeMap::new(),
            reveal_all_overrides: BTreeMap::new(),
            revoked_reveal_fog: BTreeMap::new(),
        }
    }

    /// Returns `true` if `id` was destroyed, deleted, sold, cancelled, or surrendered earlier on
    /// this tick.
    #[must_use]
    pub fn is_removed(&self, id: UnitId) -> bool {
        self.removed_units.contains(&id)
    }

    /// Returns `true` if any unit has been marked removed earlier on this tick.
    #[must_use]
    pub fn has_removed_units(&self) -> bool {
        !self.removed_units.is_empty()
    }

    /// Marks `id` as removed earlier on this tick and updates projected arena slot reuse.
    pub fn mark_removed(&mut self, id: UnitId) {
        let newly_removed = self.removed_units.insert(id);
        self.unit_ownership.remove(&id);
        self.disembarked_units.remove(&id);
        let removed_projected = self.projected_spawns.remove(&id).is_some();
        if let Some(alloc) = &mut self.allocator {
            let _ = alloc.remove(id);
        } else if newly_removed || removed_projected {
            self.deferred_allocator_removals.push(id);
        }
    }

    fn ensure_allocator(&mut self, world: &SimWorld) -> &mut ProjectedUnitAllocator {
        let deferred = &mut self.deferred_allocator_removals;
        self.allocator.get_or_insert_with(|| {
            let mut alloc = ProjectedUnitAllocator::from_world(world);
            for id in deferred.drain(..) {
                let _ = alloc.remove(id);
            }
            alloc
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "allocates exact predicted UnitId and stores projected spawn metadata"
    )]
    fn push_projected_spawn(
        &mut self,
        world: &SimWorld,
        pos: Vec2Fx,
        team: TeamId,
        owner: PlayerId,
        unit_type: UnitTypeId,
        move_domain: rw_types::MoveDomain,
        is_structure: bool,
        under_construction: bool,
        visibility: ProjectedVisibilityFlags,
    ) -> Option<UnitId> {
        let id = self.ensure_allocator(world).alloc()?;
        let spawn_order = self.next_spawn_order;
        self.next_spawn_order = self.next_spawn_order.saturating_add(1);
        self.removed_units.remove(&id);
        self.unit_ownership.remove(&id);
        self.projected_spawns.insert(
            id,
            ProjectedSpawn {
                id,
                spawn_order,
                pos,
                team,
                owner,
                unit_type,
                move_domain,
                is_structure,
                under_construction,
                visibility,
            },
        );
        Some(id)
    }

    fn remove_unit_record(&mut self, world: &SimWorld, id: UnitId) -> bool {
        if !self.ensure_allocator(world).remove(id) {
            return false;
        }
        self.removed_units.insert(id);
        self.unit_ownership.remove(&id);
        self.disembarked_units.remove(&id);
        self.projected_spawns.remove(&id);
        true
    }

    /// Returns the map of units whose `(team, owner)` changed earlier on this tick.
    #[must_use]
    pub const fn unit_ownership_overrides(&self) -> &BTreeMap<UnitId, (TeamId, PlayerId)> {
        &self.unit_ownership
    }

    /// Returns the effective `(team, owner)` of `id`, or `None` if missing or removed earlier on
    /// this tick.
    #[must_use]
    pub fn unit_ownership(&self, world: &SimWorld, id: UnitId) -> Option<(TeamId, PlayerId)> {
        if self.removed_units.contains(&id) {
            return None;
        }
        self.projected_spawns
            .get(&id)
            .map(|sp| (sp.team, sp.owner))
            .or_else(|| self.unit_ownership.get(&id).copied())
            .or_else(|| world.unit(id).map(|u| (u.team, u.owner)))
    }

    /// Returns the effective [`TeamId`] of `id`, or `None` if missing or removed earlier on this
    /// tick.
    #[must_use]
    pub fn unit_team(&self, world: &SimWorld, id: UnitId) -> Option<TeamId> {
        self.unit_ownership(world, id).map(|(team, _)| team)
    }

    /// Returns `true` if `id` is still embarked on a transport under the same-tick overlay.
    #[must_use]
    pub fn is_unit_embarked(&self, world: &SimWorld, id: UnitId) -> bool {
        !self.disembarked_units.contains(&id)
            && world.unit(id).is_some_and(rw_sim::UnitState::is_embarked)
    }

    /// Resolves `player`'s effective team, incorporating any same-tick `SandboxCycleAlliance`.
    #[must_use]
    pub fn resolve_player_team(&self, world: &SimWorld, player: PlayerId) -> Option<TeamId> {
        self.player_teams
            .get(&player)
            .copied()
            .or_else(|| fog_resolve_player_team(world, player))
    }

    /// Returns `true` if `team` currently has full map reveal enabled (either via `FogMode::None`
    /// or `SandboxRevealFog`, including any same-tick override).
    #[must_use]
    pub fn is_reveal_all(&self, world: &SimWorld, team: TeamId) -> bool {
        match self.reveal_all_overrides.get(&team).copied() {
            Some(true) => true,
            Some(false) => world.fog().mode() == rw_types::FogMode::None,
            None => world.fog().is_reveal_all(team),
        }
    }

    fn revoked_tile_state(&self, world: &SimWorld, team: TeamId, tile: TilePos) -> FogState {
        if world.fog().mode() == rw_types::FogMode::None {
            return FogState::Visible;
        }
        let Some(raw) = self.revoked_reveal_fog.get(&team) else {
            return FogState::Unexplored;
        };
        if raw.mode == rw_types::FogMode::None {
            return FogState::Visible;
        }
        if tile.x < 0 || tile.y < 0 {
            return FogState::Unexplored;
        }
        let width = world.map().width_usize();
        let height = world.map().height_usize();
        #[expect(clippy::cast_sign_loss, reason = "checked >= 0")]
        let x = tile.x as usize;
        #[expect(clippy::cast_sign_loss, reason = "checked >= 0")]
        let y = tile.y as usize;
        if x >= width || y >= height {
            return FogState::Unexplored;
        }
        let bit = y.saturating_mul(width).saturating_add(x);
        let word_idx = bit >> 6;
        let offset = bit & 63;
        if raw
            .visible
            .get(word_idx)
            .is_some_and(|w| ((w >> offset) & 1) != 0)
        {
            FogState::Visible
        } else if raw
            .explored
            .get(word_idx)
            .is_some_and(|w| ((w >> offset) & 1) != 0)
        {
            FogState::Explored
        } else {
            FogState::Unexplored
        }
    }

    /// Returns the effective [`FogState`] of `tile` for `team` under the same-tick overlay,
    /// reading underlying visibility without the pre-step `reveal_all` bit when full reveal was
    /// explicitly revoked on this tick (`SandboxRevealFog { enabled: false }`).
    #[must_use]
    pub fn tile_state(&self, world: &SimWorld, team: TeamId, tile: TilePos) -> FogState {
        if world.fog().mode() == rw_types::FogMode::None {
            return FogState::Visible;
        }
        match self.reveal_all_overrides.get(&team).copied() {
            Some(true) => {
                if world.map().in_bounds(tile) {
                    FogState::Visible
                } else {
                    FogState::Unexplored
                }
            }
            Some(false) => self.revoked_tile_state(world, team, tile),
            None => world.fog().tile_state(team, tile),
        }
    }

    /// Returns `true` if `tile` is explored (or revealed) for `team` under the same-tick overlay.
    #[must_use]
    pub fn is_tile_explored(&self, world: &SimWorld, team: TeamId, tile: TilePos) -> bool {
        self.tile_state(world, team, tile) != FogState::Unexplored
    }

    /// Returns the least-explored [`FogState`] across `structure_type`'s construction footprint
    /// at `tile` for `team` under the same-tick overlay, mirroring [`SimWorld::placement_fog`].
    #[must_use]
    pub fn placement_fog(
        &self,
        world: &SimWorld,
        team: TeamId,
        structure_type: UnitTypeId,
        tile: TilePos,
    ) -> FogState {
        if self.is_reveal_all(world, team) {
            return FogState::Visible;
        }
        let area = world.construction_footprint(structure_type, tile);
        let mut state = FogState::Visible;
        for t in area.tiles() {
            match self.tile_state(world, team, t) {
                FogState::Unexplored => return FogState::Unexplored,
                FogState::Explored => state = FogState::Explored,
                FogState::Visible => {}
            }
        }
        state
    }

    /// Returns `true` if the placement footprint at `tile` is explored for `team` under the
    /// same-tick overlay.
    #[must_use]
    pub fn is_placement_explored(
        &self,
        world: &SimWorld,
        team: TeamId,
        structure_type: UnitTypeId,
        tile: TilePos,
    ) -> bool {
        if self.is_reveal_all(world, team) {
            return true;
        }
        if world.unit_profile(structure_type).is_structure {
            self.placement_fog(world, team, structure_type, tile) != FogState::Unexplored
        } else {
            self.tile_state(world, team, tile) != FogState::Unexplored
        }
    }

    /// Returns `true` if a wreck at `pos` is visible to `team` under the same-tick overlay.
    #[must_use]
    pub fn is_wreck_visible(&self, world: &SimWorld, team: TeamId, pos: Vec2Fx) -> bool {
        self.tile_state(world, team, world.map().world_to_tile(pos)) == FogState::Visible
    }

    /// Returns `true` if `player` is an active non-observer seat that has not already
    /// surrendered and owns at least one surviving pre-step unit or surviving same-tick
    /// projected spawn under this overlay.
    #[must_use]
    pub fn player_can_surrender(&self, world: &SimWorld, player: PlayerId) -> bool {
        if world.has_surrendered(player)
            || self.surrendered_players.contains(&player)
            || world.is_player_observer(player)
            || !world
                .config()
                .players
                .iter()
                .any(|p| p.id == player && p.control != rw_types::PlayerControl::Observer)
        {
            return false;
        }
        if self.projected_spawns.values().any(|sp| sp.owner == player) {
            return true;
        }
        world.units().dense_slice().iter().any(|u| {
            self.unit_ownership(world, u.id)
                .is_some_and(|(_, owner)| owner == player)
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors FogGrid::unit_visibility_with_id with same-tick reveal_all override"
    )]
    fn evaluate_unit_visibility(
        &self,
        world: &SimWorld,
        viewer: TeamId,
        id: UnitId,
        effective_team: TeamId,
        pos: Vec2Fx,
        is_stealth: bool,
        is_submerged: bool,
    ) -> UnitVisibility {
        if effective_team == viewer {
            return UnitVisibility::Visible;
        }
        match self.reveal_all_overrides.get(&viewer).copied() {
            Some(true) => UnitVisibility::Visible,
            Some(false) => world.fog().unit_visibility_ignoring_reveal_all(
                viewer,
                id,
                effective_team,
                pos,
                is_stealth,
                is_submerged,
            ),
            None => world.fog().unit_visibility_with_id(
                viewer,
                id,
                effective_team,
                pos,
                is_stealth,
                is_submerged,
            ),
        }
    }

    /// Returns `true` if `id` exists (not removed earlier on this tick, including same-tick
    /// projected spawns) and is visible to `viewer` (always `true` when `respect_fog` is `false`
    /// or the unit's effective team equals `viewer`).
    #[must_use]
    pub fn is_unit_visible(
        &self,
        world: &SimWorld,
        viewer: TeamId,
        id: UnitId,
        respect_fog: bool,
    ) -> bool {
        if self.removed_units.contains(&id) {
            return false;
        }
        if let Some(u) = world.unit(id) {
            let Some((effective_team, _)) = self.unit_ownership(world, id) else {
                return false;
            };
            if !respect_fog || effective_team == viewer {
                return true;
            }
            if self.is_unit_embarked(world, id) {
                return false;
            }
            return self.evaluate_unit_visibility(
                world,
                viewer,
                id,
                effective_team,
                u.pos,
                u.is_stealth,
                u.is_submerged,
            ) == UnitVisibility::Visible;
        }
        let Some(sp) = self.projected_spawns.get(&id) else {
            return false;
        };
        if !respect_fog || sp.team == viewer {
            return true;
        }
        self.evaluate_unit_visibility(
            world,
            viewer,
            id,
            sp.team,
            sp.pos,
            sp.visibility.is_stealth,
            sp.visibility.is_submerged,
        ) == UnitVisibility::Visible
    }

    /// Returns `true` if `id` exists (not removed earlier on this tick) and belongs to `team`
    /// under the same-tick overlay.
    #[must_use]
    pub fn is_unit_on_team(&self, world: &SimWorld, team: TeamId, id: UnitId) -> bool {
        self.unit_team(world, id) == Some(team)
    }

    /// Returns `true` if the attachment `slot` (`generation`) on `target` is a live, hostile,
    /// fog-visible installation for `viewer` under the same-tick overlay.
    #[must_use]
    pub fn is_attachment_target_visible(
        &self,
        world: &SimWorld,
        viewer: TeamId,
        target: UnitId,
        slot: u8,
        generation: u32,
    ) -> bool {
        let Some(u) = world.unit(target) else {
            return false;
        };
        let Some((effective_team, _)) = self.unit_ownership(world, target) else {
            return false;
        };
        if self.is_unit_embarked(world, target)
            || !SimWorld::are_teams_hostile(viewer, effective_team)
            || u.attachments
                .get(usize::from(slot))
                .is_none_or(|a| a.generation != generation)
            || !self.is_unit_visible(world, viewer, target, true)
        {
            return false;
        }
        let slot_idx = usize::from(slot);
        let Some(pos) = u
            .modular_slots
            .get(slot_idx)
            .filter(|s| s.is_occupied())
            .map(|_| u.modular_slot_world_pos(slot_idx))
        else {
            return false;
        };
        self.evaluate_unit_visibility(
            world,
            viewer,
            target,
            effective_team,
            pos,
            u.is_stealth,
            u.is_submerged,
        ) == UnitVisibility::Visible
    }

    fn resolve_default_owner_for_team(&self, world: &SimWorld, team: TeamId) -> Option<PlayerId> {
        world
            .config()
            .players
            .iter()
            .find(|p| {
                p.control != rw_types::PlayerControl::Observer
                    && self.player_teams.get(&p.id).copied().unwrap_or(p.team) == team
            })
            .map(|p| p.id)
            .or_else(|| {
                world
                    .resolved_ai_actors()
                    .into_iter()
                    .find(|a| self.player_teams.get(&a.player).copied().unwrap_or(a.team) == team)
                    .map(|a| a.player)
            })
            .or_else(|| {
                (world.is_sandbox() && team != rw_sim::world::NEUTRAL_TEAM)
                    .then_some(PlayerId(team.0))
            })
    }

    fn can_player_control_owner_team(
        &self,
        world: &SimWorld,
        player: PlayerId,
        unit_team: TeamId,
        unit_owner: PlayerId,
    ) -> bool {
        if world.has_surrendered(player)
            || self.surrendered_players.contains(&player)
            || world.is_player_observer(player)
        {
            return false;
        }
        if unit_team == rw_sim::world::NEUTRAL_TEAM {
            return false;
        }
        if self.resolve_player_team(world, player) != Some(unit_team) {
            return false;
        }
        let opted_out = self
            .share_opt_out
            .get(&unit_owner)
            .copied()
            .unwrap_or_else(|| world.is_player_share_opt_out(unit_owner));
        unit_owner == player || (world.config().shared_control && !opted_out)
    }

    fn can_player_control_unit(&self, world: &SimWorld, player: PlayerId, id: UnitId) -> bool {
        let Some((unit_team, unit_owner)) = self.unit_ownership(world, id) else {
            return false;
        };
        self.can_player_control_owner_team(world, player, unit_team, unit_owner)
    }

    fn apply_unit_team_transfer(&mut self, world: &SimWorld, unit: UnitId, new_team: TeamId) {
        if let Some(sp) = self.projected_spawns.get(&unit).copied() {
            if sp.team == new_team || sp.team == rw_sim::world::NEUTRAL_TEAM {
                return;
            }
            let Some(new_owner) = self.resolve_default_owner_for_team(world, new_team) else {
                return;
            };
            if let Some(entry) = self.projected_spawns.get_mut(&unit) {
                entry.team = new_team;
                entry.owner = new_owner;
            }
            return;
        }
        let Some((cur_team, _)) = self.unit_ownership(world, unit) else {
            return;
        };
        if cur_team == new_team || cur_team == rw_sim::world::NEUTRAL_TEAM {
            return;
        }
        let Some(new_owner) = self.resolve_default_owner_for_team(world, new_team) else {
            return;
        };
        let mut stack = vec![unit];
        let mut visited = BTreeSet::new();
        while let Some(id) = stack.pop() {
            if !visited.insert(id) || self.removed_units.contains(&id) {
                continue;
            }
            self.unit_ownership.insert(id, (new_team, new_owner));
            if let Some(u) = world.unit(id) {
                stack.extend(
                    u.passengers
                        .iter()
                        .copied()
                        .filter(|pid| !self.disembarked_units.contains(pid)),
                );
            }
        }
        if let Some(u) = world.unit(unit)
            && let Some(tr_id) = u.transported_by
            && !self.disembarked_units.contains(&unit)
            && self.unit_team(world, tr_id) != Some(new_team)
        {
            self.disembarked_units.insert(unit);
        }
    }

    fn remove_destroyed_unit(&mut self, world: &SimWorld, root: UnitId) {
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(root);
        while let Some(cur_id) = queue.pop_front() {
            let passenger_info = if self.projected_spawns.contains_key(&cur_id) {
                None
            } else {
                world.unit(cur_id).map(|u| {
                    let lethal = world.unit_profile(u.unit_type).kill_passengers_on_death;
                    let passengers: Vec<UnitId> = u
                        .passengers
                        .iter()
                        .copied()
                        .filter(|pid| {
                            !self.disembarked_units.contains(pid)
                                && !self.removed_units.contains(pid)
                        })
                        .collect();
                    (lethal, passengers)
                })
            };
            if !self.remove_unit_record(world, cur_id) {
                continue;
            }
            if let Some((lethal, passengers)) = passenger_info {
                for &pid in &passengers {
                    self.disembarked_units.insert(pid);
                }
                if lethal {
                    for pid in passengers {
                        queue.push_back(pid);
                    }
                }
            }
        }
    }

    fn remove_without_wreck_unit(&mut self, world: &SimWorld, root: UnitId) {
        let mut pending = vec![root];
        while let Some(cur_id) = pending.pop() {
            let passenger_info = if self.projected_spawns.contains_key(&cur_id) {
                None
            } else {
                world.unit(cur_id).map(|u| {
                    let lethal = world.unit_profile(u.unit_type).kill_passengers_on_death;
                    let passengers: Vec<UnitId> = u
                        .passengers
                        .iter()
                        .copied()
                        .filter(|pid| {
                            !self.disembarked_units.contains(pid)
                                && !self.removed_units.contains(pid)
                        })
                        .collect();
                    (lethal, passengers)
                })
            };
            if !self.remove_unit_record(world, cur_id) {
                continue;
            }
            if let Some((lethal, passengers)) = passenger_info {
                for &pid in &passengers {
                    self.disembarked_units.insert(pid);
                }
                if lethal {
                    pending.extend(passengers);
                }
            }
        }
    }

    fn remove_delete_at_unit(&mut self, world: &SimWorld, root: UnitId) {
        let mut pending = vec![(root, false)];
        while let Some((id, visited)) = pending.pop() {
            if !visited && !self.projected_spawns.contains_key(&id) {
                let passengers: Vec<UnitId> = world
                    .unit(id)
                    .map(|u| {
                        u.passengers
                            .iter()
                            .copied()
                            .filter(|pid| {
                                !self.disembarked_units.contains(pid)
                                    && !self.removed_units.contains(pid)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                if !passengers.is_empty() {
                    pending.push((id, true));
                    pending.extend(passengers.into_iter().rev().map(|child| (child, false)));
                    continue;
                }
            }
            self.remove_without_wreck_unit(world, id);
        }
    }

    fn remove_brush_delete_unit(&mut self, world: &SimWorld, root: UnitId) {
        let mut pending = vec![root];
        while let Some(current) = pending.pop() {
            if !self.projected_spawns.contains_key(&current)
                && let Some(u) = world.unit(current)
            {
                pending.extend(u.passengers.iter().copied().filter(|pid| {
                    !self.disembarked_units.contains(pid) && !self.removed_units.contains(pid)
                }));
            }
            self.remove_without_wreck_unit(world, current);
        }
    }

    /// Applies the same-tick ownership, removal, spawn, surrender, alliance, share opt-out, and
    /// fog-reveal effects of an already-admitted [`ReplayCommand`].
    #[expect(
        clippy::too_many_lines,
        reason = "mirrors all SimWorld same-tick ownership, removal, spawn, surrender, alliance, and fog commands"
    )]
    pub fn record_admitted_command(&mut self, world: &SimWorld, entry: &ReplayCommand) {
        match entry {
            ReplayCommand::SandboxSpawnUnit {
                team,
                unit_type,
                pos,
                count,
            } => {
                if let Some(proto) = world.registry().unit(*unit_type) {
                    let (eff_team, eff_owner) = if matches!(
                        proto.traits.behavior,
                        Some(rw_types::UnitBehavior::Deposit { .. })
                    ) {
                        (rw_sim::world::NEUTRAL_TEAM, rw_sim::world::NEUTRAL_OWNER)
                    } else {
                        let owner = self
                            .resolve_default_owner_for_team(world, *team)
                            .or_else(|| {
                                world
                                    .config()
                                    .players
                                    .iter()
                                    .find(|p| {
                                        self.player_teams.get(&p.id).copied().unwrap_or(p.team)
                                            == *team
                                    })
                                    .map(|p| p.id)
                            })
                            .unwrap_or(PlayerId(team.0));
                        (*team, owner)
                    };
                    let is_structure = world.unit_profile(*unit_type).is_structure;
                    let n = (*count).max(1);
                    for i in 0..n {
                        let jitter = Vec2Fx::new(
                            Fixed::from_int(i16::try_from(i % 8).unwrap_or(0)),
                            Fixed::from_int(i16::try_from(i / 8).unwrap_or(0)),
                        );
                        let spawn_pos = world.map().clamp_world_pos(*pos + jitter);
                        let visibility = projected_spawn_visibility_flags(
                            world,
                            *unit_type,
                            proto.move_domain,
                            spawn_pos,
                        );
                        let _ = self.push_projected_spawn(
                            world,
                            spawn_pos,
                            eff_team,
                            eff_owner,
                            *unit_type,
                            proto.move_domain,
                            is_structure,
                            false,
                            visibility,
                        );
                    }
                }
            }
            ReplayCommand::SandboxSpawnUnitOwned {
                team,
                owner,
                unit_type,
                pos,
                count,
            } => {
                if let Some(proto) = world.registry().unit(*unit_type) {
                    let (eff_team, eff_owner) = if matches!(
                        proto.traits.behavior,
                        Some(rw_types::UnitBehavior::Deposit { .. })
                    ) {
                        (rw_sim::world::NEUTRAL_TEAM, rw_sim::world::NEUTRAL_OWNER)
                    } else {
                        (*team, *owner)
                    };
                    let is_structure = world.unit_profile(*unit_type).is_structure;
                    let n = (*count).max(1);
                    for i in 0..n {
                        let jitter = Vec2Fx::new(
                            Fixed::from_int(i16::try_from(i % 8).unwrap_or(0)),
                            Fixed::from_int(i16::try_from(i / 8).unwrap_or(0)),
                        );
                        let spawn_pos = world.map().clamp_world_pos(*pos + jitter);
                        let visibility = projected_spawn_visibility_flags(
                            world,
                            *unit_type,
                            proto.move_domain,
                            spawn_pos,
                        );
                        let _ = self.push_projected_spawn(
                            world,
                            spawn_pos,
                            eff_team,
                            eff_owner,
                            *unit_type,
                            proto.move_domain,
                            is_structure,
                            false,
                            visibility,
                        );
                    }
                }
            }
            ReplayCommand::SandboxCloneAt { pos, count } => {
                let max_r_raw = u128::from(Fixed::from_int(3).to_raw().unsigned_abs());
                let max_r_sq = max_r_raw.saturating_mul(max_r_raw);
                let pre_step_candidate = world
                    .units()
                    .dense_slice()
                    .iter()
                    .filter(|u| {
                        !self.is_removed(u.id)
                            && !self.is_unit_embarked(world, u.id)
                            && pos.distance_sq_raw(u.pos) <= max_r_sq
                    })
                    .min_by_key(|u| (pos.distance_sq_raw(u.pos), u.id))
                    .and_then(|u| {
                        self.unit_ownership(world, u.id).map(|(team, owner)| {
                            (
                                (pos.distance_sq_raw(u.pos), u.id),
                                ProjectedSpawn {
                                    id: u.id,
                                    spawn_order: 0,
                                    pos: u.pos,
                                    team,
                                    owner,
                                    unit_type: u.unit_type,
                                    move_domain: u.move_domain,
                                    is_structure: u.is_structure,
                                    under_construction: u.under_construction,
                                    visibility: ProjectedVisibilityFlags {
                                        is_stealth: u.is_stealth,
                                        is_submerged: u.is_submerged,
                                    },
                                },
                            )
                        })
                    });
                let projected_candidate = self
                    .projected_spawns
                    .values()
                    .filter(|sp| pos.distance_sq_raw(sp.pos) <= max_r_sq)
                    .min_by_key(|sp| (pos.distance_sq_raw(sp.pos), sp.id))
                    .map(|sp| ((pos.distance_sq_raw(sp.pos), sp.id), *sp));
                let nearest = match (pre_step_candidate, projected_candidate) {
                    (Some(a), Some(b)) => Some(if a.0 <= b.0 { a.1 } else { b.1 }),
                    (Some(a), None) => Some(a.1),
                    (None, Some(b)) => Some(b.1),
                    (None, None) => None,
                };
                if let Some(src) = nearest
                    && let Some(proto) = world.registry().unit(src.unit_type)
                {
                    let (eff_team, eff_owner, eff_under_construction) = if matches!(
                        proto.traits.behavior,
                        Some(rw_types::UnitBehavior::Deposit { .. })
                    ) {
                        (
                            rw_sim::world::NEUTRAL_TEAM,
                            rw_sim::world::NEUTRAL_OWNER,
                            false,
                        )
                    } else {
                        (src.team, src.owner, src.under_construction)
                    };
                    let over_cliff = world.unit_profile(src.unit_type).over_cliff;
                    let n = (*count).max(1);
                    for i in 0..n {
                        let jitter = Vec2Fx::new(
                            Fixed::from_int(1 + i16::try_from(i % 8).unwrap_or(0)),
                            Fixed::from_int(i16::try_from(i / 8).unwrap_or(0)),
                        );
                        let raw_pos = world.map().clamp_world_pos(src.pos + jitter);
                        let Some(spawn_pos) = projected_nearest_passable_pos_near_ext(
                            world,
                            raw_pos,
                            src.pos,
                            src.move_domain,
                            over_cliff,
                            8,
                        ) else {
                            continue;
                        };
                        let _ = self.push_projected_spawn(
                            world,
                            spawn_pos,
                            eff_team,
                            eff_owner,
                            src.unit_type,
                            src.move_domain,
                            src.is_structure,
                            eff_under_construction,
                            src.visibility,
                        );
                    }
                }
            }
            ReplayCommand::SandboxDestroyUnit { unit } => {
                self.remove_destroyed_unit(world, *unit);
            }
            ReplayCommand::SandboxKillAt { pos, radius } => {
                let r_raw = u128::from((*radius).max(Fixed::ZERO).to_raw().unsigned_abs());
                let r_sq = r_raw.saturating_mul(r_raw);
                let mut targets: Vec<UnitId> = world
                    .units()
                    .dense_slice()
                    .iter()
                    .filter(|u| {
                        !self.is_removed(u.id)
                            && !self.is_unit_embarked(world, u.id)
                            && pos.distance_sq_raw(u.pos) <= r_sq
                    })
                    .map(|u| u.id)
                    .chain(
                        self.projected_spawns
                            .values()
                            .filter(|sp| pos.distance_sq_raw(sp.pos) <= r_sq)
                            .map(|sp| sp.id),
                    )
                    .collect();
                targets.sort_unstable();
                for uid in targets {
                    self.remove_destroyed_unit(world, uid);
                }
            }
            ReplayCommand::SandboxDeleteAt { pos, radius } => {
                let r_raw = u128::from((*radius).max(Fixed::ZERO).to_raw().unsigned_abs());
                let r_sq = r_raw.saturating_mul(r_raw);
                let mut targets: Vec<UnitId> = world
                    .units()
                    .dense_slice()
                    .iter()
                    .filter(|u| {
                        !self.is_removed(u.id)
                            && !self.is_unit_embarked(world, u.id)
                            && pos.distance_sq_raw(u.pos) <= r_sq
                    })
                    .map(|u| u.id)
                    .chain(
                        self.projected_spawns
                            .values()
                            .filter(|sp| pos.distance_sq_raw(sp.pos) <= r_sq)
                            .map(|sp| sp.id),
                    )
                    .collect();
                targets.sort_unstable();
                for uid in targets {
                    self.remove_delete_at_unit(world, uid);
                }
            }
            ReplayCommand::SandboxBrush { pos, tool } => {
                if world.is_sandbox() {
                    match tool {
                        rw_types::SandboxBrush::Kill | rw_types::SandboxBrush::Delete => {
                            let radius =
                                u128::from(Fixed::from_ratio(5, 2).to_raw().unsigned_abs());
                            let r_sq = radius.saturating_mul(radius);
                            let mut targets: Vec<(u8, u64, UnitId)> = world
                                .units()
                                .dense_slice()
                                .iter()
                                .filter(|u| {
                                    !self.is_removed(u.id)
                                        && !self.is_unit_embarked(world, u.id)
                                        && u.is_alive_hp()
                                        && pos.distance_sq_raw(u.pos) < r_sq
                                })
                                .map(|u| (0_u8, u.creation_seq, u.id))
                                .chain(
                                    self.projected_spawns
                                        .values()
                                        .filter(|sp| pos.distance_sq_raw(sp.pos) < r_sq)
                                        .map(|sp| (1_u8, sp.spawn_order, sp.id)),
                                )
                                .collect();
                            targets.sort_unstable();
                            for (_, _, uid) in targets {
                                if *tool == rw_types::SandboxBrush::Delete {
                                    self.remove_brush_delete_unit(world, uid);
                                } else {
                                    self.remove_destroyed_unit(world, uid);
                                }
                            }
                        }
                        rw_types::SandboxBrush::Clone => {
                            let radius =
                                u128::from(Fixed::from_ratio(5, 2).to_raw().unsigned_abs());
                            let r_sq = radius.saturating_mul(radius);
                            let mut sources: Vec<((u8, u64, UnitId), ProjectedSpawn)> = world
                                .units()
                                .dense_slice()
                                .iter()
                                .filter(|u| {
                                    !u.is_structure
                                        && !self.is_removed(u.id)
                                        && !self.is_unit_embarked(world, u.id)
                                        && u.is_alive_hp()
                                        && pos.distance_sq_raw(u.pos) < r_sq
                                })
                                .filter_map(|u| {
                                    self.unit_ownership(world, u.id).map(|(team, owner)| {
                                        (
                                            (0_u8, u.creation_seq, u.id),
                                            ProjectedSpawn {
                                                id: u.id,
                                                spawn_order: 0,
                                                pos: u.pos,
                                                team,
                                                owner,
                                                unit_type: u.unit_type,
                                                move_domain: u.move_domain,
                                                is_structure: false,
                                                under_construction: false,
                                                visibility: ProjectedVisibilityFlags {
                                                    is_stealth: u.is_stealth,
                                                    is_submerged: u.is_submerged,
                                                },
                                            },
                                        )
                                    })
                                })
                                .collect();
                            sources.extend(
                                self.projected_spawns
                                    .values()
                                    .filter(|sp| {
                                        !sp.is_structure && pos.distance_sq_raw(sp.pos) < r_sq
                                    })
                                    .map(|sp| ((1_u8, sp.spawn_order, sp.id), *sp)),
                            );
                            sources.sort_unstable_by_key(|&(key, _)| key);
                            sources.truncate(5);
                            for (_, src) in sources {
                                let Some(proto) = world.registry().unit(src.unit_type) else {
                                    continue;
                                };
                                let (eff_team, eff_owner) = if matches!(
                                    proto.traits.behavior,
                                    Some(rw_types::UnitBehavior::Deposit { .. })
                                ) {
                                    (rw_sim::world::NEUTRAL_TEAM, rw_sim::world::NEUTRAL_OWNER)
                                } else {
                                    (src.team, src.owner)
                                };
                                let nautilus_diving = world.unit_profile(src.unit_type).dive_model
                                    == rw_sim::specs::DiveModel::Nautilus
                                    && src.visibility.is_submerged;
                                for i in -25_i64..25 {
                                    let delta = Fixed::from_ratio(i + 2, 40);
                                    let point = world
                                        .map()
                                        .clamp_world_pos(src.pos + Vec2Fx::new(delta, delta));
                                    let mut visibility = projected_spawn_visibility_flags(
                                        world,
                                        src.unit_type,
                                        proto.move_domain,
                                        point,
                                    );
                                    visibility.is_submerged |= nautilus_diving;
                                    let _ = self.push_projected_spawn(
                                        world,
                                        point,
                                        eff_team,
                                        eff_owner,
                                        src.unit_type,
                                        src.move_domain,
                                        false,
                                        false,
                                        visibility,
                                    );
                                }
                            }
                        }
                        rw_types::SandboxBrush::FinishQueue => {}
                    }
                }
            }
            ReplayCommand::SandboxSetTeam { unit, new_team } => {
                self.apply_unit_team_transfer(world, *unit, *new_team);
            }
            ReplayCommand::SandboxSetUnitTeamAt {
                pos,
                radius,
                new_team,
            } => {
                let r_raw = u128::from((*radius).max(Fixed::ZERO).to_raw().unsigned_abs());
                let r_sq = r_raw.saturating_mul(r_raw);
                let mut targets: Vec<UnitId> = world
                    .units()
                    .dense_slice()
                    .iter()
                    .filter(|u| {
                        !self.is_removed(u.id)
                            && !self.is_unit_embarked(world, u.id)
                            && pos.distance_sq_raw(u.pos) <= r_sq
                    })
                    .map(|u| u.id)
                    .collect();
                targets.sort_unstable();
                for uid in targets {
                    self.apply_unit_team_transfer(world, uid, *new_team);
                }
                if let Some(new_owner) = self.resolve_default_owner_for_team(world, *new_team) {
                    for sp in self.projected_spawns.values_mut() {
                        if sp.team != *new_team
                            && sp.team != rw_sim::world::NEUTRAL_TEAM
                            && pos.distance_sq_raw(sp.pos) <= r_sq
                        {
                            sp.team = *new_team;
                            sp.owner = new_owner;
                        }
                    }
                }
            }
            ReplayCommand::SandboxRevealFog { team, enabled } => {
                self.reveal_all_overrides.insert(*team, *enabled);
                if !*enabled
                    && !self.revoked_reveal_fog.contains_key(team)
                    && let Some(snap) = world.fog().team_fog_snapshot(*team)
                {
                    self.revoked_reveal_fog.insert(
                        *team,
                        RawTeamFog {
                            mode: snap.fog_mode,
                            visible: snap.visible,
                            explored: snap.explored,
                        },
                    );
                }
            }
            ReplayCommand::SandboxCycleAlliance { player } => {
                let is_registered_non_observer = world
                    .config()
                    .players
                    .iter()
                    .any(|p| p.id == *player && p.control != rw_types::PlayerControl::Observer);
                if world.is_sandbox()
                    && is_registered_non_observer
                    && !world.is_player_observer(*player)
                    && let Some(cur_team) = self.resolve_player_team(world, *player)
                {
                    let next_team = TeamId(if cur_team.0 >= 4 { 0 } else { cur_team.0 + 1 });
                    self.player_teams.insert(*player, next_team);
                    let owned: Vec<UnitId> = world
                        .units()
                        .dense_slice()
                        .iter()
                        .filter(|u| {
                            self.unit_ownership(world, u.id)
                                .is_some_and(|(_, owner)| owner == *player)
                        })
                        .map(|u| u.id)
                        .collect();
                    for uid in owned {
                        self.unit_ownership.insert(uid, (next_team, *player));
                    }
                    for sp in self.projected_spawns.values_mut() {
                        if sp.owner == *player {
                            sp.team = next_team;
                        }
                    }
                    let disembark: Vec<UnitId> = world
                        .units()
                        .dense_slice()
                        .iter()
                        .filter_map(|u| {
                            let carrier_id = u.transported_by?;
                            if self.is_removed(u.id) || self.disembarked_units.contains(&u.id) {
                                return None;
                            }
                            let pass_team = self.unit_team(world, u.id)?;
                            let carrier_team = self.unit_team(world, carrier_id)?;
                            (pass_team != carrier_team).then_some(u.id)
                        })
                        .collect();
                    for pid in disembark {
                        self.disembarked_units.insert(pid);
                    }
                }
            }
            ReplayCommand::Stamped(sc) | ReplayCommand::EnqueuePending(sc) => match &sc.command {
                PlayerCommand::SetShareOptOut { opt_out } => {
                    self.share_opt_out.insert(sc.player, *opt_out);
                }
                PlayerCommand::SellStructure { structure } => {
                    if let Some(sp) = self.projected_spawns.get(structure).copied() {
                        if sp.is_structure
                            && self
                                .can_player_control_owner_team(world, sc.player, sp.team, sp.owner)
                        {
                            self.remove_without_wreck_unit(world, *structure);
                        }
                    } else if world.unit(*structure).is_some_and(|u| u.is_structure)
                        && self.can_player_control_unit(world, sc.player, *structure)
                    {
                        self.remove_without_wreck_unit(world, *structure);
                    }
                }
                PlayerCommand::CancelConstruction { structure } => {
                    if let Some(sp) = self.projected_spawns.get(structure).copied() {
                        if sp.under_construction
                            && self
                                .can_player_control_owner_team(world, sc.player, sp.team, sp.owner)
                        {
                            self.remove_without_wreck_unit(world, *structure);
                        }
                    } else if world.unit(*structure).is_some_and(|u| u.under_construction)
                        && self.can_player_control_unit(world, sc.player, *structure)
                    {
                        self.remove_without_wreck_unit(world, *structure);
                    }
                }
                PlayerCommand::Surrender => {
                    let registered_non_observer = world.config().players.iter().any(|slot| {
                        slot.id == sc.player && slot.control != rw_types::PlayerControl::Observer
                    });
                    if !registered_non_observer
                        || world.has_surrendered(sc.player)
                        || self.surrendered_players.contains(&sc.player)
                    {
                        return;
                    }
                    let _ = self.ensure_allocator(world);
                    let dense_keys: Vec<UnitId> = self
                        .allocator
                        .as_ref()
                        .map(|alloc| alloc.dense_keys.clone())
                        .unwrap_or_default();
                    let owned_units: Vec<UnitId> = dense_keys
                        .into_iter()
                        .filter(|&uid| {
                            self.projected_spawns.get(&uid).map_or_else(
                                || {
                                    self.unit_ownership(world, uid)
                                        .is_some_and(|(_, owner)| owner == sc.player)
                                },
                                |sp| sp.owner == sc.player,
                            )
                        })
                        .collect();
                    for &cid in &owned_units {
                        if !self.projected_spawns.contains_key(&cid)
                            && let Some(c) = world.unit(cid)
                        {
                            let allied: Vec<UnitId> = c
                                .passengers
                                .iter()
                                .copied()
                                .filter(|&pid| {
                                    !self.disembarked_units.contains(&pid)
                                        && self
                                            .unit_ownership(world, pid)
                                            .is_some_and(|(_, owner)| owner != sc.player)
                                })
                                .collect();
                            for pid in allied {
                                self.disembarked_units.insert(pid);
                            }
                        }
                    }
                    for uid in owned_units {
                        self.remove_destroyed_unit(world, uid);
                    }
                    self.surrendered_players.insert(sc.player);
                }
                _ => {}
            },
            ReplayCommand::SellStructure { team, structure } => {
                if *team != rw_sim::world::NEUTRAL_TEAM {
                    let matches_projected = self
                        .projected_spawns
                        .get(structure)
                        .is_some_and(|sp| sp.is_structure && sp.team == *team);
                    let matches_pre_step = world.unit(*structure).is_some_and(|u| u.is_structure)
                        && self.unit_team(world, *structure) == Some(*team);
                    if matches_projected || matches_pre_step {
                        self.remove_without_wreck_unit(world, *structure);
                    }
                }
            }
            ReplayCommand::CancelConstruction { team, structure } => {
                let matches_projected = self
                    .projected_spawns
                    .get(structure)
                    .is_some_and(|sp| sp.under_construction && sp.team == *team);
                let matches_pre_step = world.unit(*structure).is_some_and(|u| u.under_construction)
                    && self.unit_team(world, *structure) == Some(*team);
                if matches_projected || matches_pre_step {
                    self.remove_without_wreck_unit(world, *structure);
                }
            }
            _ => {}
        }
    }
}

fn fog_resolve_player_team(world: &SimWorld, player: PlayerId) -> Option<TeamId> {
    world
        .config()
        .players
        .iter()
        .find(|p| p.id == player)
        .map(|p| p.team)
        .or_else(|| {
            world
                .resolved_ai_actors()
                .into_iter()
                .find(|a| a.player == player)
                .map(|a| a.team)
        })
}

#[expect(
    clippy::too_many_lines,
    reason = "enforces Fog-of-War visibility and exploration filtering across all PlayerCommand variants"
)]
fn player_command_allowed_under_fog(
    world: &SimWorld,
    fog_state: &FogAdmissionState,
    player: PlayerId,
    team: TeamId,
    command: &PlayerCommand,
) -> bool {
    let all_controlled = |ids: &[UnitId]| {
        ids.iter()
            .all(|&id| fog_state.can_player_control_unit(world, player, id))
    };
    match command {
        PlayerCommand::Move { units, .. }
        | PlayerCommand::AttackMove { units, .. }
        | PlayerCommand::Patrol { units, .. }
        | PlayerCommand::Stop { units }
        | PlayerCommand::SetFormation { units, .. }
        | PlayerCommand::SetStance { units, .. }
        | PlayerCommand::MoveSquad { units, .. }
        | PlayerCommand::DesktopMove { units, .. }
        | PlayerCommand::RefineRoute { units, .. }
        | PlayerCommand::Reclaim {
            builders: units, ..
        }
        | PlayerCommand::ReclaimQueued {
            builders: units, ..
        }
        | PlayerCommand::UnloadTransportNow { transports: units }
        | PlayerCommand::CancelUnloadTransport { transports: units }
        | PlayerCommand::SetSubmerged { units, .. } => all_controlled(units),
        PlayerCommand::AttackTarget { units, target, .. } => {
            all_controlled(units)
                && fog_state.is_unit_visible(world, team, *target, true)
                && fog_state
                    .unit_team(world, *target)
                    .is_some_and(|t| SimWorld::are_teams_hostile(team, t))
        }
        PlayerCommand::AttackAttachment {
            units,
            target,
            slot,
            generation,
            ..
        } => {
            all_controlled(units)
                && fog_state.is_attachment_target_visible(world, team, *target, *slot, *generation)
        }
        PlayerCommand::Guard { units, target }
        | PlayerCommand::GuardQueued { units, target, .. } => {
            all_controlled(units) && fog_state.is_unit_visible(world, team, *target, true)
        }
        PlayerCommand::Repair {
            builders: units,
            target,
        }
        | PlayerCommand::RepairQueued {
            builders: units,
            target,
            ..
        }
        | PlayerCommand::PickupPassenger {
            transports: units,
            passenger: target,
            ..
        } => all_controlled(units) && fog_state.is_unit_on_team(world, team, *target),
        PlayerCommand::ReclaimTarget {
            builders,
            target_wreck,
            target_unit,
            ..
        } => {
            if !all_controlled(builders) {
                return false;
            }
            if let Some(wid) = target_wreck {
                let Some(wreck) = world.wrecks().get(*wid) else {
                    return false;
                };
                if wreck.remaining_credits <= 0
                    || wreck.decay_ticks == 0
                    || !fog_state.is_wreck_visible(world, team, wreck.pos)
                {
                    return false;
                }
            }
            if let Some(uid) = target_unit
                && !fog_state.is_unit_visible(world, team, *uid, true)
            {
                return false;
            }
            true
        }
        PlayerCommand::BuildStructure {
            builders,
            structure_type,
            tile,
            ..
        } => {
            all_controlled(builders)
                && fog_state.is_placement_explored(world, team, *structure_type, *tile)
        }
        PlayerCommand::BlinkFromSlot {
            spider,
            destination,
            ..
        } => {
            if !fog_state.can_player_control_unit(world, player, *spider) {
                return false;
            }
            let clamped = world
                .map()
                .clamp_tile(world.map().world_to_tile(*destination));
            fog_state.is_tile_explored(world, team, clamped)
        }
        PlayerCommand::UseAbility {
            units,
            ability,
            target_point,
            ..
        } => {
            if !all_controlled(units) {
                return false;
            }
            let Some(ab_proto) = world.ability(*ability) else {
                return false;
            };
            match ab_proto.effect_kind() {
                rw_types::AbilityEffect::Blink => {
                    if let Some(dest) = *target_point
                        && !fog_state.is_tile_explored(
                            world,
                            team,
                            world.map().clamp_tile(world.map().world_to_tile(dest)),
                        )
                    {
                        return false;
                    }
                }
                rw_types::AbilityEffect::SpawnPods => {
                    let Some(pt) = *target_point else {
                        return false;
                    };
                    let tile = world.map().world_to_tile(pt);
                    if world.map().tile_at(tile).is_none()
                        || !fog_state.is_tile_explored(world, team, tile)
                    {
                        return false;
                    }
                }
                _ => {}
            }
            true
        }
        PlayerCommand::LoadTransport {
            transport,
            passengers,
        }
        | PlayerCommand::LoadTransportQueued {
            transport,
            passengers,
            ..
        } => fog_state.is_unit_on_team(world, team, *transport) && all_controlled(passengers),
        PlayerCommand::SetRallyTarget { factory, target } => {
            fog_state.can_player_control_unit(world, player, *factory)
                && fog_state.is_unit_on_team(world, team, *target)
        }
        PlayerCommand::QueueProduction { factory: unit, .. }
        | PlayerCommand::CancelProduction { factory: unit, .. }
        | PlayerCommand::CancelWorkAction { factory: unit, .. }
        | PlayerCommand::SetRally { factory: unit, .. }
        | PlayerCommand::SetRallyMode { factory: unit, .. }
        | PlayerCommand::UpgradeStructure {
            structure: unit, ..
        }
        | PlayerCommand::RevertStructure { structure: unit }
        | PlayerCommand::SellStructure { structure: unit }
        | PlayerCommand::CancelUpgrade { structure: unit }
        | PlayerCommand::CancelConstruction { structure: unit }
        | PlayerCommand::UnloadTransport {
            transport: unit, ..
        }
        | PlayerCommand::UnloadTransportQueued {
            transport: unit, ..
        }
        | PlayerCommand::QueueNukeMissile { silo: unit, .. }
        | PlayerCommand::LaunchNuke { silo: unit, .. }
        | PlayerCommand::QueueAntiNuke { launcher: unit, .. }
        | PlayerCommand::ModularSlotAction { unit, .. } => {
            fog_state.can_player_control_unit(world, player, *unit)
        }
        PlayerCommand::TeamPing { .. }
        | PlayerCommand::AiDirectiveUpdate { .. }
        | PlayerCommand::SetShareOptOut { .. } => true,
        PlayerCommand::Surrender => fog_state.player_can_surrender(world, player),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "enforces Fog-of-War visibility and team ownership filtering across all ReplayCommand variants"
)]
fn replay_command_allowed_under_fog(
    world: &SimWorld,
    fog_state: &FogAdmissionState,
    entry: &ReplayCommand,
) -> bool {
    if entry.is_sandbox_command() {
        return false;
    }
    match entry {
        ReplayCommand::Stamped(sc) | ReplayCommand::EnqueuePending(sc) => {
            let Some(team) = fog_state.resolve_player_team(world, sc.player) else {
                return false;
            };
            player_command_allowed_under_fog(world, fog_state, sc.player, team, &sc.command)
        }
        ReplayCommand::GuardQueued {
            team,
            units,
            target,
            ..
        } => {
            units
                .iter()
                .all(|&id| fog_state.is_unit_on_team(world, *team, id))
                && fog_state.is_unit_visible(world, *team, *target, true)
        }
        ReplayCommand::RepairQueued {
            team,
            builders: units,
            target,
            ..
        } => {
            units
                .iter()
                .all(|&id| fog_state.is_unit_on_team(world, *team, id))
                && fog_state.is_unit_on_team(world, *team, *target)
        }
        ReplayCommand::SetRallyTarget {
            team,
            factory,
            target,
        } => {
            fog_state.is_unit_on_team(world, *team, *factory)
                && fog_state.is_unit_on_team(world, *team, *target)
        }
        ReplayCommand::MoveSquad { team, units, .. }
        | ReplayCommand::RefineRoute { team, units, .. }
        | ReplayCommand::ReclaimQueued {
            team,
            builders: units,
            ..
        }
        | ReplayCommand::SetSubmerged { team, units, .. } => units
            .iter()
            .all(|&id| fog_state.is_unit_on_team(world, *team, id)),
        ReplayCommand::LoadTransportQueued {
            team,
            transport,
            passengers,
            ..
        } => {
            fog_state.is_unit_on_team(world, *team, *transport)
                && passengers
                    .iter()
                    .all(|&id| fog_state.is_unit_on_team(world, *team, id))
        }
        ReplayCommand::UpgradeStructure {
            team,
            structure: unit,
            ..
        }
        | ReplayCommand::RevertStructure {
            team,
            structure: unit,
        }
        | ReplayCommand::SellStructure {
            team,
            structure: unit,
        }
        | ReplayCommand::CancelUpgrade {
            team,
            structure: unit,
        }
        | ReplayCommand::CancelConstruction {
            team,
            structure: unit,
        }
        | ReplayCommand::SetRallyMode {
            team,
            factory: unit,
            ..
        }
        | ReplayCommand::QueueNukeMissile {
            team, silo: unit, ..
        }
        | ReplayCommand::QueueAntiNuke {
            team,
            launcher: unit,
            ..
        }
        | ReplayCommand::ModularSlotAction {
            team, spider: unit, ..
        }
        | ReplayCommand::UnloadTransportQueued {
            team,
            transport: unit,
            ..
        } => fog_state.is_unit_on_team(world, *team, *unit),
        ReplayCommand::AiDirectiveUpdate { .. } => true,
        _ => false,
    }
}

/// The command, event and checkpoint cursors for a single replay world.
#[derive(Clone, Debug)]
pub struct ReplayTimeline {
    authority: CommandAuthority,
    replay: ReplayFile,
    frame_cursor: usize,
    checkpoint_cursor: usize,
    tree_edit_cursor: usize,
    registry_transition_cursor: usize,
    income_transition_cursor: usize,
    player_income_transition_cursor: usize,
    enqueued_frame_tick: Option<Tick>,
    verified_checkpoints: usize,
}

impl ReplayTimeline {
    fn new(replay: ReplayFile) -> Self {
        Self {
            replay,
            authority: CommandAuthority::default(),
            frame_cursor: 0,
            checkpoint_cursor: 0,
            tree_edit_cursor: 0,
            registry_transition_cursor: 0,
            income_transition_cursor: 0,
            player_income_transition_cursor: 0,
            enqueued_frame_tick: None,
            verified_checkpoints: 0,
        }
    }

    fn reset(&mut self, world: &mut SimWorld) {
        self.authority = CommandAuthority::default();
        self.frame_cursor = 0;
        self.checkpoint_cursor = 0;
        self.tree_edit_cursor = 0;
        self.registry_transition_cursor = 0;
        self.income_transition_cursor = 0;
        self.player_income_transition_cursor = 0;
        self.enqueued_frame_tick = None;
        self.verified_checkpoints = 0;
        if self.replay.header.total_ticks == 0 {
            self.apply_transitions_up_to(world, Tick::ZERO);
        }
    }

    /// The unmodified recording, including transitions and the original checksum layout.
    #[must_use]
    pub const fn replay(&self) -> &ReplayFile {
        &self.replay
    }

    /// The execution-time [`CommandAuthority`] accumulated through the current playback tick.
    #[must_use]
    pub const fn authority(&self) -> &CommandAuthority {
        &self.authority
    }

    fn has_unapplied_frame_enqueues_at(&self, tick: Tick) -> bool {
        if self.enqueued_frame_tick == Some(tick) {
            return false;
        }
        let mut idx = self.frame_cursor;
        while let Some(frame) = self.replay.frames.get(idx) {
            if frame.tick > tick {
                break;
            }
            if frame.tick == tick
                && frame
                    .commands
                    .iter()
                    .any(|c| matches!(c, ReplayCommand::EnqueuePending(_)))
            {
                return true;
            }
            idx = idx.saturating_add(1);
        }
        false
    }

    fn apply_frame_enqueues_at(&mut self, world: &mut SimWorld, tick: Tick) {
        if self.enqueued_frame_tick == Some(tick) {
            return;
        }
        let mut idx = self.frame_cursor;
        let mut applied_any = false;
        while let Some(frame) = self.replay.frames.get(idx) {
            if frame.tick > tick {
                break;
            }
            if frame.tick == tick {
                for cmd in &frame.commands {
                    if let ReplayCommand::EnqueuePending(sc) = cmd {
                        let _ = world.queue_command(sc.clone());
                        applied_any = true;
                    }
                }
            }
            idx = idx.saturating_add(1);
        }
        if applied_any {
            self.enqueued_frame_tick = Some(tick);
        }
    }

    fn apply_transitions_up_to(&mut self, world: &mut SimWorld, tick: Tick) {
        while let Some(&(at, edit)) = self.replay.tree_edits.get(self.tree_edit_cursor) {
            if at > tick {
                break;
            }
            match edit {
                TreeEdit::Spawn(p) => {
                    world.spawn_destructible_tree(p.pos, p.tree_type, p.sub_type);
                }
                TreeEdit::Damage {
                    id,
                    damage,
                    push_dir,
                } => {
                    world.damage_destructible_tree(id as usize, damage, push_dir);
                }
            }
            self.tree_edit_cursor += 1;
        }
        while let Some((t, reg)) = self
            .replay
            .registry_transitions
            .get(self.registry_transition_cursor)
        {
            if *t > tick {
                break;
            }
            world.swap_registry(Arc::new(reg.clone()));
            self.registry_transition_cursor = self.registry_transition_cursor.saturating_add(1);
        }
        while let Some(&(t, team, mult)) = self
            .replay
            .income_multiplier_transitions
            .get(self.income_transition_cursor)
        {
            if t > tick {
                break;
            }
            world.set_team_income_multiplier(team, mult);
            self.income_transition_cursor = self.income_transition_cursor.saturating_add(1);
        }
        while let Some(&(t, player, mult)) = self
            .replay
            .player_income_multiplier_transitions
            .get(self.player_income_transition_cursor)
        {
            if t > tick {
                break;
            }
            world.set_player_income_multiplier(player, mult);
            self.player_income_transition_cursor =
                self.player_income_transition_cursor.saturating_add(1);
        }
        self.apply_frame_enqueues_at(world, tick);
    }

    /// Steps the world returned by [`ReplayPlayer::into_timeline`], returning its events,
    /// or `None` at the end of playback. A failed checkpoint stops playback at that tick.
    ///
    /// # Errors
    /// Returns the first checkpoint mismatch.
    pub fn step(
        &mut self,
        world: &mut SimWorld,
        sink: Option<&mut dyn ModEventSink>,
    ) -> Result<Option<rw_sim::TickEvents>, Box<DesyncReport>> {
        self.verify_current_checkpoints(world)?;
        if world.tick().0 >= self.replay.header.total_ticks {
            return Ok(None);
        }
        let tick = world.tick();
        self.apply_transitions_up_to(world, tick);
        let enqueues_already_applied = self.enqueued_frame_tick == Some(tick);
        let mut direct_commands = Vec::new();
        while let Some(frame) = self.replay.frames.get(self.frame_cursor) {
            if frame.tick < tick {
                self.frame_cursor = self.frame_cursor.saturating_add(1);
                continue;
            }
            if frame.tick == tick {
                for cmd in &frame.commands {
                    if let ReplayCommand::EnqueuePending(sc) = cmd {
                        if !enqueues_already_applied {
                            let _ = world.queue_command(sc.clone());
                        }
                    } else {
                        direct_commands.push(cmd.to_sim_command());
                    }
                }
                self.frame_cursor = self.frame_cursor.saturating_add(1);
                continue;
            }
            break;
        }

        // `SimWorld::step_with_hooks` drains `pending_commands` for `tick` in canonical
        // `(player, sequence)` order before executing direct commands, so admit them into
        // `self.authority` first to keep concessions synchronized on the exact execution tick.
        if let Some(pending) = world.pending_commands().get(&tick) {
            let mut scheduled = pending.clone();
            scheduled.sort_by_key(|c| (c.player, c.sequence));
            for sc in scheduled {
                let mut pending_cmd = SimCommand::from(sc);
                let _ = self.authority.admit(world, &mut pending_cmd);
            }
        }

        let mut sim_commands = Vec::with_capacity(direct_commands.len());
        for mut command in direct_commands {
            if self.authority.admit(world, &mut command) {
                sim_commands.push(command);
            }
        }

        let events = world.step_with_hooks(&sim_commands, sink);
        self.authority
            .conceded
            .extend(world.surrendered_players().iter().copied());
        let post_tick = world.tick();
        if post_tick.0 >= self.replay.header.total_ticks {
            self.apply_transitions_up_to(world, post_tick);
        }

        self.verify_current_checkpoints(world)?;
        Ok(Some(events))
    }

    fn verify_current_checkpoints(
        &mut self,
        world: &mut SimWorld,
    ) -> Result<(), Box<DesyncReport>> {
        let post_tick = world.tick();
        while let Some(&expected_cs) = self.replay.checkpoints.get(self.checkpoint_cursor) {
            if expected_cs.tick < post_tick {
                self.checkpoint_cursor = self.checkpoint_cursor.saturating_add(1);
                continue;
            }
            if expected_cs.tick == post_tick {
                let mut actual_cs = world.checksums();
                let mut report_opt =
                    compare_checksums(post_tick, PlayerId(0), expected_cs, PlayerId(1), actual_cs);
                if report_opt.is_some() {
                    let has_pending_at_post = self
                        .replay
                        .tree_edits
                        .get(self.tree_edit_cursor)
                        .is_some_and(|(t, _)| *t == post_tick)
                        || self
                            .replay
                            .registry_transitions
                            .get(self.registry_transition_cursor)
                            .is_some_and(|(t, _)| *t == post_tick)
                        || self
                            .replay
                            .income_multiplier_transitions
                            .get(self.income_transition_cursor)
                            .is_some_and(|(t, _, _)| *t == post_tick)
                        || self
                            .replay
                            .player_income_multiplier_transitions
                            .get(self.player_income_transition_cursor)
                            .is_some_and(|(t, _, _)| *t == post_tick)
                        || self.has_unapplied_frame_enqueues_at(post_tick);
                    if has_pending_at_post {
                        self.apply_transitions_up_to(world, post_tick);
                        actual_cs = world.checksums();
                        report_opt = compare_checksums(
                            post_tick,
                            PlayerId(0),
                            expected_cs,
                            PlayerId(1),
                            actual_cs,
                        );
                    }
                }
                if let Some(report) = report_opt {
                    return Err(Box::new(report));
                }
                self.checkpoint_cursor += 1;
                self.verified_checkpoints = self.verified_checkpoints.saturating_add(1);
                continue;
            }
            break;
        }
        Ok(())
    }
}

/// Deterministic `.rwr` replay player supporting step, `2x/4x/8x` fast-forward, restart, and seek.
#[derive(Debug)]
pub struct ReplayPlayer {
    timeline: ReplayTimeline,
    map_override: Option<MapData>,
    registry: Option<Arc<BakedRegistry>>,
    mode: Option<rw_modding::GameModeProto>,
    world: SimWorld,
    speed: ReplaySpeed,
    paused: bool,
    perspective: Option<TeamId>,
    respect_fog: bool,
}

impl ReplayPlayer {
    /// Creates a [`ReplayPlayer`] using the default baseline map & cyberpunk registry.
    ///
    /// # Errors
    /// Returns [`NetError::Sim`] if [`SimWorld`] construction fails.
    pub fn new(replay: ReplayFile) -> Result<Self, NetError> {
        Self::with_world_assets(replay, None, None)
    }

    /// Creates a [`ReplayPlayer`] with explicit map and/or baked mod registry overrides.
    ///
    /// # Errors
    /// Returns [`NetError::InvalidFrame`] if structural bounds fail or [`NetError::Sim`] if
    /// [`SimWorld`] construction fails.
    pub fn with_world_assets(
        replay: ReplayFile,
        map_override: Option<MapData>,
        registry: Option<Arc<BakedRegistry>>,
    ) -> Result<Self, NetError> {
        Self::with_assets_and_mode(replay, map_override, registry, None)
    }

    /// Builds a player with explicit map, registry, and installed game-mode assets.
    ///
    /// # Errors
    /// Returns a structural validation, asset mismatch, or world initialization error.
    pub fn with_assets_and_mode(
        replay: ReplayFile,
        map_override: Option<MapData>,
        registry: Option<Arc<BakedRegistry>>,
        mode: Option<rw_modding::GameModeProto>,
    ) -> Result<Self, NetError> {
        validate_replay_structure(&replay)?;
        if let Some(reg) = &registry {
            reg.validate()
                .map_err(|err| NetError::InvalidFrame(format!("invalid registry: {err}")))?;
        }
        let initial_reg = replay
            .initial_registry
            .as_ref()
            .map(|r| Arc::new(r.clone()))
            .or_else(|| registry.clone());
        let world = build_sim_world(
            &replay,
            map_override.as_ref(),
            initial_reg.as_ref(),
            mode.as_ref(),
        )?;
        let mut player = Self {
            timeline: ReplayTimeline::new(replay),
            map_override,
            registry,
            mode,
            world,
            speed: ReplaySpeed::X1,
            paused: false,
            perspective: None,
            respect_fog: false,
        };
        if player.total_ticks() == 0 {
            player
                .timeline
                .apply_transitions_up_to(&mut player.world, Tick::ZERO);
        }
        Ok(player)
    }

    /// Returns the currently active playback speed.
    #[must_use]
    pub const fn speed(&self) -> ReplaySpeed {
        self.speed
    }

    /// Sets the playback speed multiplier (`1x`, `2x`, `4x`, `8x`).
    pub const fn set_speed(&mut self, speed: ReplaySpeed) {
        self.speed = speed;
    }

    /// Returns `true` if replay playback is paused (`step_at_speed` advances `0` ticks while paused).
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    /// Pauses or resumes replay playback.
    pub const fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    /// Returns the currently selected viewer perspective (`None` = omniscient observer).
    #[must_use]
    pub const fn perspective(&self) -> Option<TeamId> {
        self.perspective
    }

    /// Switches viewer perspective (`Some(team)` for a specific team, `None` for omniscient observer).
    pub const fn set_perspective(&mut self, perspective: Option<TeamId>) {
        self.perspective = perspective;
    }

    /// Returns `true` when [`Self::perspective_snapshot`] filters hidden enemies, projectiles,
    /// wrecks, and fog strictly to [`Self::perspective`].
    #[must_use]
    pub const fn respect_fog(&self) -> bool {
        self.respect_fog
    }

    /// Enables or disables Fog-of-War filtering for [`Self::perspective_snapshot`].
    pub const fn set_respect_fog(&mut self, respect_fog: bool) {
        self.respect_fog = respect_fog;
    }

    /// Builds a [`WorldRenderSnapshot`] honoring the currently selected [`Self::perspective`]
    /// and [`Self::respect_fog`] settings (returning omniscient state when `perspective` is `None`
    /// or `respect_fog` is `false`, and strictly fog-filtered team view otherwise).
    #[must_use]
    pub fn perspective_snapshot(&self) -> WorldRenderSnapshot {
        let mut snap = self.world.snapshot();
        if !self.respect_fog {
            return snap;
        }
        let Some(viewer) = self.perspective else {
            return snap;
        };
        let tile_size = snap.tile_size;
        let fog_active = !self.world.fog().is_reveal_all(viewer);
        let pos_visible = |pos: Vec2Fx| -> bool {
            self.world
                .fog()
                .tile_state(viewer, TilePos::from_world(pos, tile_size))
                == FogState::Visible
        };
        let pos_stealth_detected = |pos: Vec2Fx| -> bool {
            self.world
                .fog()
                .is_tile_stealth_detected(viewer, TilePos::from_world(pos, tile_size))
        };
        snap.units.retain(|u| {
            u.team == viewer || self.world.unit_visibility(viewer, u.id) == UnitVisibility::Visible
        });
        for u in &mut snap.units {
            if u.team != viewer {
                u.stance = rw_types::Stance::HoldPosition;
                u.active_order_id = None;
                u.has_active_order = false;
                u.queued_waypoints.clear();
                u.nuke_charge_pct = 0;
                u.stored_nukes = 0;
                u.stored_anti_nukes = 0;
                u.passenger_count = 0;
                u.kills = 0;
                u.energy = Fixed::ZERO;
                u.modular_slots = [rw_sim::ModularSlotState::empty(); 6];
            }
        }
        snap.teams.retain(|t| t.team == viewer);
        snap.players.retain(|p| p.team == viewer);
        snap.fog.retain(|f| f.team == viewer);
        snap.projectiles
            .retain(|p| self.world.is_projectile_visible(viewer, p, false));
        snap.wrecks.retain(|w| !fog_active || pos_visible(w.pos));
        snap.active_effects.retain(|fx| {
            let stealth_gated = fx.actor_stealth && fx.actor_team != Some(viewer);
            match &fx.kind {
                VisualEffectKind::OrderRipple { team, .. } => *team == viewer,
                VisualEffectKind::MuzzleFlash { pos, .. }
                | VisualEffectKind::Explosion { pos, .. }
                | VisualEffectKind::WaterWake { pos, .. } => {
                    (!stealth_gated || pos_stealth_detected(*pos))
                        && (!fog_active || pos_visible(*pos))
                }
                VisualEffectKind::LightningArc { from, to, .. }
                | VisualEffectKind::FlameStream { from, to }
                | VisualEffectKind::BeamFlash { from, to, .. } => {
                    (!stealth_gated || pos_stealth_detected(*from) || pos_stealth_detected(*to))
                        && (!fog_active || pos_visible(*from) || pos_visible(*to))
                }
            }
        });
        snap
    }

    /// Returns the current simulation tick.
    #[must_use]
    pub const fn current_tick(&self) -> Tick {
        self.world.tick()
    }

    /// Returns total recorded ticks in this replay.
    #[must_use]
    pub const fn total_ticks(&self) -> u64 {
        self.timeline.replay.header.total_ticks
    }

    /// Returns `true` when playback has reached the end of the recorded replay.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.world.tick().0 >= self.timeline.replay.header.total_ticks
    }

    /// Read-only access to the live simulated [`SimWorld`].
    #[must_use]
    pub const fn world(&self) -> &SimWorld {
        &self.world
    }

    /// Read-only access to the underlying [`ReplayFile`].
    #[must_use]
    pub const fn replay(&self) -> &ReplayFile {
        &self.timeline.replay
    }

    /// Resets playback cleanly back to tick `0` from the original deterministic seed.
    ///
    /// # Errors
    /// Returns [`NetError::Sim`] if [`SimWorld`] reconstruction fails.
    pub fn restart(&mut self) -> Result<(), NetError> {
        let initial_reg = self
            .timeline
            .replay
            .initial_registry
            .as_ref()
            .map(|r| Arc::new(r.clone()))
            .or_else(|| self.registry.clone());
        self.world = build_sim_world(
            &self.timeline.replay,
            self.map_override.as_ref(),
            initial_reg.as_ref(),
            self.mode.as_ref(),
        )?;
        self.timeline.reset(&mut self.world);
        Ok(())
    }

    /// Transfers the world and its verified playback position to a host that owns the world.
    ///
    /// # Errors
    /// Returns a desync if an opening checkpoint differs.
    pub fn into_timeline(mut self) -> Result<(SimWorld, ReplayTimeline), NetError> {
        self.timeline
            .verify_current_checkpoints(&mut self.world)
            .map_err(|report| NetError::DesyncDetected {
                tick: report.tick,
                summary: report.diverged_subsystems.join(", "),
            })?;
        Ok((self.world, self.timeline))
    }

    /// Advances playback by exactly one `60 Hz` tick, returning `true` if a tick was executed
    /// or `false` if already at `total_ticks`.
    ///
    /// Verifies any matching [`SimChecksums`] checkpoint stored in the replay.
    ///
    /// # Errors
    /// Returns [`DesyncReport`] if a recorded checkpoint does not match the re-simulated state.
    pub fn step_one(&mut self) -> Result<bool, Box<DesyncReport>> {
        self.step_one_with_hooks(None)
    }

    /// Advances playback by one `60 Hz` tick with an optional deterministic [`rw_sim::ModEventSink`].
    ///
    /// # Errors
    /// Returns [`DesyncReport`] if a recorded checkpoint does not match the re-simulated state.
    pub fn step_one_with_hooks(
        &mut self,
        sink: Option<&mut dyn rw_sim::ModEventSink>,
    ) -> Result<bool, Box<DesyncReport>> {
        self.timeline
            .step(&mut self.world, sink)
            .map(|events| events.is_some())
    }

    /// Advances playback according to the active [`ReplaySpeed`] (`1x/2x/4x/8x`),
    /// returning the number of ticks actually stepped (`0` when paused or finished).
    ///
    /// # Errors
    /// Returns [`DesyncReport`] if a checkpoint mismatch is encountered.
    pub fn step_at_speed(&mut self) -> Result<u64, Box<DesyncReport>> {
        self.step_at_speed_with_hooks(None)
    }

    /// Advances playback according to the active [`ReplaySpeed`] (`1x/2x/4x/8x`) while driving
    /// an optional deterministic [`ModEventSink`], returning ticks stepped (`0` when paused).
    ///
    /// # Errors
    /// Returns [`DesyncReport`] if a checkpoint mismatch is encountered.
    pub fn step_at_speed_with_hooks(
        &mut self,
        mut sink: Option<&mut dyn ModEventSink>,
    ) -> Result<u64, Box<DesyncReport>> {
        if self.paused {
            return Ok(0);
        }
        let mut stepped = 0_u64;
        for _ in 0..self.speed.ticks_per_step() {
            let advanced = match sink.as_deref_mut() {
                Some(s) => self.step_one_with_hooks(Some(s))?,
                None => self.step_one()?,
            };
            if !advanced {
                break;
            }
            stepped = stepped.saturating_add(1);
        }
        Ok(stepped)
    }

    /// Seeks deterministically to `target_tick` (restarting from seed if seeking backward).
    ///
    /// # Errors
    /// Returns [`NetError::DesyncDetected`] if a checkpoint diverges during fast-forward, or
    /// [`NetError::Sim`] if world re-creation fails.
    pub fn seek(&mut self, target_tick: Tick) -> Result<(), NetError> {
        self.seek_with_hooks(target_tick, None)
    }

    /// Seeks deterministically to `target_tick` while driving an optional [`ModEventSink`].
    ///
    /// Note: when seeking backward (`target_tick < current_tick`), callers using stateful Luau
    /// scripts should supply a freshly initialized [`ModEventSink`] seeded from `replay.header.seed`.
    ///
    /// # Errors
    /// Returns [`NetError::DesyncDetected`] if a checkpoint diverges during fast-forward, or
    /// [`NetError::Sim`] if world re-creation fails.
    pub fn seek_with_hooks(
        &mut self,
        target_tick: Tick,
        mut sink: Option<&mut dyn ModEventSink>,
    ) -> Result<(), NetError> {
        let clamped = Tick(target_tick.0.min(self.total_ticks()));
        if clamped < self.world.tick() {
            self.restart()?;
        }
        while self.world.tick() < clamped {
            let step_res = match sink.as_deref_mut() {
                Some(s) => self.step_one_with_hooks(Some(s)),
                None => self.step_one(),
            };
            step_res.map_err(|report| NetError::DesyncDetected {
                tick: report.tick,
                summary: report.diverged_subsystems.join(", "),
            })?;
        }
        Ok(())
    }
}

/// Result returned by [`verify_replay`] and [`verify_replay_file`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ReplayVerificationReport {
    /// `true` if every tick and checkpoint reproduced bit-identically.
    pub passed: bool,
    /// Total ticks re-simulated.
    pub ticks_simulated: u64,
    /// Number of checkpoints verified against the re-simulated world.
    pub checkpoints_verified: usize,
    /// Final re-simulated [`SimChecksums`].
    pub final_checksum: SimChecksums,
    /// Exact [`DesyncReport`] if any checkpoint diverged or was tampered with.
    pub desync: Option<DesyncReport>,
}

/// Re-simulates `replay` from tick `0` and verifies every stored [`SimChecksums`] checkpoint.
///
/// # Errors
/// Returns [`NetError::Sim`] if the world cannot be initialized from the replay header.
pub fn verify_replay(replay: &ReplayFile) -> Result<ReplayVerificationReport, NetError> {
    verify_replay_with_assets(replay, None, None)
}

/// Re-simulates `replay` with explicit map and/or mod registry assets and verifies checkpoints.
///
/// # Errors
/// Returns [`NetError::Sim`] if the world cannot be initialized.
pub fn verify_replay_with_assets(
    replay: &ReplayFile,
    map_override: Option<MapData>,
    registry: Option<Arc<BakedRegistry>>,
) -> Result<ReplayVerificationReport, NetError> {
    verify_replay_with_assets_and_hooks(replay, map_override, registry, None)
}

/// Re-simulates `replay` with explicit map, registry, and optional [`rw_sim::ModEventSink`] hooks.
///
/// # Errors
/// Returns [`NetError::Sim`] if the world cannot be initialized.
pub fn verify_replay_with_assets_and_hooks(
    replay: &ReplayFile,
    map_override: Option<MapData>,
    registry: Option<Arc<BakedRegistry>>,
    sink: Option<&mut dyn rw_sim::ModEventSink>,
) -> Result<ReplayVerificationReport, NetError> {
    let player = ReplayPlayer::with_world_assets(replay.clone(), map_override, registry)?;
    Ok(verify_player(player, sink))
}

/// Replays and verifies a [`ReplayFile`] against explicit world assets, an optional resolved
/// [`rw_modding::GameModeProto`] (for custom survival rosters), and optional Luau hook sink.
///
/// # Errors
/// Returns [`NetError`] if the replay fails validation or world bootstrap.
pub fn verify_replay_with_assets_mode_and_hooks(
    replay: &ReplayFile,
    map_override: Option<MapData>,
    registry: Option<Arc<BakedRegistry>>,
    mode: Option<rw_modding::GameModeProto>,
    sink: Option<&mut dyn rw_sim::ModEventSink>,
) -> Result<ReplayVerificationReport, NetError> {
    let player = ReplayPlayer::with_assets_and_mode(replay.clone(), map_override, registry, mode)?;
    Ok(verify_player(player, sink))
}

fn verify_player(
    mut player: ReplayPlayer,
    mut sink: Option<&mut dyn ModEventSink>,
) -> ReplayVerificationReport {
    let desync = loop {
        let step = match sink.as_deref_mut() {
            Some(s) => player.step_one_with_hooks(Some(s)),
            None => player.step_one(),
        };
        match step {
            Ok(true) => {}
            Ok(false) => break None,
            Err(report) => break Some(*report),
        }
    };
    ReplayVerificationReport {
        passed: desync.is_none()
            && player.timeline.verified_checkpoints > 0
            && player.timeline.verified_checkpoints == player.replay().checkpoints.len(),
        ticks_simulated: player.current_tick().0,
        checkpoints_verified: player.timeline.verified_checkpoints,
        final_checksum: player.world.checksums(),
        desync,
    }
}

/// Loads a `.rwr` file from `path` and runs full deterministic checkpoint verification.
///
/// # Errors
/// Returns [`NetError`] if reading or decoding the `.rwr` file fails.
pub fn verify_replay_file(path: &Path) -> Result<ReplayVerificationReport, NetError> {
    let replay = ReplayFile::load_from_path(path)?;
    verify_replay(&replay)
}

/// Loads a `.rwr` file from `path`, resolves matching `.tmx` maps from `maps_dir` and mod packs
/// (including deterministic Luau runtime hooks) from `mods_dir`, and runs full checkpoint
/// verification.
///
/// # Errors
/// Returns [`NetError`] on file I/O, `.rwr` decoding, mod/map asset loading, or mod hash mismatch.
pub fn verify_replay_file_with_assets_dir(
    path: &Path,
    maps_dir: Option<&Path>,
    mods_dir: Option<&Path>,
) -> Result<ReplayVerificationReport, NetError> {
    let replay = ReplayFile::load_from_path(path)?;
    let mut resolved = resolve_mods_for_replay(&replay, mods_dir)?;
    let map_override = resolve_map_for_replay(&replay, maps_dir, &resolved.mod_maps)?;
    let player =
        ReplayPlayer::with_assets_and_mode(replay, map_override, resolved.registry, resolved.mode)?;
    Ok(verify_player(
        player,
        resolved
            .mod_sink
            .as_mut()
            .map(|s| s as &mut dyn ModEventSink),
    ))
}

/// Queued follow-up target for area repair (`R`) or area reclaim (`E`) chains.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum PendingAreaOrder {
    /// Repair or assist a damaged/incomplete friendly unit or structure.
    Repair(UnitId),
    /// Reclaim wreckage or structure at this world coordinate.
    Reclaim(Vec2Fx),
    /// Reclaim this specific wreck while its generation remains valid.
    Wreck(rw_sim::WreckId),
}

/// Optional desktop view. Unit handles include generations and are resolved after restoration.
/// This metadata never participates in simulation checksums or replay playback.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SavedView {
    /// Seat and alliance at capture time.
    pub player: PlayerId,
    /// The active alliance, including in the sandbox editor.
    pub team: TeamId,
    /// Camera center in world units.
    pub center: [f32; 2],
    /// Pixels per world unit.
    pub zoom: f32,
    /// Ordered membership of all ten digit groups.
    #[serde(deserialize_with = "deserialize_saved_view_groups")]
    pub groups: [Vec<UnitId>; 10],
    /// Remaining repair and salvage jobs in dispatch order, by builder handle.
    #[serde(deserialize_with = "deserialize_saved_view_area_orders")]
    pub area_orders: BTreeMap<UnitId, Vec<PendingAreaOrder>>,
    /// Whether the player already continued past a personal defeat.
    pub outcome_dismissed: bool,
}

/// World-level gameplay rule overrides persisted across save/restore when non-default.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SavedWorldRules {
    /// Maximum allowed tech level (`1..=4`, default `4`).
    pub max_tech_level: u8,
    /// Whether firing reveals the shooter through fog (default `false`).
    pub reveal_on_fire: bool,
    /// Whether passive retaliation requires line of sight (default `false`).
    pub passive_requires_sight: bool,
}

impl Default for SavedWorldRules {
    fn default() -> Self {
        Self {
            max_tech_level: 4,
            reveal_on_fire: false,
            passive_requires_sight: false,
        }
    }
}

/// Deterministic mid-match save game backed by replay-from-seed + verified terminal checkpoint.
#[expect(
    clippy::struct_excessive_bools,
    reason = "persisted match settings flags mirror MatchConfig booleans"
)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatchSave {
    /// Save format version (`SAVE_FORMAT_VERSION`).
    pub version: u16,
    /// Human-readable save slot name.
    pub save_name: String,
    /// Unix timestamp in seconds when saved.
    pub saved_at_unix_s: u64,
    /// Complete command history from tick `0` to the saved tick.
    pub replay: ReplayFile,
    /// Exact [`SimChecksums`] required after restoring the world.
    pub expected_checksum: SimChecksums,
    /// Local presentation state for ordinary desktop saves only.
    pub view: Option<SavedView>,
    /// Whether this match was created with randomized starting positions (P03).
    pub random_starts: bool,
    /// Whether desktop Sandbox Instant Build was enabled when saved.
    pub sandbox_instant_build: bool,
    /// World-owned pending commands (`SimWorld::queue_command`) cross-checked after replay.
    #[serde(deserialize_with = "deserialize_world_pending_commands")]
    pub world_pending_commands: Vec<StampedCommand>,
    /// Per-slot AI difficulty tier codes (`0=VeryEasy .. 5=Impossible`) aligned 1:1 with
    /// `replay.header.config.players` (or empty when no managed AI tiers were captured).
    #[serde(deserialize_with = "deserialize_ai_difficulties")]
    pub ai_difficulties: Vec<u8>,
    /// Whether allied players share direct unit control (must match `replay.header.config.shared_control`).
    pub shared_control: bool,
    /// Whether this save opens in Sandbox mode (`true` is required whenever
    /// `replay.header.config.mode_rules.is_sandbox` is `true`, while copy-as-sandbox may set
    /// `true` on a non-sandbox replay without altering the recorded simulation's `mode_rules`).
    pub is_sandbox: bool,
    /// Starting army composition preset active for this match (must match `replay.header.config.starting_units`).
    pub starting_units: StartingUnitsPreset,
    /// Whether terrain started pre-revealed as `Explored` (must match `replay.header.config.revealed_map`).
    pub revealed_map: bool,
    /// Accepted future commands queued for ticks `>= expected_checksum.tick` (persisted
    /// separately from executed replay frames so scheduled orders never disappear across save/load).
    #[serde(deserialize_with = "deserialize_pending_commands")]
    pub pending_commands: Vec<(Tick, Vec<ReplayCommand>)>,
    /// Per-command `respect_fog` admission policy aligned 1:1 by tick and count with
    /// [`Self::pending_commands`].
    #[serde(deserialize_with = "deserialize_pending_respect_fog")]
    pub pending_respect_fog: Vec<(Tick, Vec<bool>)>,
    /// Next monotonic command sequence number.
    pub next_sequence: u32,
    /// Serialized per-slot AI commander state blobs (`(PlayerId, bytes)`) so resumed
    /// AI commanders retain decision timers, intel memory, wave hysteresis, and production state.
    #[serde(deserialize_with = "deserialize_ai_commander_states")]
    pub ai_commander_states: Vec<(PlayerId, Vec<u8>)>,
}

fn baseline_world_rules(mode_rules: Option<rw_types::ModeRules>) -> SavedWorldRules {
    mode_rules.map_or_else(SavedWorldRules::default, |m| SavedWorldRules {
        max_tech_level: m.tech_level_cap,
        reveal_on_fire: m.reveal_on_fire,
        passive_requires_sight: m.passive_requires_sight,
    })
}

impl MatchSave {
    /// Captures a deterministic [`MatchSave`] from an active [`ReplayRecorder`] and [`SimWorld`].
    #[must_use]
    pub fn capture(
        save_name: impl Into<String>,
        recorder: &ReplayRecorder,
        world: &SimWorld,
    ) -> Self {
        let expected_checksum = world.checksums();
        let replay = recorder.snapshot_world(world);
        let is_sandbox = world.is_sandbox();
        let starting_units = replay.header.config.starting_units;
        let revealed_map = replay.header.config.revealed_map;
        let shared_control = replay.header.config.shared_control;
        let world_pending_commands = world
            .pending_commands()
            .values()
            .flat_map(|cmds| cmds.iter().cloned())
            .collect();
        Self {
            version: SAVE_FORMAT_VERSION,
            save_name: save_name.into(),
            saved_at_unix_s: unix_timestamp_secs(),
            replay,
            expected_checksum,
            view: None,
            random_starts: false,
            sandbox_instant_build: false,
            world_pending_commands,
            ai_difficulties: Vec::new(),
            shared_control,
            is_sandbox,
            starting_units,
            revealed_map,
            pending_commands: Vec::new(),
            pending_respect_fog: Vec::new(),
            next_sequence: 0,
            ai_commander_states: Vec::new(),
        }
    }

    /// Attaches world-owned pending [`StampedCommand`]s (from `SimWorld::queue_command`) for
    /// cross-checking against the replayed world queue on restore.
    #[must_use]
    pub fn with_world_pending_commands(mut self, commands: Vec<StampedCommand>) -> Self {
        self.world_pending_commands = commands;
        self
    }

    /// Marks whether this save originated from a randomized-starts match.
    #[must_use]
    pub const fn with_random_starts(mut self, random_starts: bool) -> Self {
        self.random_starts = random_starts;
        self
    }

    /// Marks whether desktop Sandbox Instant Build was active when saving.
    #[must_use]
    pub const fn with_sandbox_instant_build(mut self, enabled: bool) -> Self {
        self.sandbox_instant_build = enabled;
        self
    }

    /// Attaches per-slot AI difficulty tier codes (`0=VeryEasy .. 5=Impossible`) aligned with
    /// `replay.header.config.players`.
    #[must_use]
    pub fn with_ai_difficulties(mut self, ai_difficulties: Vec<u8>) -> Self {
        self.ai_difficulties = ai_difficulties;
        self
    }

    /// Sets whether allied players share direct control of allied units on resume, keeping the
    /// embedded `replay.header.config.shared_control` synchronized for deterministic restoration.
    #[must_use]
    pub const fn with_shared_control(mut self, shared_control: bool) -> Self {
        self.shared_control = shared_control;
        self.replay.header.config.shared_control = shared_control;
        self
    }

    /// Sets whether this save opens in Sandbox mode (`edit_sandbox_copy` may set `true` on a
    /// non-sandbox replay without altering the recorded simulation's `mode_rules`).
    #[must_use]
    pub const fn with_sandbox(mut self, is_sandbox: bool) -> Self {
        self.is_sandbox = is_sandbox;
        self
    }

    /// Sets the starting army composition preset recorded on this save, keeping the embedded
    /// `replay.header.config.starting_units` synchronized for deterministic world restoration.
    #[must_use]
    pub const fn with_starting_units(mut self, starting_units: StartingUnitsPreset) -> Self {
        self.starting_units = starting_units;
        self.replay.header.config.starting_units = starting_units;
        self
    }

    /// Sets whether terrain starts pre-revealed as `Explored` on this save, keeping the embedded
    /// `replay.header.config.revealed_map` synchronized for deterministic world restoration.
    #[must_use]
    pub const fn with_revealed_map(mut self, revealed_map: bool) -> Self {
        self.revealed_map = revealed_map;
        self.replay.header.config.revealed_map = revealed_map;
        self
    }

    /// Attaches accepted future commands scheduled for ticks `>= expected_checksum.tick`,
    /// automatically populating aligned `false` entries in [`Self::pending_respect_fog`].
    #[must_use]
    pub fn with_pending_commands(
        mut self,
        pending_commands: Vec<(Tick, Vec<ReplayCommand>)>,
    ) -> Self {
        self.pending_respect_fog = pending_commands
            .iter()
            .map(|(tick, cmds)| (*tick, vec![false; cmds.len()]))
            .collect();
        self.pending_commands = pending_commands;
        self
    }

    /// Attaches accepted future commands together with their exact per-command `respect_fog`
    /// admission policy flags.
    #[must_use]
    pub fn with_pending_commands_and_fog(
        mut self,
        pending_commands: Vec<(Tick, Vec<ReplayCommand>)>,
        pending_respect_fog: Vec<(Tick, Vec<bool>)>,
    ) -> Self {
        self.pending_commands = pending_commands;
        self.pending_respect_fog = pending_respect_fog;
        self
    }

    /// Sets per-command `respect_fog` admission policy flags aligned 1:1 with
    /// [`Self::pending_commands`].
    #[must_use]
    pub fn with_pending_respect_fog(mut self, pending_respect_fog: Vec<(Tick, Vec<bool>)>) -> Self {
        self.pending_respect_fog = pending_respect_fog;
        self
    }

    /// Restores unexecuted commands paired with their per-command `respect_fog` admission policy
    /// in acceptance order within their original tick. The next sequence accounts for both
    /// recorded commands and orders still waiting.
    #[must_use]
    pub fn resume_commands_with_fog(&self) -> (BTreeMap<Tick, Vec<(ReplayCommand, bool)>>, u32) {
        let mut pending = BTreeMap::<Tick, Vec<(ReplayCommand, bool)>>::new();
        for (idx, (tick, commands)) in self.pending_commands.iter().enumerate() {
            if *tick >= self.expected_checksum.tick && !commands.is_empty() {
                let flags = self
                    .pending_respect_fog
                    .get(idx)
                    .filter(|(f_tick, f_flags)| f_tick == tick && f_flags.len() == commands.len())
                    .map(|(_, f_flags)| f_flags.as_slice());
                let slot = pending.entry(*tick).or_default();
                for (cmd_idx, cmd) in commands.iter().enumerate() {
                    let respect_fog = flags.and_then(|f| f.get(cmd_idx).copied()).unwrap_or(false);
                    slot.push((cmd.clone(), respect_fog));
                }
            }
        }
        let last = self
            .replay
            .frames
            .iter()
            .flat_map(|frame| &frame.commands)
            .chain(pending.values().flatten().map(|(cmd, _)| cmd))
            .filter_map(|cmd| match cmd {
                ReplayCommand::Stamped(sc) | ReplayCommand::EnqueuePending(sc) => Some(sc.sequence),
                _ => None,
            })
            .chain(self.world_pending_commands.iter().map(|sc| sc.sequence))
            .max()
            .unwrap_or(0);
        (pending, self.next_sequence.max(last.saturating_add(1)))
    }

    /// Restores unexecuted commands in acceptance order within their original tick.
    /// The next sequence accounts for both recorded commands and orders still waiting.
    #[must_use]
    pub fn resume_commands(&self) -> (BTreeMap<Tick, Vec<ReplayCommand>>, u32) {
        let (with_fog, next_seq) = self.resume_commands_with_fog();
        let plain = with_fog
            .into_iter()
            .map(|(tick, entries)| (tick, entries.into_iter().map(|(cmd, _)| cmd).collect()))
            .collect();
        (plain, next_seq)
    }

    /// Persists the next monotonic command sequence counter.
    #[must_use]
    pub const fn with_next_sequence(mut self, next_sequence: u32) -> Self {
        self.next_sequence = next_sequence;
        self
    }

    /// Attaches serialized per-slot AI commander state blobs for seamless AI continuity on resume.
    #[must_use]
    pub fn with_ai_commander_states(
        mut self,
        ai_commander_states: Vec<(PlayerId, Vec<u8>)>,
    ) -> Self {
        self.ai_commander_states = ai_commander_states;
        self
    }

    /// Serializes this save game into canonical v1 `postcard` bytes wrapped in
    /// `[SAVE_MAGIC][body][BLAKE3(SAVE_MAGIC || body)]`.
    ///
    /// # Errors
    /// Returns [`NetError::InvalidFrame`] if save structural or size bounds are exceeded, or
    /// [`NetError::Codec`] if serialization fails.
    pub fn to_bytes(&self) -> Result<Vec<u8>, NetError> {
        validate_save_structure(self)?;
        encode_v1_envelope(SAVE_MAGIC, self, "save")
    }

    /// Decodes a [`MatchSave`] from raw bytes, checking size bounds, magic header, 32-byte
    /// BLAKE3 integrity footer, canonical v1 version prefix, and structural replay invariants.
    ///
    /// # Errors
    /// Returns [`NetError::InvalidFrame`] or [`NetError::Codec`] on corrupted or oversized input.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NetError> {
        let body = verify_v1_envelope_body(bytes, SAVE_MAGIC, SAVE_FORMAT_VERSION, "save")?;
        verify_nested_replay_version_canonical(body)?;
        let save: Self = decode_v1_body(body, "save")?;
        validate_save_structure(&save)?;
        Ok(save)
    }

    /// Writes this [`MatchSave`] atomically to `path` via a sibling temp file + rename.
    ///
    /// # Errors
    /// Returns [`NetError`] on encoding or file I/O failure.
    pub fn save_to_path(&self, path: &Path) -> Result<(), NetError> {
        let bytes = self.to_bytes()?;
        write_bytes_atomically(path, &bytes)
    }

    /// Loads a [`MatchSave`] from `path`, requiring a regular file bounded by
    /// [`MAX_REPLAY_FILE_BYTES`].
    ///
    /// # Errors
    /// Returns [`NetError`] on file I/O, non-regular/oversized file rejection, or decoding failure.
    pub fn load_from_path(path: &Path) -> Result<Self, NetError> {
        let bytes = read_bounded_regular_file(path, MAX_REPLAY_FILE_BYTES)?;
        Self::from_bytes(&bytes)
    }

    /// Deterministically restores a bit-identical [`SimWorld`] from this save and verifies
    /// all intermediate checkpoints plus [`Self::expected_checksum`].
    ///
    /// # Errors
    /// Returns [`NetError::DesyncDetected`] if the restored state diverges from the save's
    /// expected checkpoint, or [`NetError::Sim`] on world initialization error.
    pub fn restore_world(
        &self,
        map_override: Option<MapData>,
        registry: Option<Arc<BakedRegistry>>,
    ) -> Result<SimWorld, NetError> {
        self.restore_world_with_hooks(map_override, registry, None)
    }

    /// Loads the recorded assets and script hooks before strictly restoring a save.
    ///
    /// # Errors
    /// Returns [`NetError`] on an asset mismatch, invalid save, or strict checkpoint failure.
    pub fn restore_world_with_assets_dir(
        &self,
        maps_dir: Option<&Path>,
        mods_dir: Option<&Path>,
    ) -> Result<SimWorld, NetError> {
        let mut resolved = resolve_mods_for_replay(&self.replay, mods_dir)?;
        let map = resolve_map_for_replay(&self.replay, maps_dir, &resolved.mod_maps)?;
        self.restore_inner(
            map,
            resolved.registry,
            resolved
                .mod_sink
                .as_mut()
                .map(|s| s as &mut dyn ModEventSink),
            resolved.mode,
        )
    }

    /// Continues a strictly verified world, retaining all prior commands, checkpoints,
    /// transitions, tree edits, and world-queued commands.
    ///
    /// # Errors
    /// Returns [`NetError::InvalidFrame`] if the world does not match the save tick and seed,
    /// or [`NetError::DesyncDetected`] if `world.checksums()` does not match
    /// [`Self::expected_checksum`].
    pub fn resume_recorder(&self, world: &SimWorld) -> Result<ReplayRecorder, NetError> {
        validate_save_structure(self)?;
        let replay = &self.replay;
        if replay.header.total_ticks != world.tick().0 || replay.header.seed != world.config().seed
        {
            return Err(NetError::InvalidFrame(
                "world does not match save tick and seed".into(),
            ));
        }
        let actual_cs = world.checksums();
        if let Some(report) = compare_checksums(
            self.expected_checksum.tick,
            PlayerId(0),
            self.expected_checksum,
            PlayerId(1),
            actual_cs,
        ) {
            return Err(NetError::DesyncDetected {
                tick: report.tick,
                summary: report.diverged_subsystems.join(", "),
            });
        }
        let mut header = replay.header.clone();
        sync_config_from_world(&mut header.config, world.config());
        header.world_rules = effective_world_rules_override(world, header.config.mode_rules);
        let frames = replay
            .frames
            .iter()
            .filter_map(|frame| {
                let commands: Vec<_> = frame
                    .commands
                    .iter()
                    .filter(|cmd| !matches!(cmd, ReplayCommand::EnqueuePending(_)))
                    .cloned()
                    .collect();
                (!commands.is_empty()).then_some(ReplayTickFrame {
                    tick: frame.tick,
                    commands,
                })
            })
            .collect();
        let tree_edits = world.tree_edits().to_vec();
        let queued_commands = world.queued_command_log().to_vec();
        let resumed_boundary = Some(ResumedBoundaryCheckpoint::capture(
            world.tick(),
            &tree_edits,
            &queued_commands,
            &replay.registry_transitions,
            &replay.income_multiplier_transitions,
            &replay.player_income_multiplier_transitions,
        ));
        let mut recorder = ReplayRecorder {
            tree_edits,
            queued_commands,
            header,
            frames,
            checkpoints: replay.checkpoints.clone(),
            initial_registry: replay.initial_registry.clone(),
            registry_transitions: replay.registry_transitions.clone(),
            income_multiplier_transitions: replay.income_multiplier_transitions.clone(),
            player_income_multiplier_transitions: replay
                .player_income_multiplier_transitions
                .clone(),
            dropped_transitions: 0,
            resumed_boundary,
        };
        recorder.record_checkpoint(actual_cs);
        Ok(recorder)
    }

    /// Deterministically restores a bit-identical [`SimWorld`] from this save while driving an
    /// optional [`ModEventSink`] (required for Luau-modded matches so `mod_state` and hook
    /// mutations reproduce bit-identically), verifying all checkpoints and [`Self::expected_checksum`].
    ///
    /// # Errors
    /// Returns [`NetError::DesyncDetected`] if the restored state diverges from any checkpoint
    /// or [`Self::expected_checksum`], or [`NetError::Sim`] on world initialization error.
    pub fn restore_world_with_hooks(
        &self,
        map_override: Option<MapData>,
        registry: Option<Arc<BakedRegistry>>,
        sink: Option<&mut dyn ModEventSink>,
    ) -> Result<SimWorld, NetError> {
        self.restore_inner(map_override, registry, sink, None)
    }

    /// Deterministically restores a bit-identical [`SimWorld`] from this save with explicit map,
    /// registry, installed game mode (for custom survival rosters), and optional [`ModEventSink`].
    ///
    /// # Errors
    /// Returns [`NetError`] on validation, asset mismatch, world-queue discrepancy, or checkpoint desync.
    pub fn restore_world_with_mode_and_hooks(
        &self,
        map_override: Option<MapData>,
        registry: Option<Arc<BakedRegistry>>,
        mode: Option<rw_modding::GameModeProto>,
        sink: Option<&mut dyn ModEventSink>,
    ) -> Result<SimWorld, NetError> {
        self.restore_inner(map_override, registry, sink, mode)
    }

    fn restore_inner(
        &self,
        map_override: Option<MapData>,
        registry: Option<Arc<BakedRegistry>>,
        mut sink: Option<&mut dyn ModEventSink>,
        mode: Option<rw_modding::GameModeProto>,
    ) -> Result<SimWorld, NetError> {
        validate_save_structure(self)?;
        let mut player =
            ReplayPlayer::with_assets_and_mode(self.replay.clone(), map_override, registry, mode)?;
        player
            .timeline
            .verify_current_checkpoints(&mut player.world)
            .map_err(|report| NetError::DesyncDetected {
                tick: report.tick,
                summary: report.diverged_subsystems.join(", "),
            })?;
        while !player.is_finished() {
            let step_res = match sink.as_deref_mut() {
                Some(s) => player.step_one_with_hooks(Some(s)),
                None => player.step_one(),
            };
            step_res.map_err(|report| NetError::DesyncDetected {
                tick: report.tick,
                summary: report.diverged_subsystems.join(", "),
            })?;
        }
        let end_tick = player.world.tick();
        player
            .timeline
            .apply_transitions_up_to(&mut player.world, end_tick);
        let actual_world_pending: Vec<StampedCommand> = player
            .world
            .pending_commands()
            .values()
            .flat_map(|cmds| cmds.iter().cloned())
            .collect();
        if actual_world_pending != self.world_pending_commands {
            return Err(NetError::InvalidFrame(format!(
                "restored world pending_commands ({} entries) do not match save world_pending_commands ({} entries)",
                actual_world_pending.len(),
                self.world_pending_commands.len()
            )));
        }
        let actual = player.world.checksums();
        if let Some(report) = compare_checksums(
            self.expected_checksum.tick,
            PlayerId(0),
            self.expected_checksum,
            PlayerId(1),
            actual,
        ) {
            return Err(NetError::DesyncDetected {
                tick: report.tick,
                summary: report.diverged_subsystems.join(", "),
            });
        }
        Ok(player.world)
    }
}

static ATOMIC_TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

fn write_bytes_atomically(path: &Path, bytes: &[u8]) -> Result<(), NetError> {
    publish_bytes(path, bytes, |tmp| fs::rename(tmp, path))
}

/// Publishes a complete artifact under the first available automatic name.
/// A sibling hard link atomically claims the destination without replacing a
/// competing writer's file. Unsupported filesystems fail safely.
///
/// # Errors
/// Returns an I/O error if staging or publishing fails or all names are taken.
pub fn publish_unique(
    dir: &Path,
    stem: &str,
    ext: &str,
    bytes: &[u8],
) -> Result<std::path::PathBuf, NetError> {
    let base = dir.join(format!("{stem}.{ext}"));
    publish_bytes(&base, bytes, |tmp| {
        for suffix in 0..10_000 {
            let path = if suffix == 0 {
                base.clone()
            } else {
                dir.join(format!("{stem}_{suffix}.{ext}"))
            };
            match fs::hard_link(tmp, &path) {
                Ok(()) => return Ok(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "all automatic names occupied",
        ))
    })
}

fn publish_bytes<T>(
    path: &Path,
    bytes: &[u8],
    publish: impl FnOnce(&Path) -> std::io::Result<T>,
) -> Result<T, NetError> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            fs::create_dir_all(p)?;
            p
        }
        _ => Path::new("."),
    };
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .unwrap_or("rw_artifact");
    let pid = std::process::id();

    let mut created = None;
    for _ in 0..16 {
        let seq = ATOMIC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.{pid}.{seq}.tmp"));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => {
                created = Some((tmp_path, file));
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err.into()),
        }
    }
    let Some((tmp_path, mut file)) = created else {
        return Err(NetError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to allocate unique sibling temp file for atomic write",
        )));
    };

    let write_res = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    let result = write_res.and_then(|()| publish(&tmp_path));
    let _ = fs::remove_file(&tmp_path);
    result.map_err(NetError::Io)
}

fn read_bounded_regular_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>, NetError> {
    let pre_meta = fs::metadata(path)?;
    if !pre_meta.is_file() {
        return Err(NetError::InvalidFrame(format!(
            "refusing to load non-regular file '{}'",
            path.display()
        )));
    }
    if pre_meta.len() > max_bytes {
        return Err(NetError::InvalidFrame(format!(
            "file '{}' size {} bytes exceeds maximum allowed ({max_bytes} bytes)",
            path.display(),
            pre_meta.len()
        )));
    }
    let file = fs::File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(NetError::InvalidFrame(format!(
            "refusing to load non-regular file '{}'",
            path.display()
        )));
    }
    if meta.len() > max_bytes {
        return Err(NetError::InvalidFrame(format!(
            "file '{}' size {} bytes exceeds maximum allowed ({max_bytes} bytes)",
            path.display(),
            meta.len()
        )));
    }
    let cap = usize::try_from(meta.len().min(max_bytes)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(cap);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max_bytes {
        return Err(NetError::InvalidFrame(format!(
            "file '{}' size exceeds maximum allowed ({max_bytes} bytes)",
            path.display()
        )));
    }
    Ok(bytes)
}

fn validate_transition_ticks(
    ticks: impl Iterator<Item = Tick>,
    count: usize,
    max_count: usize,
    total_ticks: u64,
    field_name: &str,
    label: &str,
) -> Result<(), NetError> {
    if count > max_count {
        return Err(NetError::InvalidFrame(format!(
            "replay {field_name} count {count} exceeds maximum ({max_count})"
        )));
    }
    let mut prev_tick: Option<Tick> = None;
    for t in ticks {
        if let Some(prev) = prev_tick
            && t < prev
        {
            return Err(NetError::InvalidFrame(format!(
                "unsorted replay {label} transitions: tick {} precedes tick {}",
                t.0, prev.0
            )));
        }
        if t.0 > total_ticks {
            return Err(NetError::InvalidFrame(format!(
                "replay {label} transition at tick {} exceeds total_ticks ({total_ticks})",
                t.0
            )));
        }
        prev_tick = Some(t);
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass structural validator checking every bounded MatchSave invariant"
)]
fn validate_save_structure(save: &MatchSave) -> Result<(), NetError> {
    if save.version != SAVE_FORMAT_VERSION {
        return Err(NetError::InvalidFrame(format!(
            "unsupported save version {} (expected {SAVE_FORMAT_VERSION})",
            save.version
        )));
    }
    if save.replay.header.version != REPLAY_FORMAT_VERSION {
        return Err(NetError::InvalidFrame(format!(
            "unsupported embedded replay version {} (expected {REPLAY_FORMAT_VERSION})",
            save.replay.header.version
        )));
    }
    let mut sandbox_spawn_budget = 0_usize;
    validate_replay_structure_with_budget(&save.replay, &mut sandbox_spawn_budget)?;
    if save.expected_checksum.tick.0 != save.replay.header.total_ticks {
        return Err(NetError::InvalidFrame(format!(
            "save expected_checksum tick {} does not match replay total_ticks ({})",
            save.expected_checksum.tick.0, save.replay.header.total_ticks
        )));
    }
    let cfg = &save.replay.header.config;
    if save.shared_control != cfg.shared_control {
        return Err(NetError::InvalidFrame(format!(
            "save shared_control ({}) disagrees with replay config ({})",
            save.shared_control, cfg.shared_control
        )));
    }
    if save.starting_units != cfg.starting_units {
        return Err(NetError::InvalidFrame(format!(
            "save starting_units ({:?}) disagrees with replay config ({:?})",
            save.starting_units, cfg.starting_units
        )));
    }
    if save.revealed_map != cfg.revealed_map {
        return Err(NetError::InvalidFrame(format!(
            "save revealed_map ({}) disagrees with replay config ({})",
            save.revealed_map, cfg.revealed_map
        )));
    }
    if let Some(mr) = cfg.mode_rules
        && mr.is_sandbox
        && !save.is_sandbox
    {
        return Err(NetError::InvalidFrame(String::from(
            "save is_sandbox (false) disagrees with replay config mode_rules.is_sandbox (true)",
        )));
    }
    if let Some(view) = &save.view {
        validate_saved_view(view)?;
    }
    if save.world_pending_commands.len() > MAX_WORLD_PENDING_COMMANDS {
        return Err(NetError::InvalidFrame(format!(
            "save world_pending_commands count {} exceeds MAX_WORLD_PENDING_COMMANDS ({MAX_WORLD_PENDING_COMMANDS})",
            save.world_pending_commands.len()
        )));
    }
    for cmd in &save.world_pending_commands {
        if cmd.tick < save.expected_checksum.tick {
            return Err(NetError::InvalidFrame(format!(
                "save world_pending_commands entry at tick {} precedes save tick {}",
                cmd.tick.0, save.expected_checksum.tick.0
            )));
        }
        validate_player_command_bounds(&cmd.command)?;
    }
    if save.ai_difficulties.len() > MAX_REPLAY_PLAYERS {
        return Err(NetError::InvalidFrame(format!(
            "save ai_difficulties count {} exceeds MAX_REPLAY_PLAYERS ({MAX_REPLAY_PLAYERS})",
            save.ai_difficulties.len()
        )));
    }
    if !save.ai_difficulties.is_empty() {
        if save.ai_difficulties.len() != cfg.players.len() {
            return Err(NetError::InvalidFrame(format!(
                "save ai_difficulties count ({}) does not match config players ({})",
                save.ai_difficulties.len(),
                cfg.players.len()
            )));
        }
        for (idx, &code) in save.ai_difficulties.iter().enumerate() {
            if code > 5 {
                return Err(NetError::InvalidFrame(format!(
                    "save ai_difficulties[{idx}] code {code} out of range (0..=5)"
                )));
            }
        }
    }
    if save.pending_commands.len() > MAX_PENDING_COMMAND_TICKS {
        return Err(NetError::InvalidFrame(format!(
            "save pending_commands tick count {} exceeds MAX_PENDING_COMMAND_TICKS ({MAX_PENDING_COMMAND_TICKS})",
            save.pending_commands.len()
        )));
    }
    let mut total_pending_cmds = 0_usize;
    let mut pending_cmds_by_tick: BTreeMap<Tick, usize> = BTreeMap::new();
    for (tick, cmds) in &save.pending_commands {
        if tick.0 < save.replay.header.total_ticks {
            return Err(NetError::InvalidFrame(format!(
                "save pending_commands entry at tick {} precedes save tick {}",
                tick.0, save.replay.header.total_ticks
            )));
        }
        let tick_total = pending_cmds_by_tick.entry(*tick).or_insert(0);
        *tick_total = tick_total.saturating_add(cmds.len());
        if *tick_total > MAX_REPLAY_COMMANDS_PER_FRAME {
            return Err(NetError::InvalidFrame(format!(
                "save pending_commands at tick {} aggregate count {} exceeds MAX_REPLAY_COMMANDS_PER_FRAME ({MAX_REPLAY_COMMANDS_PER_FRAME})",
                tick.0, *tick_total
            )));
        }
        total_pending_cmds = total_pending_cmds.saturating_add(cmds.len());
        if total_pending_cmds > MAX_PENDING_COMMANDS_TOTAL {
            return Err(NetError::InvalidFrame(format!(
                "save pending_commands total count {total_pending_cmds} exceeds MAX_PENDING_COMMANDS_TOTAL ({MAX_PENDING_COMMANDS_TOTAL})"
            )));
        }
        for cmd in cmds {
            validate_replay_command_bounds(cmd, &mut sandbox_spawn_budget)?;
        }
    }
    validate_pending_respect_fog(save)?;
    if save.ai_commander_states.len() > MAX_AI_STATE_BLOBS {
        return Err(NetError::InvalidFrame(format!(
            "save ai_commander_states count {} exceeds MAX_AI_STATE_BLOBS ({MAX_AI_STATE_BLOBS})",
            save.ai_commander_states.len()
        )));
    }
    let mut seen_ai_players = BTreeSet::new();
    for (player_id, blob) in &save.ai_commander_states {
        if !seen_ai_players.insert(*player_id) {
            return Err(NetError::InvalidFrame(format!(
                "duplicate save ai_commander_states entry for player P{}",
                player_id.0
            )));
        }
        if blob.len() > MAX_AI_STATE_BLOB_BYTES {
            return Err(NetError::InvalidFrame(format!(
                "save ai_commander_state blob {} bytes exceeds MAX_AI_STATE_BLOB_BYTES ({MAX_AI_STATE_BLOB_BYTES})",
                blob.len()
            )));
        }
    }
    Ok(())
}

fn validate_pending_respect_fog(save: &MatchSave) -> Result<(), NetError> {
    let fog_policy = &save.pending_respect_fog;
    if fog_policy.len() > MAX_PENDING_COMMAND_TICKS {
        return Err(NetError::InvalidFrame(format!(
            "save pending_respect_fog tick count {} exceeds MAX_PENDING_COMMAND_TICKS ({MAX_PENDING_COMMAND_TICKS})",
            fog_policy.len()
        )));
    }
    if fog_policy.len() != save.pending_commands.len() {
        return Err(NetError::InvalidFrame(format!(
            "save pending_respect_fog tick count ({}) does not match pending_commands ({})",
            fog_policy.len(),
            save.pending_commands.len()
        )));
    }
    let mut total_flags = 0_usize;
    for ((f_tick, flags), (c_tick, cmds)) in fog_policy.iter().zip(save.pending_commands.iter()) {
        if f_tick != c_tick || flags.len() != cmds.len() {
            return Err(NetError::InvalidFrame(format!(
                "save pending_respect_fog entry (tick {}, len {}) does not match pending_commands (tick {}, len {})",
                f_tick.0,
                flags.len(),
                c_tick.0,
                cmds.len()
            )));
        }
        total_flags = total_flags.saturating_add(flags.len());
        if total_flags > MAX_PENDING_COMMANDS_TOTAL {
            return Err(NetError::InvalidFrame(format!(
                "save pending_respect_fog total flags {total_flags} exceeds MAX_PENDING_COMMANDS_TOTAL ({MAX_PENDING_COMMANDS_TOTAL})"
            )));
        }
    }
    Ok(())
}

fn validate_saved_view(view: &SavedView) -> Result<(), NetError> {
    if !view.center[0].is_finite() || !view.center[1].is_finite() {
        return Err(NetError::InvalidFrame(String::from(
            "save view camera center coordinates must be finite",
        )));
    }
    if !view.zoom.is_finite() || view.zoom <= 0.0 {
        return Err(NetError::InvalidFrame(format!(
            "save view camera zoom {} must be finite and positive",
            view.zoom
        )));
    }
    for (idx, group) in view.groups.iter().enumerate() {
        if group.len() > MAX_SAVED_VIEW_GROUP_UNITS {
            return Err(NetError::InvalidFrame(format!(
                "save view control group {idx} length {} exceeds MAX_SAVED_VIEW_GROUP_UNITS ({MAX_SAVED_VIEW_GROUP_UNITS})",
                group.len()
            )));
        }
    }
    if view.area_orders.len() > MAX_SAVED_VIEW_AREA_ORDER_BUILDERS {
        return Err(NetError::InvalidFrame(format!(
            "save view area_orders builder count {} exceeds MAX_SAVED_VIEW_AREA_ORDER_BUILDERS ({MAX_SAVED_VIEW_AREA_ORDER_BUILDERS})",
            view.area_orders.len()
        )));
    }
    let mut total_area_orders = 0_usize;
    for (builder, orders) in &view.area_orders {
        if orders.len() > MAX_SAVED_VIEW_AREA_ORDERS_PER_BUILDER {
            return Err(NetError::InvalidFrame(format!(
                "save view area_orders for builder {:?} length {} exceeds MAX_SAVED_VIEW_AREA_ORDERS_PER_BUILDER ({MAX_SAVED_VIEW_AREA_ORDERS_PER_BUILDER})",
                builder,
                orders.len()
            )));
        }
        total_area_orders = total_area_orders.saturating_add(orders.len());
        if total_area_orders > MAX_SAVED_VIEW_AREA_ORDERS_TOTAL {
            return Err(NetError::InvalidFrame(format!(
                "save view total area_orders count {total_area_orders} exceeds MAX_SAVED_VIEW_AREA_ORDERS_TOTAL ({MAX_SAVED_VIEW_AREA_ORDERS_TOTAL})"
            )));
        }
    }
    Ok(())
}

fn validate_replay_players(config: &MatchConfig) -> Result<(), NetError> {
    if config.tick_hz != SIM_TICK_HZ {
        return Err(NetError::InvalidFrame(format!(
            "unsupported replay tick_hz {} (expected {SIM_TICK_HZ})",
            config.tick_hz
        )));
    }
    if config.players.len() > MAX_REPLAY_PLAYERS {
        return Err(NetError::InvalidFrame(format!(
            "replay players count {} exceeds MAX_REPLAY_PLAYERS ({MAX_REPLAY_PLAYERS})",
            config.players.len()
        )));
    }
    if config.team_income_multiplier_pct.len() > rw_types::MAX_MATCH_TEAMS {
        return Err(NetError::InvalidFrame(format!(
            "replay team_income_multiplier_pct count {} exceeds MAX_MATCH_TEAMS ({})",
            config.team_income_multiplier_pct.len(),
            rw_types::MAX_MATCH_TEAMS
        )));
    }
    if config.player_income_multiplier_pct.len() > MAX_REPLAY_PLAYERS {
        return Err(NetError::InvalidFrame(format!(
            "replay player_income_multiplier_pct count {} exceeds MAX_REPLAY_PLAYERS ({MAX_REPLAY_PLAYERS})",
            config.player_income_multiplier_pct.len()
        )));
    }
    if config.player_starting_units.len() > MAX_REPLAY_PLAYERS {
        return Err(NetError::InvalidFrame(format!(
            "replay player_starting_units count {} exceeds MAX_REPLAY_PLAYERS ({MAX_REPLAY_PLAYERS})",
            config.player_starting_units.len()
        )));
    }
    if config.share_opt_out_players.len() > MAX_REPLAY_PLAYERS {
        return Err(NetError::InvalidFrame(format!(
            "replay share_opt_out_players count {} exceeds MAX_REPLAY_PLAYERS ({MAX_REPLAY_PLAYERS})",
            config.share_opt_out_players.len()
        )));
    }
    let mut seen_players = BTreeSet::new();
    for slot in &config.players {
        if !seen_players.insert(slot.id) {
            return Err(NetError::InvalidFrame(format!(
                "duplicate player id P{} in replay config",
                slot.id.0
            )));
        }
        if slot.team.0 >= MAX_TEAMS {
            return Err(NetError::InvalidFrame(format!(
                "replay player P{} team {} exceeds maximum team index (< {MAX_TEAMS})",
                slot.id.0, slot.team.0
            )));
        }
    }
    Ok(())
}

fn validate_replay_structure(replay: &ReplayFile) -> Result<(), NetError> {
    let mut sandbox_spawn_budget = 0_usize;
    validate_replay_structure_with_budget(replay, &mut sandbox_spawn_budget)
}

#[expect(
    clippy::too_many_lines,
    reason = "validates all structural bounds and frame/checkpoint/transition/registry invariants in one pass"
)]
fn validate_replay_structure_with_budget(
    replay: &ReplayFile,
    sandbox_spawn_budget: &mut usize,
) -> Result<(), NetError> {
    if replay.header.version != REPLAY_FORMAT_VERSION {
        return Err(NetError::InvalidFrame(format!(
            "unsupported .rwr version {} (expected {REPLAY_FORMAT_VERSION})",
            replay.header.version
        )));
    }
    if replay.header.seed != replay.header.config.seed {
        return Err(NetError::InvalidFrame(format!(
            "replay header seed {} does not match config seed {}",
            replay.header.seed, replay.header.config.seed
        )));
    }
    validate_replay_players(&replay.header.config)?;
    if let Some(rules) = replay.header.world_rules
        && !(1..=4).contains(&rules.max_tech_level)
    {
        return Err(NetError::InvalidFrame(format!(
            "replay header world_rules.max_tech_level {} out of bounds (1..=4)",
            rules.max_tech_level
        )));
    }
    if let Some(mode_rules) = replay.header.config.mode_rules
        && !(1..=4).contains(&mode_rules.tech_level_cap)
    {
        return Err(NetError::InvalidFrame(format!(
            "replay mode_rules.tech_level_cap {} out of bounds (1..=4)",
            mode_rules.tech_level_cap
        )));
    }
    if replay.header.mod_hashes.len() > MAX_REPLAY_MOD_HASHES {
        return Err(NetError::InvalidFrame(format!(
            "replay mod_hashes count {} exceeds MAX_REPLAY_MOD_HASHES ({MAX_REPLAY_MOD_HASHES})",
            replay.header.mod_hashes.len()
        )));
    }
    if replay.header.checkpoint_interval == 0 {
        return Err(NetError::InvalidFrame(String::from(
            "replay checkpoint_interval must be >= 1",
        )));
    }
    if replay.header.total_ticks > MAX_REPLAY_TICKS {
        return Err(NetError::InvalidFrame(format!(
            "replay total_ticks {} exceeds MAX_REPLAY_TICKS ({MAX_REPLAY_TICKS})",
            replay.header.total_ticks
        )));
    }
    if replay.frames.len() > MAX_REPLAY_FRAMES {
        return Err(NetError::InvalidFrame(format!(
            "replay frames count {} exceeds MAX_REPLAY_FRAMES ({MAX_REPLAY_FRAMES})",
            replay.frames.len()
        )));
    }
    if replay.checkpoints.len() > MAX_REPLAY_CHECKPOINTS {
        return Err(NetError::InvalidFrame(format!(
            "replay checkpoints count {} exceeds MAX_REPLAY_CHECKPOINTS ({MAX_REPLAY_CHECKPOINTS})",
            replay.checkpoints.len()
        )));
    }
    let mut prev_frame_tick: Option<Tick> = None;
    let mut total_commands = 0_usize;
    for frame in &replay.frames {
        if frame.commands.is_empty() {
            return Err(NetError::InvalidFrame(format!(
                "empty replay frame at tick {} violates sparse format",
                frame.tick.0
            )));
        }
        if frame.commands.len() > MAX_REPLAY_COMMANDS_PER_FRAME {
            return Err(NetError::InvalidFrame(format!(
                "replay frame at tick {} command count {} exceeds MAX_REPLAY_COMMANDS_PER_FRAME ({MAX_REPLAY_COMMANDS_PER_FRAME})",
                frame.tick.0,
                frame.commands.len()
            )));
        }
        total_commands = total_commands.saturating_add(frame.commands.len());
        if total_commands > MAX_REPLAY_TOTAL_COMMANDS {
            return Err(NetError::InvalidFrame(format!(
                "replay total commands {total_commands} exceeds MAX_REPLAY_TOTAL_COMMANDS ({MAX_REPLAY_TOTAL_COMMANDS})"
            )));
        }
        if let Some(prev) = prev_frame_tick
            && frame.tick <= prev
        {
            return Err(NetError::InvalidFrame(format!(
                "non-strictly ascending replay frames: tick {} does not exceed tick {}",
                frame.tick.0, prev.0
            )));
        }
        for cmd in &frame.commands {
            validate_replay_command_bounds(cmd, sandbox_spawn_budget)?;
            if let ReplayCommand::EnqueuePending(sc) = cmd
                && sc.tick < frame.tick
            {
                return Err(NetError::InvalidFrame(format!(
                    "queued command target tick {} precedes enqueue tick {}",
                    sc.tick.0, frame.tick.0
                )));
            }
        }
        if frame.tick.0 >= replay.header.total_ticks {
            let terminal_enqueues_only = frame.tick.0 == replay.header.total_ticks
                && frame
                    .commands
                    .iter()
                    .all(|cmd| matches!(cmd, ReplayCommand::EnqueuePending(_)));
            if !terminal_enqueues_only {
                return Err(NetError::InvalidFrame(format!(
                    "replay frame at tick {} exceeds total_ticks ({})",
                    frame.tick.0, replay.header.total_ticks
                )));
            }
        }
        prev_frame_tick = Some(frame.tick);
    }
    let mut prev_cp_tick: Option<Tick> = None;
    for cp in &replay.checkpoints {
        if let Some(prev) = prev_cp_tick
            && cp.tick < prev
        {
            return Err(NetError::InvalidFrame(format!(
                "unsorted replay checkpoints: tick {} precedes tick {}",
                cp.tick.0, prev.0
            )));
        }
        if cp.tick.0 > replay.header.total_ticks {
            return Err(NetError::InvalidFrame(format!(
                "replay checkpoint at tick {} exceeds total_ticks ({})",
                cp.tick.0, replay.header.total_ticks
            )));
        }
        prev_cp_tick = Some(cp.tick);
    }
    validate_transition_ticks(
        replay.tree_edits.iter().map(|(t, _)| *t),
        replay.tree_edits.len(),
        MAX_TREE_EDITS,
        replay.header.total_ticks,
        "tree_edits",
        "tree",
    )?;
    validate_transition_ticks(
        replay.registry_transitions.iter().map(|(t, _)| *t),
        replay.registry_transitions.len(),
        MAX_REGISTRY_TRANSITIONS,
        replay.header.total_ticks,
        "registry_transitions",
        "registry",
    )?;
    if !replay.registry_transitions.is_empty() && replay.initial_registry.is_none() {
        return Err(NetError::InvalidFrame(String::from(
            "replay with non-empty registry_transitions must specify initial_registry",
        )));
    }
    if let Some(initial) = &replay.initial_registry {
        initial
            .validate()
            .map_err(|err| NetError::InvalidFrame(format!("invalid initial_registry: {err}")))?;
        if replay.registry_transitions.is_empty()
            && replay.header.mod_registry_hash != [0_u8; 32]
            && !replay.matches_registry_hash(initial)
        {
            return Err(NetError::ModRegistryMismatch {
                diff: replay.format_registry_mismatch_diff(initial),
            });
        }
    }
    for (tick, reg) in &replay.registry_transitions {
        reg.validate().map_err(|err| {
            NetError::InvalidFrame(format!(
                "invalid registry_transitions entry at tick {}: {err}",
                tick.0
            ))
        })?;
    }
    if let Some((_, final_reg)) = replay.registry_transitions.last()
        && replay.header.mod_registry_hash != [0_u8; 32]
        && !replay.matches_registry_hash(final_reg)
    {
        return Err(NetError::ModRegistryMismatch {
            diff: replay.format_registry_mismatch_diff(final_reg),
        });
    }
    validate_transition_ticks(
        replay
            .income_multiplier_transitions
            .iter()
            .map(|&(t, _, _)| t),
        replay.income_multiplier_transitions.len(),
        MAX_INCOME_TRANSITIONS,
        replay.header.total_ticks,
        "income_multiplier_transitions",
        "income",
    )?;
    validate_transition_ticks(
        replay
            .player_income_multiplier_transitions
            .iter()
            .map(|&(t, _, _)| t),
        replay.player_income_multiplier_transitions.len(),
        MAX_INCOME_TRANSITIONS,
        replay.header.total_ticks,
        "player_income_multiplier_transitions",
        "player income",
    )?;
    Ok(())
}

enum SanitizedMapId<'a> {
    Empty,
    DirectSlug(&'a str),
    Namespaced { full: &'a str },
}

fn is_valid_map_slug_chars(segment: &str) -> bool {
    !segment.is_empty()
        && !segment.starts_with('.')
        && segment
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

fn sanitize_map_slug(map_id: &str) -> Result<SanitizedMapId<'_>, NetError> {
    if map_id.is_empty() {
        return Ok(SanitizedMapId::Empty);
    }
    if map_id
        .chars()
        .any(|c| c == '\0' || c.is_control() || matches!(c, '/' | '\\'))
        || map_id.contains("..")
        || map_id.starts_with('.')
    {
        return Err(NetError::InvalidFrame(format!(
            "invalid replay map_id '{map_id}': path traversal, control chars, or path separators are forbidden"
        )));
    }
    let slug = map_id.strip_suffix(".tmx").unwrap_or(map_id);
    if let Some((mod_part, map_part)) = slug.split_once(':') {
        if map_part.contains(':')
            || !is_valid_map_slug_chars(mod_part)
            || !is_valid_map_slug_chars(map_part)
        {
            return Err(NetError::InvalidFrame(format!(
                "invalid namespaced replay map_id '{map_id}': contains forbidden characters"
            )));
        }
        return Ok(SanitizedMapId::Namespaced { full: slug });
    }
    if !is_valid_map_slug_chars(slug) {
        return Err(NetError::InvalidFrame(format!(
            "invalid replay map_id '{map_id}': contains forbidden characters"
        )));
    }
    Ok(SanitizedMapId::DirectSlug(slug))
}

fn load_mod_map_entry_safe(entry: &ModMapEntry) -> Option<MapData> {
    let meta = fs::symlink_metadata(&entry.path).ok()?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return None;
    }
    load_tmx_map(&entry.path).ok().map(|loaded| loaded.map)
}

fn probe_slug_in_maps_dir(
    dir: &Path,
    slug: &str,
    replay: &ReplayFile,
    mismatched_hash: &mut Option<[u8; 32]>,
) -> Option<MapData> {
    let canon_dir = fs::canonicalize(dir).ok()?;
    let file_name = format!("{slug}.tmx");
    let candidates = [
        dir.join(&file_name),
        dir.join("survival").join(&file_name),
        dir.join("challenge").join(&file_name),
        dir.join("campaign").join(&file_name),
    ];
    for slug_path in candidates {
        if let Ok(meta) = fs::symlink_metadata(&slug_path)
            && !meta.file_type().is_symlink()
            && meta.file_type().is_file()
            && let Ok(canon_file) = fs::canonicalize(&slug_path)
            && canon_file.starts_with(&canon_dir)
            && let Ok(loaded) = load_tmx_map(&canon_file)
        {
            if replay.matches_map_hash(&loaded.map) {
                return Some(loaded.map);
            }
            *mismatched_hash = Some(loaded.map.content_hash());
        }
    }
    None
}

fn resolve_map_for_replay(
    replay: &ReplayFile,
    maps_dir: Option<&Path>,
    mod_maps: &[ModMapEntry],
) -> Result<Option<MapData>, NetError> {
    let map_id = &replay.header.config.map_id;
    let target_hash = replay.header.map_hash;
    let sanitized = sanitize_map_slug(map_id)?;
    let mut mismatched_hash: Option<[u8; 32]> = None;

    // 1. Search mod-bundled maps (`mods/<id>/maps/*.tmx`) by namespaced ID or slug, requiring
    //    exact hash match.
    if !mod_maps.is_empty() {
        let mut preferred_idx: Option<usize> = None;
        for (idx, entry) in mod_maps.iter().enumerate() {
            let id_matches = match sanitized {
                SanitizedMapId::Namespaced { full } => entry.map_id == full,
                SanitizedMapId::DirectSlug(slug) => {
                    entry.map_id == slug
                        || entry
                            .map_id
                            .rsplit_once(':')
                            .is_some_and(|(_, tail)| tail == slug)
                }
                SanitizedMapId::Empty => false,
            };
            if id_matches {
                preferred_idx = Some(idx);
                if let Some(map) = load_mod_map_entry_safe(entry) {
                    if replay.matches_map_hash(&map) {
                        return Ok(Some(map));
                    }
                    mismatched_hash = Some(map.content_hash());
                }
            }
        }
        for (idx, entry) in mod_maps.iter().enumerate() {
            if preferred_idx == Some(idx) {
                continue;
            }
            if let Some(map) = load_mod_map_entry_safe(entry)
                && replay.matches_map_hash(&map)
            {
                return Ok(Some(map));
            }
        }
    }

    // 2. Search strictly inside `maps_dir` (including `survival/`, `challenge/`, `campaign/`
    //    playable subdirectories — never arbitrary host paths!) and require hash match.
    if let Some(dir) = maps_dir
        && dir.is_dir()
    {
        if let SanitizedMapId::DirectSlug(slug) = sanitized
            && let Some(found) = probe_slug_in_maps_dir(dir, slug, replay, &mut mismatched_hash)
        {
            return Ok(Some(found));
        }

        if let Ok((all_maps, _)) = load_all_playable_maps_isolated(dir) {
            if let Some(exact) = all_maps.iter().find(|m| replay.matches_map_hash(&m.map)) {
                return Ok(Some(exact.map.clone()));
            }
            if mismatched_hash.is_none()
                && let Some(by_id) = all_maps.iter().find(|m| m.metadata.id == *map_id)
            {
                mismatched_hash = Some(by_id.map.content_hash());
            }
        }
    }

    if let Some(actual_hash) = mismatched_hash {
        return Err(NetError::MapHashMismatch {
            expected: hex32(&target_hash),
            actual: hex32(&actual_hash),
        });
    }

    // 3. Recognize canonical synthetic 64x64 industrial skirmish fixtures (2..=10 spawns or bare flat)
    // strictly by exact recorded content hash.
    if let Some(flat) =
        resolve_synthetic_flat_map_by_hash(map_id, replay.header.config.biome, target_hash)
    {
        return Ok(Some(flat));
    }

    Err(NetError::MapHashMismatch {
        expected: hex32(&target_hash),
        actual: String::from("missing"),
    })
}

/// Constructs the canonical synthetic 64x64 flat industrial map for `slot_count` (`2..=10`) spawns.
#[must_use]
pub fn build_synthetic_flat_map(map_id: &str, biome: BiomeKind, slot_count: u8) -> MapData {
    let mut map = MapData::flat_industrial(64, 64)
        .with_name(map_id)
        .with_biome(biome);
    let preset_spawns = [
        TilePos::new(10, 10),
        TilePos::new(54, 54),
        TilePos::new(10, 54),
        TilePos::new(54, 10),
        TilePos::new(32, 10),
        TilePos::new(32, 54),
        TilePos::new(10, 32),
        TilePos::new(54, 32),
        TilePos::new(22, 22),
        TilePos::new(42, 42),
    ];
    let n = usize::from(slot_count.clamp(2, 10));
    map.spawns = preset_spawns[..n].to_vec();
    let _ = map.set_tile(TilePos::new(14, 10), TerrainKind::ResourceNode);
    let _ = map.set_tile(TilePos::new(50, 54), TerrainKind::ResourceNode);
    map
}

/// Matches an explicit synthetic flat map (`2..=10` seeded spawns or bare 64x64 floor)
/// strictly by exact [`MapData::content_hash`].
#[must_use]
pub fn resolve_synthetic_flat_map_by_hash(
    map_id: &str,
    biome: BiomeKind,
    target_hash: [u8; 32],
) -> Option<MapData> {
    for slots in 2_u8..=10 {
        let flat = build_synthetic_flat_map(map_id, biome, slots);
        if flat.content_hash() == target_hash {
            return Some(flat);
        }
    }
    let bare_flat = MapData::flat_industrial(64, 64)
        .with_name(map_id)
        .with_biome(biome);
    if bare_flat.content_hash() == target_hash {
        return Some(bare_flat);
    }
    None
}

/// Normalizes a replay `game_mode` identifier by delegating to [`rw_modding::normalize_game_mode_id`]
/// (stripping any optional namespace prefix such as `"core:"`, lowercasing ASCII, and defaulting
/// empty inputs to `"standard_skirmish"`), keeping `rw.state.mode_active` 100% consistent across
/// `rw-modding`, `rw-net`, `rw-headless`, and `rw-client`.
#[must_use]
pub fn normalize_replay_game_mode(game_mode: &str) -> String {
    normalize_game_mode_id(game_mode)
}

#[derive(Default)]
struct ResolvedReplayMods {
    mode: Option<rw_modding::GameModeProto>,
    registry: Option<Arc<BakedRegistry>>,
    mod_sink: Option<LuauModBridgeCore>,
    mod_maps: Vec<ModMapEntry>,
}

#[expect(
    clippy::too_many_lines,
    reason = "resolves replay mod pack scoped to header mod_hashes, initializes LuauRuntime, and formats detailed mismatch diffs"
)]
fn resolve_mods_for_replay(
    replay: &ReplayFile,
    mods_dir: Option<&Path>,
) -> Result<ResolvedReplayMods, NetError> {
    let Some(dir) = mods_dir else {
        if !replay.header.mod_hashes.is_empty() {
            let expected_mod_digests: Vec<ModDigestEntry> = replay
                .header
                .mod_hashes
                .iter()
                .map(|(mod_id, hash)| ModDigestEntry {
                    mod_id: mod_id.clone(),
                    version: String::new(),
                    hash_hex: hex32(hash),
                })
                .collect();
            return Err(NetError::ModRegistryMismatch {
                diff: format_mod_mismatch_diff(
                    replay.header.mod_registry_hash,
                    default_cyberpunk_registry().content_hash,
                    &expected_mod_digests,
                    &[],
                ),
            });
        }
        return Ok(ResolvedReplayMods::default());
    };
    if !dir.is_dir() {
        if replay.header.mod_hashes.is_empty() {
            return Ok(ResolvedReplayMods::default());
        }
        return Err(NetError::Sim(format!(
            "mods directory '{}' does not exist",
            dir.display()
        )));
    }

    let load_opts = if replay.header.mod_hashes.is_empty() {
        ModLoadOptions {
            isolate_errors: true,
            ..ModLoadOptions::default()
        }
    } else {
        let enabled_mods: BTreeSet<String> = replay
            .header
            .mod_hashes
            .iter()
            .map(|(id, _)| id.clone())
            .collect();
        let load_order: Vec<String> = replay
            .header
            .mod_hashes
            .iter()
            .map(|(id, _)| id.clone())
            .collect();
        ModLoadOptions {
            enabled_mods: Some(enabled_mods),
            load_order,
            isolate_errors: true,
        }
    };
    let pack = ModLoader::new()
        .load_directory_with_options(dir, &load_opts)
        .map_err(|err| {
            NetError::Sim(format!(
                "failed loading mods from '{}': {err}",
                dir.display()
            ))
        })?;

    if replay.matches_registry_hash(&pack.registry) {
        let mut runtime = LuauRuntime::new(LuauRuntimeConfig {
            seed: replay.header.seed,
            ..LuauRuntimeConfig::default()
        })
        .map_err(|err| NetError::Sim(format!("failed creating LuauRuntime: {err}")))?;
        let rt_diags = runtime
            .load_mod_pack_isolated(&pack)
            .map_err(|err| NetError::Sim(format!("failed executing mod scripts: {err}")))?;
        for diag in &rt_diags {
            tracing::warn!(
                mod_id = %diag.mod_id,
                error = %diag.message,
                "isolated failing community mod script during replay verification"
            );
        }
        let active_mode = seed_game_mode_state(&mut runtime, &replay.header.config.game_mode)
            .map_err(|err| {
                NetError::Sim(format!(
                    "failed configuring replay game_mode '{}': {err}",
                    replay.header.config.game_mode
                ))
            })?;
        tracing::trace!(mode_active = %active_mode, "seeded replay Luau runtime mode_active");
        let mode =
            rw_modding::GameModeProto::find(&pack.game_modes, &replay.header.config.game_mode)
                .cloned();
        let mod_maps = pack.mod_maps;
        let sink = LuauModBridgeCore::new(
            runtime,
            pack.unit_ids_by_name,
            pack.weapon_ids_by_name,
            pack.ability_ids_by_name,
            "replay_verification",
        );
        return Ok(ResolvedReplayMods {
            mode,
            registry: Some(Arc::new(pack.registry)),
            mod_sink: Some(sink),
            mod_maps,
        });
    }

    // If the replay was recorded with the built-in baseline registry (no mods), fall back cleanly.
    if replay.header.mod_hashes.is_empty()
        && replay.matches_registry_hash(&default_cyberpunk_registry())
    {
        return Ok(ResolvedReplayMods::default());
    }

    Err(NetError::ModRegistryMismatch {
        diff: replay.format_registry_mismatch_diff(&pack.registry),
    })
}

fn apply_mode_survival_rosters(world: &mut SimWorld, mode: Option<&rw_modding::GameModeProto>) {
    if let Some(mode) = mode {
        world
            .configure_survival_rosters(mode.survival_normal_roster(), mode.survival_boss_roster());
    }
}

fn build_sim_world(
    replay: &ReplayFile,
    map_override: Option<&MapData>,
    registry: Option<&Arc<BakedRegistry>>,
    mode: Option<&rw_modding::GameModeProto>,
) -> Result<SimWorld, NetError> {
    let mut config = replay.header.config.clone();
    let resolved_map = if let Some(explicit) = map_override {
        if replay.header.map_hash != [0_u8; 32] && !replay.matches_map_hash(explicit) {
            return Err(NetError::MapHashMismatch {
                expected: hex32(&replay.header.map_hash),
                actual: hex32(&explicit.content_hash()),
            });
        }
        Some(explicit.clone())
    } else if replay.header.map_hash == [0_u8; 32] {
        None
    } else if let Some(synth) =
        resolve_synthetic_flat_map_by_hash(&config.map_id, config.biome, replay.header.map_hash)
    {
        Some(synth)
    } else {
        return Err(NetError::MapHashMismatch {
            expected: hex32(&replay.header.map_hash),
            actual: String::from("missing"),
        });
    };
    if let Some(reg) = registry {
        reg.validate()
            .map_err(|err| NetError::InvalidFrame(format!("invalid registry: {err}")))?;
        if replay.initial_registry.is_none()
            && replay.registry_transitions.is_empty()
            && replay.header.mod_registry_hash != [0_u8; 32]
            && !replay.matches_registry_hash(reg)
        {
            return Err(NetError::ModRegistryMismatch {
                diff: replay.format_registry_mismatch_diff(reg),
            });
        }
    } else if replay.initial_registry.is_none()
        && replay.registry_transitions.is_empty()
        && replay.header.mod_registry_hash != [0_u8; 32]
    {
        let builtin = default_cyberpunk_registry();
        if !replay.matches_registry_hash(&builtin) {
            return Err(NetError::ModRegistryMismatch {
                diff: replay.format_registry_mismatch_diff(&builtin),
            });
        }
    }
    if config.mode_rules.is_none()
        && let Some(mode) = mode
    {
        let mut rules = mode.rules();
        rules.tech_level_cap = mode.tech_level_cap.clamp(1, 4);
        config.mode_rules = Some(rules);
    }
    let mut world = if resolved_map.is_none() && registry.is_none() {
        SimWorld::new(config).map_err(|err| NetError::Sim(err.to_string()))?
    } else {
        let map = resolved_map.unwrap_or_else(|| {
            MapData::flat_industrial(64, 64)
                .with_name(config.map_id.clone())
                .with_biome(config.biome)
        });
        let reg = registry
            .cloned()
            .unwrap_or_else(|| Arc::new(default_cyberpunk_registry()));
        let sandbox = config.mode_rules.is_some_and(|r| r.is_sandbox);
        let min_teams: u8 = if sandbox { 1 } else { 2 };
        let team_count = config
            .players
            .iter()
            .map(|p| p.team.0)
            .max()
            .unwrap_or(min_teams.saturating_sub(1))
            .saturating_add(1)
            .max(min_teams);
        SimWorld::with_world(map, Arc::clone(&reg), config.seed, team_count, config)
    };
    apply_mode_survival_rosters(&mut world, mode);
    if let Some(rules) = replay.header.world_rules {
        if world.max_tech_level() != rules.max_tech_level {
            world.set_max_tech_level(rules.max_tech_level);
        }
        if world.reveal_on_fire() != rules.reveal_on_fire {
            world.set_reveal_on_fire(rules.reveal_on_fire);
        }
        if world.passive_requires_sight() != rules.passive_requires_sight {
            world.set_passive_requires_sight(rules.passive_requires_sight);
        }
    }
    Ok(world)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rw_types::{FogMode, WinCondition};

    #[test]
    fn normalize_replay_game_mode_handles_core_prefix_case_and_blank() {
        assert_eq!(normalize_replay_game_mode(""), "standard_skirmish");
        assert_eq!(normalize_replay_game_mode("   "), "standard_skirmish");
        assert_eq!(
            normalize_replay_game_mode("standard_skirmish"),
            "standard_skirmish"
        );
        assert_eq!(
            normalize_replay_game_mode("core:standard_skirmish"),
            "standard_skirmish"
        );
        assert_eq!(
            normalize_replay_game_mode("  core:Income_Wars  "),
            "income_wars"
        );
        assert_eq!(
            normalize_replay_game_mode("custom_mod:hq_assassination"),
            "hq_assassination"
        );
        assert_eq!(
            normalize_replay_game_mode("core:bad\"mode;drop"),
            "badmodedrop"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies tick-0 transition checkpoint replay and enemy modular_slots redaction"
    )]
    fn perspective_snapshot_redacts_enemy_modular_slots_and_tick0_transition_verifies() {
        let mut reg = rw_sim::default_cyberpunk_registry();
        let spider_type = rw_types::UnitTypeId(99);
        let mut spider_proto = reg
            .unit(rw_sim::unit_ids::HEAVY_TANK)
            .expect("heavy tank")
            .clone();
        let railgun_code = reg
            .weapon(rw_sim::weapon_ids::RAILGUN)
            .expect("railgun")
            .code_name
            .clone();
        spider_proto.id = spider_type;
        spider_proto.code_name = String::from("core:modular_spider");
        spider_proto.display_name = String::from("Modular Spider");
        spider_proto.traits.max_module_slots = Some(6);
        spider_proto
            .traits
            .module_weapons
            .insert(rw_types::ModularSlotKind::SmallGun, railgun_code);
        reg.units.push(spider_proto);
        let registry = Arc::new(
            BakedRegistry::bake(reg.mods, reg.units, reg.weapons, reg.abilities)
                .expect("rebake test registry"),
        );

        let cfg = MatchConfig::default_skirmish(909, "pass4_replay_parity");
        let map = MapData::flat_industrial(64, 64);
        let mut world =
            SimWorld::with_world(map.clone(), Arc::clone(&registry), cfg.seed, 2, cfg.clone());
        let mut recorder =
            ReplayRecorder::with_defaults(cfg, map.content_hash(), registry.content_hash);

        // 1. Tick-0 income multiplier transition followed by a tick-0 save checkpoint AND
        //    subsequent ticks (`total_ticks > 0`) must verify cleanly without false tick-0 desync!
        world.set_team_income_multiplier(TeamId(1), 140);
        recorder.record_income_multiplier_transition(Tick::ZERO, TeamId(1), 140);
        recorder.record_checkpoint(world.checksums());

        let spawn_cmds = vec![
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: rw_sim::unit_ids::COMMAND_CENTER,
                pos: Vec2Fx::from_ints(16, 16),
                count: 1,
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(1),
                unit_type: spider_type,
                pos: Vec2Fx::from_ints(20, 16),
                count: 1,
            },
        ];
        let sim_cmds: Vec<SimCommand> = spawn_cmds
            .iter()
            .map(ReplayCommand::to_sim_command)
            .collect();
        world.step(&sim_cmds);
        recorder.record_tick(Tick::ZERO, &spawn_cmds, Some(world.checksums()));

        let spider_id = world
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.team == TeamId(1) && u.unit_type == spider_type)
            .expect("enemy modular spider")
            .id;
        let install_cmds = vec![
            ReplayCommand::SandboxGrantCredits {
                team: TeamId(1),
                delta: 10_000,
            },
            ReplayCommand::ModularSlotAction {
                team: TeamId(1),
                spider: spider_id,
                slot_index: 0,
                action: rw_types::ModularSlotAction::Install(rw_types::ModularSlotKind::SmallGun),
            },
        ];
        let install_sim: Vec<SimCommand> = install_cmds
            .iter()
            .map(ReplayCommand::to_sim_command)
            .collect();
        world.step(&install_sim);
        recorder.record_tick(Tick(1), &install_cmds, Some(world.checksums()));

        let replay = recorder.finish(world.checksums());
        let report =
            verify_replay_with_assets(&replay, Some(map.clone()), Some(Arc::clone(&registry)))
                .expect("verify replay");
        assert!(
            report.passed,
            "tick-0 transition checkpoint + subsequent ticks must verify cleanly: {report:?}"
        );

        // 2. perspective_snapshot with respect_fog == true must redact enemy `modular_slots`
        //    while keeping Team 1's own `modular_slots` intact.
        let mut player =
            ReplayPlayer::with_world_assets(replay, Some(map), Some(registry)).unwrap();
        player.seek(Tick(2)).unwrap();
        player.set_respect_fog(true);

        player.set_perspective(Some(TeamId(0)));
        let t0_snap = player.perspective_snapshot();
        let enemy_spider = t0_snap
            .units
            .iter()
            .find(|u| u.id == spider_id)
            .expect("visible enemy spider");
        assert!(
            enemy_spider
                .modular_slots
                .iter()
                .all(|s| s.kind == rw_types::ModularSlotKind::Empty && s.paid_cost == 0),
            "perspective_snapshot must redact enemy modular_slots: {:?}",
            enemy_spider.modular_slots
        );

        player.set_perspective(Some(TeamId(1)));
        let t1_snap = player.perspective_snapshot();
        let own_spider = t1_snap
            .units
            .iter()
            .find(|u| u.id == spider_id)
            .expect("own spider");
        assert_eq!(
            own_spider.modular_slots[0].kind,
            rw_types::ModularSlotKind::SmallGun,
            "owner perspective must preserve own modular_slots"
        );
    }

    fn copy_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
        fs::create_dir_all(dst)?;
        for entry in fs::read_dir(src)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                copy_recursive(&entry.path(), &dst.join(entry.file_name()))?;
            } else {
                fs::copy(entry.path(), dst.join(entry.file_name()))?;
            }
        }
        Ok(())
    }

    fn core_sink(pack: &rw_modding::LoadedModPack, cfg: &MatchConfig) -> LuauModBridgeCore {
        let mut runtime = LuauRuntime::new(LuauRuntimeConfig {
            seed: cfg.seed,
            ..LuauRuntimeConfig::default()
        })
        .unwrap();
        runtime.load_mod_pack(pack).unwrap();
        runtime.seed_game_mode_state(&cfg.game_mode).unwrap();
        LuauModBridgeCore::new(
            runtime,
            pack.unit_ids_by_name.clone(),
            pack.weapon_ids_by_name.clone(),
            pack.ability_ids_by_name.clone(),
            "replay_test",
        )
    }

    #[test]
    fn scripted_hq_match_observes_all_objectives_across_rebuild_capture_and_resume() {
        let mut pack = ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .unwrap();
        let hq = pack.unit_ids_by_name["core:command_center"];
        let mut extra = pack.registry.unit(hq).unwrap().clone();
        extra.code_name = "custom:second_hq".into();
        extra.id = UnitTypeId(pack.registry.units.iter().map(|u| u.id.0).max().unwrap() + 1);
        let second = extra.id;
        pack.unit_ids_by_name
            .insert(extra.code_name.clone(), second);
        pack.registry.units.push(extra);
        let r = pack.registry;
        pack.registry = BakedRegistry::bake(r.mods, r.units, r.weapons, r.abilities).unwrap();
        let reg = Arc::new(pack.registry.clone());
        let mut cfg = MatchConfig::default_skirmish(45, "multiple_objectives");
        cfg.game_mode = "hq_assassination".into();
        cfg.win_condition = WinCondition::CommandCenterOnly;
        cfg.mode_rules = Some({
            let mode = pack
                .game_modes
                .iter()
                .find(|m| m.id() == "hq_assassination")
                .unwrap();
            let mut rules = mode.rules();
            rules.tech_level_cap = mode.tech_level_cap.clamp(1, 4);
            rules
        });
        let map = MapData::flat_industrial(96, 96)
            .with_name(cfg.map_id.clone())
            .with_biome(cfg.biome);
        let spawn = |team, unit_type, x, y| ReplayCommand::SandboxSpawnUnit {
            team: TeamId(team),
            unit_type,
            pos: Vec2Fx::from_ints(x, y),
            count: 1,
        };
        for simultaneous in [false, true] {
            let mut world =
                SimWorld::with_world(map.clone(), reg.clone(), cfg.seed, 2, cfg.clone());
            let mut sink = core_sink(&pack, &cfg);
            let mut recorder =
                ReplayRecorder::with_defaults(cfg.clone(), map.content_hash(), reg.content_hash);
            let mut ids = Vec::new();
            // The first check sees both teams. Losing the stock HQ leaves the
            // other objective intact through the next check on update 64.
            for tick in 0..127 {
                let orders = match tick {
                    0 => vec![
                        spawn(0, hq, 10, 10),
                        spawn(1, hq, 70, 70),
                        spawn(1, second, 70, 50),
                    ],
                    1 => vec![ReplayCommand::SandboxDestroyUnit { unit: ids[1] }],
                    64 => vec![ReplayCommand::SandboxDestroyUnit { unit: ids[2] }],
                    65 => vec![spawn(1, second, 50, 70)],
                    100 if simultaneous => vec![
                        ReplayCommand::SandboxDestroyUnit { unit: ids[0] },
                        ReplayCommand::SandboxDestroyUnit { unit: ids[3] },
                    ],
                    100 => vec![ReplayCommand::SandboxSetTeam {
                        unit: ids[3],
                        new_team: TeamId(0),
                    }],
                    _ => vec![],
                };
                let commands: Vec<_> = orders.iter().map(ReplayCommand::to_sim_command).collect();
                let events = world.step_with_hooks(&commands, Some(&mut sink));
                ids.extend(events.spawned.iter().map(|ev| ev.unit));
                recorder.record_tick(Tick(tick), &orders, None);
                if tick == 65 || tick == 110 {
                    let save = MatchSave::capture("multiple_objectives", &recorder, &world);
                    let save = MatchSave::from_bytes(&save.to_bytes().unwrap()).unwrap();
                    sink = core_sink(&pack, &cfg);
                    let resumed = save
                        .restore_world_with_hooks(
                            Some(map.clone()),
                            Some(reg.clone()),
                            Some(&mut sink),
                        )
                        .unwrap();
                    assert_eq!(world.checksums(), resumed.checksums());
                    world = resumed;
                    recorder = save.resume_recorder(&world).unwrap();
                }
                if tick < 126 {
                    assert!(
                        !world.is_match_over(),
                        "premature result on update {}",
                        tick + 1
                    );
                }
            }
            assert_eq!(world.is_draw(), simultaneous);
            assert_eq!(world.winner_team(), (!simultaneous).then_some(TeamId(0)));
        }
    }

    #[test]
    fn strategic_alert_follows_the_actual_launch_and_authored_flight_curve() {
        let pack = ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .unwrap();
        let cfg = MatchConfig::default_skirmish(47, "strategic_launch");
        let mut sink = core_sink(&pack, &cfg);
        let mut reg = pack.registry.clone();
        let silo_type = pack.unit_ids_by_name["core:nuke_launcher"];
        let ns = reg
            .units
            .iter_mut()
            .find(|u| u.id == silo_type)
            .unwrap()
            .traits
            .nuke_spec
            .as_mut()
            .unwrap();
        ns.launch_speed = Fixed::from_ratio(1, 4);
        ns.acceleration = Some(Fixed::from_ratio(1, 8));
        ns.max_speed = Some(Fixed::from_ratio(7, 2));
        let mut world = SimWorld::with_world(
            MapData::flat_industrial(96, 96),
            Arc::new(reg),
            cfg.seed,
            2,
            cfg,
        );
        let silo = world
            .spawn_unit(TeamId(0), silo_type, Vec2Fx::from_ints(12, 12))
            .unwrap();
        let mut commands = vec![
            SimCommand::SandboxStockpileOrdnance {
                unit: silo,
                count: 1,
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LaunchNuke {
                    silo,
                    target: Vec2Fx::from_ints(62, 62),
                },
            },
        ];
        let mut launches = 0;
        for _ in 0..300 {
            let events = world.step_with_hooks(&commands, Some(&mut sink));
            commands.clear();
            let nuke_count = events
                .shots
                .iter()
                .filter(|s| s.kind == rw_types::ProjectileKind::Nuke)
                .count();
            let alerts = events
                .notifications
                .iter()
                .filter(|n| n.title == "NUKE ALERT" && n.severity == 3)
                .count();
            assert_eq!(alerts, nuke_count);
            launches += nuke_count;
        }
        assert_eq!(launches, 1);
        let missiles = world.projectiles().dense_slice();
        assert_eq!(missiles.len(), 1);
        assert_eq!(missiles[0].speed, Fixed::from_ratio(7, 2));
    }

    #[test]
    fn typed_ability_effects_apply_once_with_or_without_core_luau() {
        let pack = ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .unwrap();
        let tank = pack.unit_ids_by_name["core:tank"];
        let cfg = MatchConfig::default_skirmish(21, "ability_hooks");
        for (name, effect, shield, enemy) in [
            ("addon:emp_pulse", None, 100, 1000),
            ("addon:echo", None, 100, 1000),
            ("addon:discharge", Some("emp"), 100, 820),
            ("addon:protect", Some("shield"), 400, 1000),
            ("addon:overcharge_shield", Some("shield_boost"), 400, 1000),
        ] {
            let mut r = pack.registry.clone();
            let id = pack.ability_ids_by_name["core:emp_pulse"];
            let a = r.abilities.iter_mut().find(|p| p.id == id).unwrap();
            *a = rw_types::AbilityProto {
                id,
                code_name: name.into(),
                effect: effect.map(str::to_owned),
                range: Fixed::from_int(20),
                cooldown_ticks: 90,
                energy_cost: 45,
                ..Default::default()
            };
            let t = r.units.iter_mut().find(|u| u.id == tank).unwrap();
            t.abilities = vec![id];
            t.max_shield = 1000;
            t.weapons.clear();
            t.traits.turrets.clear();
            let reg =
                Arc::new(BakedRegistry::bake(r.mods, r.units, r.weapons, r.abilities).unwrap());
            for hooked in [false, true] {
                let mut sink = core_sink(&pack, &cfg);
                let mut world = SimWorld::with_world(
                    MapData::flat_industrial(64, 64),
                    reg.clone(),
                    cfg.seed,
                    2,
                    cfg.clone(),
                );
                let caster = world
                    .spawn_unit(TeamId(0), tank, Vec2Fx::from_ints(8, 8))
                    .unwrap();
                let point = Vec2Fx::from_ints(20, 8);
                let target = world.spawn_unit(TeamId(1), tank, point).unwrap();
                let before = world.player_credits(PlayerId(0));
                let cast = SimCommand::Player {
                    player: PlayerId(0),
                    command: PlayerCommand::UseAbility {
                        units: vec![caster],
                        ability: id,
                        target_point: Some(point),
                        target_unit: None,
                    },
                };
                let events = world.step_with_hooks(
                    &[
                        SimCommand::SandboxSetHealth {
                            unit: caster,
                            hp: 100,
                            shield: Some(100),
                        },
                        cast.clone(),
                        cast,
                    ],
                    hooked.then_some(&mut sink as &mut dyn ModEventSink),
                );
                let active = effect.is_some();
                assert_eq!(events.abilities.len(), usize::from(active));
                assert_eq!(
                    world.unit(caster).unwrap().shield,
                    shield,
                    "{name}, hooks={hooked}"
                );
                assert_eq!(
                    world.unit(target).unwrap().shield,
                    enemy,
                    "{name}, hooks={hooked}"
                );
                assert_eq!(
                    before - world.player_credits(PlayerId(0)),
                    if active { 45 } else { 0 }
                );
                assert_eq!(world.unit(caster).unwrap().ability_cooldowns[0] > 0, active);
                assert_eq!(events.notifications.len(), usize::from(active && hooked));
            }
        }
    }

    fn check_mode_resume(mods_dir: &Path, mode: &str, first: u64, period: u64, bonus: i32) {
        let pack = ModLoader::new().load_directory(mods_dir).unwrap();
        let reg = Arc::new(pack.registry.clone());
        let mut cfg = MatchConfig::default_skirmish(8453, "payouts");
        mode.clone_into(&mut cfg.game_mode);
        cfg.set_fog_mode(FogMode::None);
        if let Some(mode_proto) = rw_modding::GameModeProto::find(&pack.game_modes, mode) {
            let mut rules = mode_proto.rules();
            rules.tech_level_cap = mode_proto.tech_level_cap.clamp(1, 4);
            cfg.mode_rules = Some(rules);
        }
        let map = MapData::flat_industrial(64, 64)
            .with_name(cfg.map_id.clone())
            .with_biome(cfg.biome);
        let mut world =
            SimWorld::with_world(map.clone(), Arc::clone(&reg), cfg.seed, 2, cfg.clone());
        let make_sink = || core_sink(&pack, &cfg);
        let mut sink = make_sink();
        let mut recorder =
            ReplayRecorder::with_defaults(cfg.clone(), map.content_hash(), reg.content_hash);
        let mut orders = vec![];
        for (team, x) in [(0, 8), (1, 50)] {
            orders.push(ReplayCommand::SandboxSpawnUnit {
                team: TeamId(team),
                unit_type: pack.unit_ids_by_name["core:builder"],
                pos: Vec2Fx::from_ints(x, 30),
                count: 1,
            });
        }
        for t in 0..=first + period {
            // Save immediately before the first grant and between the two grants.
            if t == first || t == first + period / 2 {
                let save = MatchSave::capture(mode, &recorder, &world);
                let save = MatchSave::from_bytes(&save.to_bytes().unwrap()).unwrap();
                sink = make_sink();
                world = save
                    .restore_world_with_hooks(
                        Some(map.clone()),
                        Some(Arc::clone(&reg)),
                        Some(&mut sink),
                    )
                    .unwrap();
                assert_eq!(world.checksums(), save.expected_checksum);
                recorder = save.resume_recorder(&world).unwrap();
            }
            let commands: Vec<_> = orders.iter().map(ReplayCommand::to_sim_command).collect();
            world.step_with_hooks(&commands, Some(&mut sink));
            recorder.record_tick(Tick(t), &orders, (t % 120 == 0).then(|| world.checksums()));
            orders.clear();
            let paid = i32::from(t >= first) + i32::from(t >= first + period);
            for team in [TeamId(0), TeamId(1)] {
                assert_eq!(
                    world.team_credits(team),
                    cfg.starting_credits + paid * bonus,
                    "{mode} {team:?} update {}",
                    t + 1
                );
            }
        }
        let save = MatchSave::capture(mode, &recorder, &world);
        let restored = save
            .restore_world_with_assets_dir(None, Some(mods_dir))
            .unwrap();
        assert_eq!(restored.checksums(), world.checksums());
    }

    #[test]
    fn mode_payouts_keep_their_absolute_tick_through_save_resume_and_reload() {
        let mods = std::env::temp_dir().join(format!("rw_mode_resume_{}", std::process::id()));
        let core = mods.join("core");
        copy_recursive(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods/core"),
            &core,
        )
        .unwrap();
        check_mode_resume(&mods, "income_wars", 1800, 1800, 1500);
        let path = core.join("data/game_modes/game_modes.toml");
        let rules = fs::read_to_string(&path)
            .unwrap()
            .replace(
                "dividend_interval_ticks = \"1800\"",
                "dividend_interval_ticks = \"700\"",
            )
            .replace("dividend_credits = \"1500\"", "dividend_credits = \"173\"")
            .replace(
                "sudden_death_tick = \"72000\"",
                "sudden_death_tick = \"613\"",
            )
            .replace(
                "escalation_interval_ticks = \"3600\"",
                "escalation_interval_ticks = \"241\"",
            )
            .replace(
                "escalation_credit_bonus = \"2500\"",
                "escalation_credit_bonus = \"273\"",
            );
        fs::write(path, rules).unwrap();
        check_mode_resume(&mods, "income_wars", 700, 700, 173);
        check_mode_resume(&mods, "sudden_death", 613, 241, 273);
        fs::remove_dir_all(mods).unwrap();
    }

    #[test]
    fn pass5_verify_replay_file_scopes_mods_to_header_mod_hashes() {
        use std::path::PathBuf;
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let tmp = std::env::temp_dir().join(format!(
            "rw_pass5_rwr_scoped_{}_{}",
            std::process::id(),
            nanos
        ));
        let res = (|| -> Result<(), String> {
            let mods_dir = tmp.join("mods");
            let repo_core = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../mods/core");
            copy_recursive(&repo_core, &mods_dir.join("core")).map_err(|e| e.to_string())?;

            let pack = ModLoader::new()
                .load_directory(&mods_dir)
                .map_err(|e| e.to_string())?;
            let reg = Arc::new(pack.registry.clone());
            let mod_hashes: Vec<(String, [u8; 32])> = reg
                .mods
                .iter()
                .map(|m| (m.mod_id.clone(), m.content_hash))
                .collect();

            let mut cfg = MatchConfig::default_skirmish(50504, "pass5_scoped_mods");
            if let Some(mode_proto) =
                rw_modding::GameModeProto::find(&pack.game_modes, &cfg.game_mode)
            {
                let mut rules = mode_proto.rules();
                rules.tech_level_cap = mode_proto.tech_level_cap.clamp(1, 4);
                cfg.mode_rules = Some(rules);
            }
            let map = MapData::flat_industrial(64, 64)
                .with_name(cfg.map_id.clone())
                .with_biome(cfg.biome);
            let mut world =
                SimWorld::with_world(map.clone(), Arc::clone(&reg), cfg.seed, 2, cfg.clone());
            let mut rt = LuauRuntime::new(LuauRuntimeConfig {
                seed: cfg.seed,
                ..LuauRuntimeConfig::default()
            })
            .map_err(|e| e.to_string())?;
            rt.load_mod_pack(&pack).map_err(|e| e.to_string())?;
            let _ = seed_game_mode_state(&mut rt, &cfg.game_mode).map_err(|e| e.to_string())?;
            let mut sink = LuauModBridgeCore::new(
                rt,
                pack.unit_ids_by_name,
                pack.weapon_ids_by_name,
                pack.ability_ids_by_name,
                "replay_test",
            );

            let mut recorder =
                ReplayRecorder::new(cfg, map.content_hash(), reg.content_hash, mod_hashes, 60);
            recorder.record_checkpoint(world.checksums());
            for t in 0..5_u64 {
                let _ = world.step_with_hooks(&[], Some(&mut sink));
                recorder.record_tick(Tick(t), &[], Some(world.checksums()));
            }
            let rwr_path = tmp.join("core_only.rwr");
            recorder
                .finish(world.checksums())
                .save_to_path(&rwr_path)
                .map_err(|e| e.to_string())?;

            // Add an unrelated community mod into `mods_dir` after recording.
            let extra = mods_dir.join("extra_unused_mod");
            fs::create_dir_all(&extra).map_err(|e| e.to_string())?;
            fs::write(
                extra.join("mod.toml"),
                "id = \"extra_unused_mod\"\nname = \"Unused\"\nversion = \"0.1.0\"\n",
            )
            .map_err(|e| e.to_string())?;

            let report = verify_replay_file_with_assets_dir(&rwr_path, None, Some(&mods_dir))
                .map_err(|e| e.to_string())?;
            assert!(
                report.passed,
                "core-only .rwr must verify cleanly when an extra unrelated mod is present in mods_dir: {report:?}"
            );
            Ok(())
        })();
        let _ = fs::remove_dir_all(&tmp);
        res.expect("pass5 scoped replay mod verification");
    }

    fn build_current_hot_reload_fixture() -> (MapData, SimWorld, ReplayFile, MatchSave, String) {
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let base_pack = ModLoader::new()
            .load_directory(&mods_dir)
            .expect("load core mods");
        let reg_v0 = base_pack.registry;
        let mut r_next = reg_v0.clone();
        let expected_renamed = format!("{}_hot_reload", r_next.units[0].code_name);
        r_next.units[0].code_name.clone_from(&expected_renamed);
        let reg_v1 =
            BakedRegistry::bake(r_next.mods, r_next.units, r_next.weapons, r_next.abilities)
                .expect("rebake hot-reload registry");

        let cfg = MatchConfig::default_skirmish(23, "v1_hot_reload");
        let map = MapData::flat_industrial(64, 64)
            .with_name(cfg.map_id.clone())
            .with_biome(cfg.biome);
        let mut recorder =
            ReplayRecorder::with_defaults(cfg.clone(), map.content_hash(), reg_v0.content_hash);
        let mut world = SimWorld::with_world(
            map.clone(),
            Arc::new(reg_v0.clone()),
            cfg.seed,
            2,
            cfg.clone(),
        );
        recorder.record_checkpoint(world.checksums());

        let grant_cmd = ReplayCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 250,
        };
        for tick_num in 0_u64..3 {
            if tick_num == 1 {
                assert!(
                    recorder
                        .try_record_registry_transition(Tick(tick_num), &reg_v0, &reg_v1)
                        .expect("record registry transition")
                );
                world.swap_registry(Arc::new(reg_v1.clone()));
            }
            let tick_cmds = if tick_num == 2 {
                vec![grant_cmd.clone()]
            } else {
                Vec::new()
            };
            let sim_cmds: Vec<SimCommand> = tick_cmds
                .iter()
                .map(ReplayCommand::to_sim_command)
                .collect();
            let _ = world.step(&sim_cmds);
            recorder.record_tick(Tick(tick_num), &tick_cmds, Some(world.checksums()));
        }

        let expected_replay = recorder.snapshot_world(&world);
        let expected_save = MatchSave::capture("v1_hot_reload_save", &recorder, &world)
            .with_pending_commands(vec![(
                Tick(4),
                vec![ReplayCommand::SandboxGrantCredits {
                    team: TeamId(1),
                    delta: 125,
                }],
            )])
            .with_next_sequence(9);
        (map, world, expected_replay, expected_save, expected_renamed)
    }

    #[test]
    fn v1_hot_reload_replay_roundtrips_and_verifies() {
        let (map, world, expected_replay, _, expected_renamed) = build_current_hot_reload_fixture();
        let replay_bytes = expected_replay.to_bytes().expect("encode v1 .rwr");
        let decoded_replay = ReplayFile::from_bytes(&replay_bytes).expect("decode v1 .rwr");
        assert_eq!(decoded_replay, expected_replay);
        assert_eq!(decoded_replay.header.version, REPLAY_FORMAT_VERSION);
        assert_eq!(decoded_replay.header.total_ticks, 3);
        assert_eq!(decoded_replay.frames.len(), 1);
        assert_eq!(decoded_replay.checkpoints.len(), 4);
        assert_eq!(decoded_replay.registry_transitions.len(), 1);
        assert_eq!(decoded_replay.registry_transitions[0].0, Tick(1));
        assert_eq!(
            decoded_replay.registry_transitions[0].1.units[0].code_name,
            expected_renamed
        );

        let report = verify_replay_with_assets(&decoded_replay, Some(map), None)
            .expect("verify v1 hot-reload .rwr");
        assert!(
            report.passed,
            "expected replay verification pass: {report:?}"
        );
        assert_eq!(report.checkpoints_verified, 4);
        assert_eq!(report.final_checksum, world.checksums());

        // Trailing garbage after a valid .rwr must be rejected.
        let mut replay_with_trailing = replay_bytes;
        replay_with_trailing.push(0xFF);
        assert!(ReplayFile::from_bytes(&replay_with_trailing).is_err());
    }

    #[test]
    fn v1_hot_reload_save_restores_and_resumes_strictly() {
        let (map, world, _, expected_save, expected_renamed) = build_current_hot_reload_fixture();
        let starting_credits = expected_save.replay.header.config.starting_credits;
        let save_bytes = expected_save.to_bytes().expect("encode v1 .rws");
        let decoded_save = MatchSave::from_bytes(&save_bytes).expect("decode v1 .rws");
        assert_eq!(decoded_save, expected_save);

        let mut save_with_trailing = save_bytes;
        save_with_trailing.push(0xFF);
        assert!(MatchSave::from_bytes(&save_with_trailing).is_err());

        let mut restored = decoded_save
            .restore_world(Some(map.clone()), None)
            .expect("restore v1 hot-reload .rws");
        assert_eq!(restored.checksums(), world.checksums());
        assert_eq!(restored.registry().units[0].code_name, expected_renamed);
        assert_eq!(restored.team_credits(TeamId(0)), starting_credits + 250);

        let mut resumed_rec = decoded_save
            .resume_recorder(&restored)
            .expect("resume recorder from v1 save");
        let (pending, next_seq) = decoded_save.resume_commands();
        assert_eq!(next_seq, 9);
        assert_eq!(pending.len(), 1);
        for tick_num in 3_u64..5 {
            let cmds = pending.get(&Tick(tick_num)).cloned().unwrap_or_default();
            let sim_cmds: Vec<SimCommand> =
                cmds.iter().map(ReplayCommand::to_sim_command).collect();
            let _ = restored.step(&sim_cmds);
            resumed_rec.record_tick(Tick(tick_num), &cmds, Some(restored.checksums()));
        }
        let resumed_save = MatchSave::capture("resumed_v1", &resumed_rec, &restored);
        let resumed_bytes = resumed_save.to_bytes().expect("encode resumed .rws");
        let reloaded_resumed = MatchSave::from_bytes(&resumed_bytes).expect("decode resumed .rws");
        let re_restored = reloaded_resumed
            .restore_world(Some(map), None)
            .expect("restore resumed .rws");
        assert_eq!(re_restored.checksums(), restored.checksums());
        assert_eq!(re_restored.team_credits(TeamId(1)), starting_credits + 125);
    }

    fn stage_broken_community_mod_dir(tmp: &Path) {
        fn copy_recursive(src: &Path, dst: &Path) {
            fs::create_dir_all(dst).expect("mkdir");
            for entry in fs::read_dir(src).expect("readdir") {
                let entry = entry.expect("entry");
                let from = entry.path();
                let to = dst.join(entry.file_name());
                if from.is_dir() {
                    copy_recursive(&from, &to);
                } else {
                    fs::copy(&from, &to).expect("copy");
                }
            }
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        copy_recursive(&root.join("mods/core"), &tmp.join("core"));
        let broken_mod = tmp.join("broken_script_mod");
        fs::create_dir_all(broken_mod.join("data")).expect("mkdir data");
        fs::create_dir_all(broken_mod.join("scripts")).expect("mkdir scripts");
        fs::write(
            broken_mod.join("mod.toml"),
            "id = \"broken_script_mod\"\nname = \"Broken Script Mod\"\nversion = \"1.0.0\"\nentry_luau = \"scripts/init.luau\"\n[dependencies]\ncore = \"*\"\n",
        )
        .expect("write mod.toml");
        fs::write(
            broken_mod.join("data/units.toml"),
            "[[units]]\ncode_name = \"broken_script_mod:scout_mk2\"\ndisplay_name = \"Scout Mk2\"\nmax_hp = 200\n",
        )
        .expect("write units.toml");
        fs::write(
            broken_mod.join("scripts/init.luau"),
            "error(\"intentional broken community script\")\n",
        )
        .expect("write init.luau");
    }

    #[test]
    fn mod018_resolve_mods_rejects_missing_mods_dir_and_isolates_broken_community_scripts() {
        let tmp = std::env::temp_dir().join(format!(
            "rw_net_mod018_{}_{}",
            std::process::id(),
            ATOMIC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("create staging dir");
        stage_broken_community_mod_dir(&tmp);

        let pack = ModLoader::new()
            .load_directory_with_options(
                &tmp,
                &ModLoadOptions {
                    isolate_errors: true,
                    ..ModLoadOptions::default()
                },
            )
            .expect("load staged mods");
        let reg = Arc::new(pack.registry.clone());
        let mod_hashes: Vec<(String, [u8; 32])> = reg
            .mods
            .iter()
            .map(|m| (m.mod_id.clone(), m.content_hash))
            .collect();
        assert_eq!(mod_hashes.len(), 2);

        let mut rt = LuauRuntime::new(LuauRuntimeConfig {
            seed: 18,
            ..LuauRuntimeConfig::default()
        })
        .expect("runtime");
        let diags = rt.load_mod_pack_isolated(&pack).expect("isolated load");
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].mod_id, "broken_script_mod");
        let _ = seed_game_mode_state(&mut rt, "standard_skirmish").expect("seed mode");
        let mut sink = LuauModBridgeCore::new(
            rt,
            pack.unit_ids_by_name.clone(),
            pack.weapon_ids_by_name.clone(),
            pack.ability_ids_by_name.clone(),
            "mod018_test",
        );

        let map = build_synthetic_flat_map("mod018_map", rw_types::BiomeKind::NeonRidge, 2);
        let mut cfg = MatchConfig::default_skirmish(18, "mod018_map");
        if let Some(gm) = rw_modding::GameModeProto::find(&pack.game_modes, &cfg.game_mode) {
            cfg.mode_rules = Some(gm.rules());
        }
        let mut world = SimWorld::with_world(map.clone(), Arc::clone(&reg), 18, 2, cfg.clone());
        let mut rec =
            ReplayRecorder::new(cfg, map.content_hash(), reg.content_hash, mod_hashes, 60);
        rec.record_checkpoint(world.checksums());
        for t in 0_u64..5 {
            let _ = world.step_with_hooks(&[], Some(&mut sink));
            rec.record_tick(Tick(t), &[], Some(world.checksums()));
        }
        let replay = rec.finish(world.checksums());
        let rwr_path = tmp.join("mod018.rwr");
        replay.save_to_path(&rwr_path).expect("save rwr");

        // 1. Missing mods_dir on a modded replay MUST return ModRegistryMismatch (never silent bypass).
        assert!(
            matches!(
                verify_replay_file_with_assets_dir(&rwr_path, None, None),
                Err(NetError::ModRegistryMismatch { .. })
            ),
            "verify_replay_file_with_assets_dir(None) must reject modded replays"
        );

        // 2. With mods_dir provided, broken community script is isolated and replay verifies cleanly!
        let report = verify_replay_file_with_assets_dir(&rwr_path, None, Some(&tmp))
            .expect("verify replay with isolated broken community script");
        assert!(report.passed, "expected replay pass: {report:?}");
        assert_eq!(report.final_checksum, world.checksums());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end verification of embedded v1 hot-reload registries and tamper rejection"
    )]
    fn v1_embedded_hot_reload_registries_preserve_optional_turn_rates_and_reject_tamper() {
        use rw_types::{
            AbilityProto, ModManifestMeta, REGISTRY_SCHEMA_VERSION, UnitProto, UnitTraitsProto,
            WeaponProto,
        };

        let default_visual = default_cyberpunk_registry().units[0].visual.clone();
        let make_reg =
            |mod_hash: [u8; 32], turn_rates: &[Option<f32>], hp_bump: i32| -> BakedRegistry {
                let mut units = Vec::new();
                for (idx, &tr) in turn_rates.iter().enumerate() {
                    let id = UnitTypeId(u16::try_from(idx).expect("unit id"));
                    let traits = UnitTraitsProto {
                        turn_rate_deg_per_tick: tr,
                        ..UnitTraitsProto::default()
                    };
                    units.push(UnitProto {
                        id,
                        code_name: format!("core:unit_{idx}"),
                        display_name: format!("Unit {idx}"),
                        move_domain: MoveDomain::Land,
                        max_hp: 200 + hp_bump,
                        max_shield: 0,
                        cost_credits: 300,
                        build_time_ticks: 60,
                        move_speed: Fixed::from_int(3),
                        turn_rate_per_tick: 128,
                        radius: Fixed::from_ratio(1, 2),
                        sight_range: Fixed::from_int(8),
                        weapons: Vec::new(),
                        abilities: Vec::new(),
                        visual: default_visual.clone(),
                        traits,
                    });
                }
                BakedRegistry::bake(
                    vec![ModManifestMeta {
                        mod_id: String::from("core"),
                        version: String::from("0.1.0"),
                        content_hash: mod_hash,
                    }],
                    units,
                    Vec::<WeaponProto>::new(),
                    Vec::<AbilityProto>::new(),
                )
                .expect("bake synthetic registry")
            };

        for (label, r0_rates, r1_rates) in [
            ("all_none", [None, None].as_slice(), [None, None].as_slice()),
            (
                "mixed_none_some",
                [None, Some(3.0)].as_slice(),
                [Some(2.5), None].as_slice(),
            ),
            (
                "all_some",
                [Some(3.0), Some(1.5)].as_slice(),
                [Some(2.0), Some(4.0)].as_slice(),
            ),
        ] {
            let reg0 = make_reg([0x11; 32], r0_rates, 0);
            let reg1 = make_reg([0x22; 32], r1_rates, 50);

            let cfg = MatchConfig::default_skirmish(707, "v1_hot_reload_rates");
            let map = MapData::flat_industrial(64, 64)
                .with_name(cfg.map_id.clone())
                .with_biome(cfg.biome);
            let mut world = SimWorld::with_world(
                map.clone(),
                Arc::new(reg0.clone()),
                cfg.seed,
                2,
                cfg.clone(),
            );
            let mut rec = ReplayRecorder::new(
                cfg,
                map.content_hash(),
                reg0.content_hash,
                vec![(String::from("core"), [0x11; 32])],
                60,
            );
            rec.record_checkpoint(world.checksums());

            let spawn_cmd = ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: UnitTypeId(0),
                pos: Vec2Fx::from_ints(12, 12),
                count: 1,
            };
            let _ = world.step(&[spawn_cmd.to_sim_command()]);
            rec.record_tick(Tick::ZERO, &[spawn_cmd], Some(world.checksums()));

            assert!(
                rec.try_record_registry_transition(Tick(1), &reg0, &reg1)
                    .expect("record transition")
            );
            world.swap_registry(Arc::new(reg1.clone()));
            let _ = world.step(&[]);
            rec.record_tick(Tick(1), &[], Some(world.checksums()));
            let _ = world.step(&[]);
            rec.record_tick(Tick(2), &[], Some(world.checksums()));

            let replay = rec.snapshot_world(&world);
            let save = MatchSave::capture("v1_rates", &rec, &world);

            let decoded_replay = ReplayFile::from_bytes(&replay.to_bytes().expect("encode rwr"))
                .expect("decode rwr");
            assert_eq!(
                decoded_replay
                    .initial_registry
                    .as_ref()
                    .expect("initial")
                    .units
                    .iter()
                    .map(|u| u.traits.turn_rate_deg_per_tick)
                    .collect::<Vec<_>>(),
                r0_rates,
                "{label}: initial_registry turn rates"
            );
            assert_eq!(
                decoded_replay.registry_transitions[0]
                    .1
                    .units
                    .iter()
                    .map(|u| u.traits.turn_rate_deg_per_tick)
                    .collect::<Vec<_>>(),
                r1_rates,
                "{label}: transition registry turn rates"
            );
            let report = verify_replay_with_assets(&decoded_replay, Some(map.clone()), None)
                .expect("verify v1 replay");
            assert!(report.passed, "{label}: {report:?}");

            let decoded_save =
                MatchSave::from_bytes(&save.to_bytes().expect("encode rws")).expect("decode rws");
            let mut restored = decoded_save
                .restore_world(Some(map.clone()), None)
                .expect("restore v1 save");
            assert_eq!(restored.checksums(), world.checksums());
            let mut cont_rec = decoded_save
                .resume_recorder(&restored)
                .expect("resume v1 recorder");
            let _ = restored.step(&[]);
            cont_rec.record_tick(Tick(3), &[], Some(restored.checksums()));
            let cont_save = MatchSave::capture("cont_v1", &cont_rec, &restored);
            let cont_restored = MatchSave::from_bytes(&cont_save.to_bytes().expect("enc"))
                .expect("dec")
                .restore_world(Some(map.clone()), None)
                .expect("restore cont");
            assert_eq!(cont_restored.checksums(), restored.checksums());

            // Tampering embedded registry content_hash or schema_version must be rejected.
            let mut bad_hash = decoded_replay.clone();
            bad_hash.registry_transitions[0].1.content_hash[0] ^= 0xFF;
            assert!(bad_hash.to_bytes().is_err());

            let mut bad_schema = decoded_replay.clone();
            bad_schema.registry_transitions[0].1.schema_version = REGISTRY_SCHEMA_VERSION + 1;
            assert!(bad_schema.to_bytes().is_err());
        }
    }
}
