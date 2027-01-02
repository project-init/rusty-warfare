//! Packed generational arenas for deterministic, cache-friendly simulation entities.
//!
//! Each arena pairs a sparse generational slot table (for `O(1)` safe handle lookup
//! and ABA-proof reuse) with a contiguous dense `Vec<T>` (for linear cache-friendly
//! iteration over thousands of active units, projectiles, and wrecks with zero gaps).

pub use rw_types::WreckId;
use rw_types::{ProjectileId, UnitId};

/// Trait unifying generational handle types stored in [`PackedArena`].
pub trait ArenaKey: Copy + Eq + Ord {
    /// Constructs a handle from `(index, generation)`.
    fn from_parts(index: u32, generation: u32) -> Self;
    /// Returns the sparse slot index.
    fn index(self) -> u32;
    /// Returns the generation counter.
    fn generation(self) -> u32;
}

impl ArenaKey for UnitId {
    fn from_parts(index: u32, generation: u32) -> Self {
        Self::new(index, generation)
    }

    fn index(self) -> u32 {
        self.index
    }

    fn generation(self) -> u32 {
        self.generation
    }
}

impl ArenaKey for ProjectileId {
    fn from_parts(index: u32, generation: u32) -> Self {
        Self::new(index, generation)
    }

    fn index(self) -> u32 {
        self.index
    }

    fn generation(self) -> u32 {
        self.generation
    }
}

impl ArenaKey for WreckId {
    fn from_parts(index: u32, generation: u32) -> Self {
        Self::new(index, generation)
    }

    fn index(self) -> u32 {
        self.index
    }

    fn generation(self) -> u32 {
        self.generation
    }
}

#[derive(Copy, Clone, Debug, serde::Serialize, serde::Deserialize)]
struct SlotEntry {
    generation: u32,
    dense_index: Option<u32>,
}

/// Deterministic packed generational arena with `O(1)` insert, remove, and lookup.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PackedArena<K: ArenaKey, T> {
    slots: Vec<SlotEntry>,
    free_slots: Vec<u32>,
    dense: Vec<T>,
    dense_keys: Vec<K>,
}

impl<K: ArenaKey, T> Default for PackedArena<K, T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: ArenaKey, T> PackedArena<K, T> {
    /// Creates an empty arena.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_slots: Vec::new(),
            dense: Vec::new(),
            dense_keys: Vec::new(),
        }
    }

    /// Creates an empty arena pre-sized for `capacity` live entities.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            free_slots: Vec::new(),
            dense: Vec::with_capacity(capacity),
            dense_keys: Vec::with_capacity(capacity),
        }
    }

    /// The next handle depends on generations in empty slots and the order of reuse.
    pub(crate) fn hash_allocator(&self, hash: &mut blake3::Hasher) {
        hash.update(&(self.slots.len() as u64).to_le_bytes());
        for slot in &self.slots {
            hash.update(&slot.generation.to_le_bytes());
        }
        hash.update(&(self.free_slots.len() as u64).to_le_bytes());
        for index in &self.free_slots {
            hash.update(&index.to_le_bytes());
        }
    }

    /// Returns a read-only `(slot_generations, free_slots)` snapshot of the arena's handle
    /// allocator state without mutating the arena.
    #[must_use]
    pub fn allocator_snapshot(&self) -> (Vec<u32>, Vec<u32>) {
        (
            self.slots.iter().map(|s| s.generation).collect(),
            self.free_slots.clone(),
        )
    }

    /// Number of currently live entities.
    #[must_use]
    pub fn len(&self) -> usize {
        self.dense.len()
    }

    /// Returns `true` if there are no live entities.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dense.is_empty()
    }

    /// Inserts a value constructed from its assigned generational handle.
    ///
    /// Returns `None` only if the arena has reached `u32::MAX` slots.
    pub fn insert_with(&mut self, build: impl FnOnce(K) -> T) -> Option<K> {
        let dense_idx = u32::try_from(self.dense.len()).ok()?;
        let (slot_idx, generation) = if let Some(reused_idx) = self.free_slots.pop() {
            let slot = self.slots.get_mut(reused_idx as usize)?;
            slot.dense_index = Some(dense_idx);
            (reused_idx, slot.generation)
        } else {
            let new_idx = u32::try_from(self.slots.len()).ok()?;
            self.slots.push(SlotEntry {
                generation: 1,
                dense_index: Some(dense_idx),
            });
            (new_idx, 1)
        };
        let key = K::from_parts(slot_idx, generation);
        let value = build(key);
        self.dense.push(value);
        self.dense_keys.push(key);
        Some(key)
    }

    /// Inserts `value` and returns its generational handle.
    pub fn insert(&mut self, value: T) -> Option<K> {
        self.insert_with(|_| value)
    }

    /// Returns the dense array index for a live handle, if valid.
    #[must_use]
    pub fn dense_index_of(&self, key: K) -> Option<usize> {
        let slot = self.slots.get(key.index() as usize)?;
        if slot.generation != key.generation() {
            return None;
        }
        slot.dense_index.map(|i| i as usize)
    }

    /// Returns `true` if `key` references a currently live entity.
    #[must_use]
    pub fn contains(&self, key: K) -> bool {
        self.dense_index_of(key).is_some()
    }

    /// Looks up a live entity by handle in `O(1)`.
    #[must_use]
    pub fn get(&self, key: K) -> Option<&T> {
        let idx = self.dense_index_of(key)?;
        self.dense.get(idx)
    }

    /// Looks up a mutable reference to a live entity by handle in `O(1)`.
    #[must_use]
    pub fn get_mut(&mut self, key: K) -> Option<&mut T> {
        let idx = self.dense_index_of(key)?;
        self.dense.get_mut(idx)
    }

    /// Removes the entity referenced by `key` via deterministic `O(1)` swap-remove.
    pub fn remove(&mut self, key: K) -> Option<T> {
        let dense_idx = self.dense_index_of(key)?;
        let slot = self.slots.get_mut(key.index() as usize)?;
        slot.dense_index = None;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free_slots.push(key.index());

        let removed = self.dense.swap_remove(dense_idx);
        let _ = self.dense_keys.swap_remove(dense_idx);

        if let Some(&moved_key) = self.dense_keys.get(dense_idx)
            && let Some(moved_slot) = self.slots.get_mut(moved_key.index() as usize)
            && let Ok(new_dense) = u32::try_from(dense_idx)
        {
            moved_slot.dense_index = Some(new_dense);
        }

        Some(removed)
    }

    /// Contiguous slice of all live entities.
    #[must_use]
    pub fn dense_slice(&self) -> &[T] {
        &self.dense
    }

    /// Contiguous mutable slice of all live entities.
    #[must_use]
    pub fn dense_slice_mut(&mut self) -> &mut [T] {
        &mut self.dense
    }

    /// Contiguous slice of generational keys parallel to [`Self::dense_slice`].
    #[must_use]
    pub fn dense_keys(&self) -> &[K] {
        &self.dense_keys
    }

    /// Iterates `(key, &value)` in deterministic packed order.
    pub fn iter(&self) -> impl Iterator<Item = (K, &T)> {
        self.dense_keys.iter().copied().zip(self.dense.iter())
    }

    /// Iterates `(key, &mut value)` in deterministic packed order.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (K, &mut T)> {
        self.dense_keys.iter().copied().zip(self.dense.iter_mut())
    }

    /// Direct indexed lookup into the dense array.
    #[must_use]
    pub fn get_dense(&self, dense_idx: usize) -> Option<&T> {
        self.dense.get(dense_idx)
    }

    /// Direct mutable indexed lookup into the dense array.
    #[must_use]
    pub fn get_dense_mut(&mut self, dense_idx: usize) -> Option<&mut T> {
        self.dense.get_mut(dense_idx)
    }

    /// Clears all live entities while preserving allocated capacity.
    pub fn clear(&mut self) {
        self.slots.clear();
        self.free_slots.clear();
        self.dense.clear();
        self.dense_keys.clear();
    }
}

/// Packed generational arena storing active simulation units.
pub type UnitArena<T> = PackedArena<UnitId, T>;

/// Packed generational arena storing active simulation projectiles.
pub type ProjectileArena<T> = PackedArena<ProjectileId, T>;

/// Packed generational arena storing reclaimable battle wreckage.
pub type WreckArena<T> = PackedArena<WreckId, T>;
