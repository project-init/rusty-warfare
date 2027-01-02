//! Shared Luau VM sandbox hardening, instruction kill-switch, memory cap,
//! and deterministic sorted table iteration.

use core::cmp::Ordering;
use core::fmt;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};

use mlua::{Function, Lua, MultiValue, Table, Value, VmState};

use crate::error::ModError;

/// Default hard memory cap per sandboxed Luau VM (`16 MiB`).
pub const DEFAULT_MAX_MEMORY_BYTES: usize = 16 * 1024 * 1024;

/// Default hard VM interrupt/instruction budget per hook or patch invocation (`50,000`).
pub const DEFAULT_INSTRUCTION_LIMIT: u64 = 50_000;

/// Globals stripped from every sandboxed Luau VM to enforce security and lockstep determinism.
pub const STRIPPED_GLOBALS: &[&str] = &[
    "os",
    "io",
    "debug",
    "package",
    "dofile",
    "loadfile",
    "collectgarbage",
    "gcinfo",
    "tick",
    "clock",
    "require",
    "load",
    "loadstring",
    "newproxy",
    "pairs",
    "next",
    "getfenv",
    "setfenv",
];

/// Standard library table members stripped from every sandboxed Luau VM.
pub const STRIPPED_STDLIB_MEMBERS: &[&str] = &[
    "math.random",
    "math.randomseed",
    "table.foreach",
    "table.foreachi",
];

/// Reserved internal helper injected around generic `for ... in ... do` expressions to
/// block non-deterministic generalized table iteration (`for k, v in tbl do`).
const GUARD_ITER_IDENT: &str = "__rw_guard_iter";

/// Maximum total nodes visited across a single `rw.sorted_pairs` or bounded table sort call.
pub(crate) const MAX_SORT_TOTAL_NODES: usize = 65_536;

/// Maximum uncached string/buffer bytes hashed across a single `rw.sorted_pairs` call (`16 MiB`).
pub(crate) const MAX_SORT_TOTAL_BYTES: usize = 16 * 1024 * 1024;

/// Maximum total nodes visited during `mod_state_hash` to guarantee `O(N)` bounded work.
pub(crate) const MAX_STATE_HASH_NODES: usize = 250_000;

/// Maximum uncached string/buffer bytes hashed during `mod_state_hash` (`16 MiB`).
pub(crate) const MAX_STATE_HASH_BYTES: usize = 16 * 1024 * 1024;

/// Maximum recursion depth for deep canonical tie-breaking on colliding non-primitive table keys.
const MAX_TIEBREAK_DEPTH: usize = 32;

/// Minimum string/buffer byte length cached by pointer in [`DigestCtx`].
const DIGEST_CACHE_MIN_BYTES: usize = 64;

/// Configuration for a sandboxed deterministic Luau VM.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LuauRuntimeConfig {
    /// Hard memory allocation limit enforced via `Lua::set_memory_limit` (default `16 MiB`).
    pub max_memory_bytes: usize,
    /// Hard per-invocation instruction/interrupt budget enforced via `Lua::set_interrupt` (default `50_000`).
    pub instruction_limit: u64,
    /// Deterministic match RNG seed feeding `ChaCha8Rng`.
    pub seed: u64,
}

impl Default for LuauRuntimeConfig {
    fn default() -> Self {
        Self {
            max_memory_bytes: DEFAULT_MAX_MEMORY_BYTES,
            instruction_limit: DEFAULT_INSTRUCTION_LIMIT,
            seed: 0,
        }
    }
}

/// Marker error returned from Luau's interrupt callback when the budget is exceeded.
#[derive(Debug)]
struct InstructionLimitMarker;

impl fmt::Display for InstructionLimitMarker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("instruction limit exceeded")
    }
}

impl std::error::Error for InstructionLimitMarker {}

/// Shared atomic guard controlling the Luau `set_interrupt` kill-switch.
#[derive(Clone, Debug)]
pub(crate) struct InterruptGuard {
    counter: Arc<AtomicU64>,
    limit: Arc<AtomicU64>,
    tripped: Arc<AtomicBool>,
}

impl InterruptGuard {
    pub(crate) fn new() -> Self {
        Self {
            counter: Arc::new(AtomicU64::new(0)),
            limit: Arc::new(AtomicU64::new(0)),
            tripped: Arc::new(AtomicBool::new(false)),
        }
    }

    pub(crate) fn arm(&self, budget: u64) {
        self.counter.store(0, AtomicOrdering::Relaxed);
        self.tripped.store(false, AtomicOrdering::Relaxed);
        self.limit.store(budget, AtomicOrdering::Relaxed);
    }

    pub(crate) fn disarm(&self) {
        self.limit.store(0, AtomicOrdering::Relaxed);
    }

    pub(crate) fn is_tripped(&self) -> bool {
        self.tripped.load(AtomicOrdering::Relaxed)
    }

    pub(crate) fn install_on(&self, lua: &Lua) {
        let counter = Arc::clone(&self.counter);
        let limit = Arc::clone(&self.limit);
        let tripped = Arc::clone(&self.tripped);
        lua.set_interrupt(move |_lua| {
            let max = limit.load(AtomicOrdering::Relaxed);
            if max == 0 {
                return Ok(VmState::Continue);
            }
            if tripped.load(AtomicOrdering::Relaxed) {
                return Err(mlua::Error::external(InstructionLimitMarker));
            }
            let current = counter
                .fetch_add(1, AtomicOrdering::Relaxed)
                .saturating_add(1);
            if current > max {
                tripped.store(true, AtomicOrdering::Relaxed);
                return Err(mlua::Error::external(InstructionLimitMarker));
            }
            Ok(VmState::Continue)
        });
    }
}

/// Constructs a hardened, sandboxed Luau VM with all unsafe/non-deterministic globals stripped,
/// `sandbox(true)` enabled, `set_interrupt` kill-switch installed, and `set_memory_limit` enforced.
///
/// Returns `(lua, guard, base_globals, extra)` where `base_globals` is the frozen stdlib global table.
pub(crate) fn create_sandboxed_lua<T>(
    config: LuauRuntimeConfig,
    initialize: impl FnOnce(&Lua) -> mlua::Result<T>,
) -> Result<(Lua, InterruptGuard, Table, T), ModError> {
    let lua = Lua::new();

    // Capture base globals and strip all unsafe/non-deterministic entries BEFORE `sandbox(true)`.
    let base_globals = lua.globals();
    for &name in STRIPPED_GLOBALS {
        base_globals
            .set(name, Value::Nil)
            .map_err(|err| translate_lua_error("vm_init", &lua, None, config, &err))?;
    }
    // Strip non-deterministic library members and replace `tostring` / `string.format`
    // BEFORE freezing stdlib via `sandbox(true)`.
    harden_stdlib_tables(&lua, &base_globals, config)?;
    install_iter_guard(&lua, &base_globals, config)?;
    let extra =
        initialize(&lua).map_err(|err| translate_lua_error("vm_init", &lua, None, config, &err))?;

    // Activate Luau's native sandbox (marks stdlib tables + `base_globals` read-only).
    lua.sandbox(true)
        .map_err(|err| translate_lua_error("vm_init", &lua, None, config, &err))?;

    // Freeze the default thread globals table too so nothing can mutate shared thread state.
    lua.globals().set_readonly(true);

    // Install hard instruction kill-switch.
    let guard = InterruptGuard::new();
    guard.install_on(&lua);

    // Enforce hard memory allocation cap.
    lua.set_memory_limit(config.max_memory_bytes)
        .map_err(|err| translate_lua_error("vm_init", &lua, Some(&guard), config, &err))?;

    Ok((lua, guard, base_globals, extra))
}

/// Builds a frozen read-only global table combining hardened stdlib globals and extra host
/// namespaces (e.g. `rw`, `data`), with `_G` pointing to the frozen table itself.
pub(crate) fn build_protected_globals(
    lua: &Lua,
    base_globals: &Table,
    extra: &[(&str, Value)],
) -> mlua::Result<Table> {
    let protected = lua.create_table()?;
    for pair in base_globals.pairs::<Value, Value>() {
        let (k, v) = pair?;
        protected.raw_set(k, v)?;
    }
    for (name, val) in extra {
        protected.raw_set(*name, val.clone())?;
    }
    protected.raw_set("_G", protected.clone())?;
    protected.set_readonly(true);
    Ok(protected)
}

/// Creates an isolated per-mod/per-script global environment backed by `protected_globals`.
///
/// Returns `(env, mod_locals)`:
/// - `env` is set as the script's Luau environment. Reads resolve `mod_locals` first, then frozen
///   `protected_globals` in pure C.
/// - Writes to any protected, stdlib, or stripped global (`rw`, `tostring`, `ipairs`, `string`,
///   `__rw_guard_iter`, `_G`, `pairs`, `getfenv`, `setfenv`, etc.) throw a deterministic error.
/// - Writes to custom mod-private globals are stored directly in `mod_locals` (isolated per mod
///   and hashed deterministically by `LuauRuntime::mod_state_hash`).
pub(crate) fn create_isolated_env(
    lua: &Lua,
    protected_globals: &Table,
) -> mlua::Result<(Table, Table)> {
    let mod_locals = lua.create_table()?;
    let locals_mt = lua.create_table()?;
    locals_mt.raw_set("__index", protected_globals.clone())?;
    locals_mt.raw_set("__metatable", "locked")?;
    locals_mt.set_readonly(true);
    mod_locals.set_metatable(Some(locals_mt))?;

    let env = lua.create_table()?;
    let env_mt = lua.create_table()?;
    env_mt.raw_set("__index", mod_locals.clone())?;

    let protected_check = protected_globals.clone();
    let locals_write = mod_locals.clone();
    let newindex_fn = lua.create_function(
        move |_lua, (_tbl, key, val): (Table, Value, Value)| -> mlua::Result<()> {
            if is_protected_global_key(&protected_check, &key) {
                let name = match &key {
                    Value::String(s) => s
                        .to_str()
                        .map_or_else(|_| String::from("<invalid-utf8>"), |text| text.to_owned()),
                    other => other.type_name().to_owned(),
                };
                return Err(mlua::Error::runtime(format!(
                    "cannot overwrite protected sandbox global '{name}'"
                )));
            }
            locals_write.raw_set(key, val)?;
            Ok(())
        },
    )?;

    env_mt.raw_set("__newindex", newindex_fn)?;
    env_mt.raw_set("__metatable", "locked")?;
    env_mt.set_readonly(true);
    env.set_metatable(Some(env_mt))?;
    Ok((env, mod_locals))
}

fn is_protected_global_key(protected_globals: &Table, key: &Value) -> bool {
    if let Ok(existing) = protected_globals.raw_get::<Value>(key.clone())
        && !existing.is_nil()
    {
        return true;
    }
    if let Value::String(s) = key {
        let bytes = s.as_bytes();
        if matches!(
            &*bytes,
            b"__rw_guard_iter" | b"_G" | b"_ENV" | b"rw" | b"data"
        ) {
            return true;
        }
        if STRIPPED_GLOBALS
            .iter()
            .any(|&name| name.as_bytes() == &*bytes)
        {
            return true;
        }
    }
    false
}

fn harden_stdlib_tables(
    lua: &Lua,
    globals: &Table,
    config: LuauRuntimeConfig,
) -> Result<(), ModError> {
    if let Ok(math_tbl) = globals.get::<Table>("math") {
        math_tbl
            .set("random", Value::Nil)
            .map_err(|err| translate_lua_error("vm_init", lua, None, config, &err))?;
        math_tbl
            .set("randomseed", Value::Nil)
            .map_err(|err| translate_lua_error("vm_init", lua, None, config, &err))?;
    }
    if let Ok(table_tbl) = globals.get::<Table>("table") {
        table_tbl
            .set("foreach", Value::Nil)
            .map_err(|err| translate_lua_error("vm_init", lua, None, config, &err))?;
        table_tbl
            .set("foreachi", Value::Nil)
            .map_err(|err| translate_lua_error("vm_init", lua, None, config, &err))?;
    }
    if let Ok(orig_tostring) = globals.get::<Function>("tostring") {
        let tostring_for_global = orig_tostring.clone();
        let safe_tostring = lua
            .create_function(move |_lua, val: Value| -> mlua::Result<String> {
                safe_tostring_value(&tostring_for_global, val)
            })
            .map_err(|err| translate_lua_error("vm_init", lua, None, config, &err))?;
        globals
            .set("tostring", safe_tostring)
            .map_err(|err| translate_lua_error("vm_init", lua, None, config, &err))?;
        install_safe_string_format(lua, globals, orig_tostring, config)?;
    }
    Ok(())
}

fn install_safe_string_format(
    lua: &Lua,
    globals: &Table,
    orig_tostring: Function,
    config: LuauRuntimeConfig,
) -> Result<(), ModError> {
    let Ok(string_tbl) = globals.get::<Table>("string") else {
        return Ok(());
    };
    let Ok(orig_format) = string_tbl.get::<Function>("format") else {
        return Ok(());
    };
    let safe_format = lua
        .create_function(
            move |lua, args: MultiValue| -> mlua::Result<mlua::LuaString> {
                let mut iter = args.into_iter();
                let Some(fmt_val) = iter.next() else {
                    return Err(mlua::Error::runtime(
                        "bad argument #1 to 'format' (string expected, got no value)",
                    ));
                };
                if !matches!(
                    fmt_val,
                    Value::String(_) | Value::Integer(_) | Value::Number(_)
                ) {
                    return Err(mlua::Error::runtime(format!(
                        "bad argument #1 to 'format' (string expected, got {})",
                        fmt_val.type_name()
                    )));
                }
                let mut sanitized = MultiValue::new();
                sanitized.push_back(fmt_val);
                for arg in iter {
                    match &arg {
                        Value::Nil
                        | Value::Boolean(_)
                        | Value::Integer(_)
                        | Value::Number(_)
                        | Value::String(_) => sanitized.push_back(arg),
                        _ => {
                            let text = safe_tostring_value(&orig_tostring, arg)?;
                            sanitized.push_back(Value::String(lua.create_string(text)?));
                        }
                    }
                }
                orig_format.call::<mlua::LuaString>(sanitized)
            },
        )
        .map_err(|err| translate_lua_error("vm_init", lua, None, config, &err))?;
    string_tbl
        .set("format", safe_format)
        .map_err(|err| translate_lua_error("vm_init", lua, None, config, &err))
}

fn install_iter_guard(
    lua: &Lua,
    globals: &Table,
    config: LuauRuntimeConfig,
) -> Result<(), ModError> {
    let guard_iter = lua
        .create_function(|_lua, args: MultiValue| -> mlua::Result<MultiValue> {
            let first = args.front().cloned().unwrap_or(Value::Nil);
            match first {
                Value::Function(_) => Ok(args),
                Value::Table(ref tbl) => validate_table_iterator(tbl, args),
                _ => Err(mlua::Error::runtime(
                    "non-function iterator is forbidden in deterministic sandbox; use rw.sorted_pairs(tbl) or ipairs(tbl)",
                )),
            }
        })
        .map_err(|err| translate_lua_error("vm_init", lua, None, config, &err))?;
    globals
        .set(GUARD_ITER_IDENT, guard_iter)
        .map_err(|err| translate_lua_error("vm_init", lua, None, config, &err))
}

fn validate_table_iterator(tbl: &Table, args: MultiValue) -> mlua::Result<MultiValue> {
    if let Some(mt) = tbl.metatable() {
        if let Ok(Value::Function(iter_fn)) = mt.raw_get::<Value>("__iter") {
            let res: MultiValue = iter_fn.call(tbl.clone())?;
            if matches!(res.front(), Some(Value::Function(_))) {
                return Ok(res);
            }
            return Err(mlua::Error::runtime(
                "__iter metamethod must return an iterator function in deterministic sandbox",
            ));
        }
        if let Ok(call_mm) = mt.raw_get::<Value>("__call")
            && !call_mm.is_nil()
        {
            return Ok(args);
        }
    }
    Err(mlua::Error::runtime(
        "generalized table iteration ('for ... in tbl') is forbidden in deterministic sandbox; use rw.sorted_pairs(tbl) or ipairs(tbl)",
    ))
}

fn safe_tostring_value(orig_tostring: &Function, val: Value) -> mlua::Result<String> {
    match &val {
        Value::Nil
        | Value::Boolean(_)
        | Value::Integer(_)
        | Value::Number(_)
        | Value::String(_) => orig_tostring.call::<String>(val),
        Value::Vector(v) => {
            let norm = |f: f32| if f == 0.0 { 0.0_f32 } else { f };
            Ok(format!("{}, {}, {}", norm(v.x()), norm(v.y()), norm(v.z())))
        }
        Value::Table(tbl) => {
            if let Some(mt) = tbl.metatable() {
                let mm = mt.raw_get::<Value>("__tostring")?;
                match mm {
                    Value::Nil => {}
                    Value::Function(meta_fn) => return meta_fn.call::<String>(val),
                    _ => {
                        return Err(mlua::Error::runtime(
                            "__tostring metamethod must be a function",
                        ));
                    }
                }
            }
            Ok(String::from("table"))
        }
        other => Ok(other.type_name().to_owned()),
    }
}

/// Walks `protected_globals` in deterministic sorted key order (skipping `_G` and mutable
/// `rw.state`) and indexes every immutable stdlib / host C function pointer to its canonical
/// dot-path name (e.g. `"math.sin"`, `"rw.rng_next_u32"`, `"string.format"`).
///
/// Used by `LuauRuntime::mod_state_hash` to hash C-function references deterministically across
/// machines without ever feeding raw heap addresses into BLAKE3.
pub(crate) fn collect_canonical_cfunc_names(
    protected_globals: &Table,
) -> mlua::Result<BTreeMap<usize, String>> {
    let mut names: BTreeMap<usize, String> = BTreeMap::new();
    let mut visited_tables: BTreeSet<usize> = BTreeSet::new();
    let mut queue: VecDeque<(String, Table)> = VecDeque::new();

    visited_tables.insert(protected_globals.to_pointer() as usize);
    queue.push_back((String::new(), protected_globals.clone()));

    while let Some((prefix, tbl)) = queue.pop_front() {
        // Sort owned names so the VM need only keep one value on its reference stack.
        let mut keys = Vec::new();
        for pair in tbl.pairs::<Value, Value>() {
            if let (Value::String(key), _) = pair? {
                keys.push(key.to_str()?.to_owned());
            }
        }
        keys.sort_unstable();

        for key_str in keys {
            if prefix.is_empty() && key_str == "_G" {
                continue;
            }
            if prefix == "rw" && key_str == "state" {
                continue;
            }
            let val = tbl.raw_get::<Value>(key_str.as_str())?;
            let path = if prefix.is_empty() {
                key_str
            } else {
                format!("{prefix}.{key_str}")
            };
            match val {
                Value::Function(f) if f.info().what == "C" => {
                    names.entry(f.to_pointer() as usize).or_insert(path);
                }
                Value::Table(sub) if visited_tables.insert(sub.to_pointer() as usize) => {
                    queue.push_back((path, sub));
                }
                _ => {}
            }
        }
    }

    Ok(names)
}

/// Shared deterministic hashing budget and pointer-memoized content digest cache for
/// large Luau `string` and `buffer` values.
///
/// Guarantees:
/// - **Zero `Buffer::to_vec()` host heap copies** (streams in 16 KiB stack chunks).
/// - **Linear `O(unique_bytes)` time** even when one 8 MiB buffer/string is referenced 10,000 times.
/// - **Strictly pointer-free hash output**: every encounter feeds `(len, blake3_content_digest)`
///   identically regardless of whether the value was cached or freshly scanned.
pub(crate) struct DigestCtx<'a> {
    getters: Option<&'a Table>,
    strings: BTreeMap<usize, (usize, [u8; 32])>,
    buffers: BTreeMap<usize, (usize, [u8; 32])>,
    cfunc_names: Option<&'a BTreeMap<usize, String>>,
    nodes_used: usize,
    max_nodes: usize,
    bytes_used: usize,
    max_bytes: usize,
    budget_exceeded: bool,
}

impl<'a> DigestCtx<'a> {
    pub(crate) fn new(max_nodes: usize, max_bytes: usize) -> Self {
        Self::with_cfunc_names(max_nodes, max_bytes, None)
    }

    pub(crate) fn with_cfunc_names(
        max_nodes: usize,
        max_bytes: usize,
        cfunc_names: Option<&'a BTreeMap<usize, String>>,
    ) -> Self {
        Self {
            getters: None,
            strings: BTreeMap::new(),
            buffers: BTreeMap::new(),
            cfunc_names,
            nodes_used: 0,
            max_nodes,
            bytes_used: 0,
            max_bytes,
            budget_exceeded: false,
        }
    }

    fn cfunc_name(&self, ptr: usize) -> Option<&str> {
        self.cfunc_names
            .and_then(|map| map.get(&ptr))
            .map(String::as_str)
    }

    const fn charge_node(&mut self) -> bool {
        self.nodes_used = self.nodes_used.saturating_add(1);
        if self.nodes_used > self.max_nodes {
            self.budget_exceeded = true;
            return false;
        }
        true
    }

    const fn charge_bytes(&mut self, bytes: usize) -> bool {
        let next = self.bytes_used.saturating_add(bytes);
        if next > self.max_bytes {
            self.budget_exceeded = true;
            return false;
        }
        self.bytes_used = next;
        true
    }

    fn hash_string(&mut self, s: &mlua::LuaString) -> Option<(usize, [u8; 32])> {
        let ptr = s.to_pointer() as usize;
        if let Some(&cached) = self.strings.get(&ptr) {
            return Some(cached);
        }
        let bytes = s.as_bytes();
        let len = bytes.len();
        if !self.charge_bytes(len) {
            return None;
        }
        let digest = *blake3::hash(&bytes).as_bytes();
        if len >= DIGEST_CACHE_MIN_BYTES {
            self.strings.insert(ptr, (len, digest));
        }
        Some((len, digest))
    }

    fn hash_buffer(&mut self, ptr: usize, b: &mlua::Buffer) -> Option<(usize, [u8; 32])> {
        if let Some(&cached) = self.buffers.get(&ptr) {
            return Some(cached);
        }
        let len = b.len();
        if !self.charge_bytes(len) {
            return None;
        }
        let mut h = blake3::Hasher::new();
        let mut reader = b.clone().cursor();
        let mut chunk = [0_u8; 16 * 1024];
        let mut remaining = len;
        while remaining > 0 {
            let to_read = remaining.min(chunk.len());
            match std::io::Read::read(&mut reader, &mut chunk[..to_read]) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    h.update(&chunk[..n]);
                    remaining = remaining.saturating_sub(n);
                }
            }
        }
        let digest = *h.finalize().as_bytes();
        let entry = (len, digest);
        if len >= DIGEST_CACHE_MIN_BYTES {
            self.buffers.insert(ptr, entry);
        }
        Some(entry)
    }
}

/// Canonical total-order sort key for Luau table keys, guaranteeing deterministic iteration
/// and canonical BLAKE3 state hashing across platforms and runs.
#[derive(Clone)]
pub(crate) enum CanonicalKey {
    Nil,
    Bool(bool),
    Number(u64),
    String(mlua::LuaString),
    Vector([u32; 3]),
    Buffer(usize, [u8; 32]),
    /// Deterministic pointer-free type tag for non-primitive keys (never embeds raw heap addresses).
    Other(&'static str),
}

impl CanonicalKey {
    pub(crate) fn from_value_cached(value: &Value, ctx: &mut DigestCtx<'_>) -> Self {
        match value {
            Value::Nil => Self::Nil,
            Value::Boolean(b) => Self::Bool(*b),
            Value::Integer(i) => {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "Luau numbers are IEEE-754 f64; integer keys canonicalized consistently"
                )]
                let n = *i as f64;
                Self::Number(canonical_f64_order_bits(n))
            }
            Value::Number(n) => Self::Number(canonical_f64_order_bits(*n)),
            Value::String(s) => Self::String(s.clone()),
            Value::Vector(v) => Self::Vector([
                canonical_f32_order_bits(v.x()),
                canonical_f32_order_bits(v.y()),
                canonical_f32_order_bits(v.z()),
            ]),
            Value::Buffer(b) => {
                let ptr = value.to_pointer() as usize;
                let (len, digest) = ctx
                    .hash_buffer(ptr, b)
                    .unwrap_or_else(|| (b.len(), [0xFF; 32]));
                Self::Buffer(len, digest)
            }
            other => Self::Other(other.type_name()),
        }
    }

    fn tag(&self) -> u8 {
        match self {
            Self::Nil => 0,
            Self::Bool(_) => 1,
            Self::Number(_) => 2,
            Self::String(_) => 3,
            Self::Vector(_) => 4,
            Self::Buffer(_, _) => 5,
            Self::Other(_) => 6,
        }
    }
}

impl PartialEq for CanonicalKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for CanonicalKey {}

impl PartialOrd for CanonicalKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CanonicalKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.tag()
            .cmp(&other.tag())
            .then_with(|| match (self, other) {
                (Self::Bool(a), Self::Bool(b)) => a.cmp(b),
                (Self::Number(a), Self::Number(b)) => a.cmp(b),
                (Self::String(a), Self::String(b)) => {
                    if a.to_pointer() == b.to_pointer() {
                        Ordering::Equal
                    } else {
                        a.as_bytes().cmp(&b.as_bytes())
                    }
                }
                (Self::Vector(a), Self::Vector(b)) => a.cmp(b),
                (Self::Buffer(la, da), Self::Buffer(lb, db)) => la.cmp(lb).then_with(|| da.cmp(db)),
                (Self::Other(a), Self::Other(b)) => a.cmp(b),
                _ => Ordering::Equal,
            })
    }
}

/// Maps `f64` to an order-preserving `u64` with `-0.0` normalized to `+0.0` and `NaN` last.
#[must_use]
pub(crate) fn canonical_f64_order_bits(value: f64) -> u64 {
    if value.is_nan() {
        return u64::MAX;
    }
    let normalized = if value == 0.0 { 0.0 } else { value };
    let bits = normalized.to_bits();
    if (bits >> 63) != 0 {
        !bits
    } else {
        bits ^ (1_u64 << 63)
    }
}

/// Maps `f32` to an order-preserving `u32` with `-0.0` normalized to `+0.0` and `NaN` last.
#[must_use]
pub(crate) fn canonical_f32_order_bits(value: f32) -> u32 {
    if value.is_nan() {
        return u32::MAX;
    }
    let normalized = if value == 0.0 { 0.0 } else { value };
    let bits = normalized.to_bits();
    if (bits >> 31) != 0 {
        !bits
    } else {
        bits ^ (1_u32 << 31)
    }
}

/// Canonicalizes `f64` IEEE-754 bits for BLAKE3 hashing (`-0.0 -> +0.0`, canonical quiet `NaN`).
#[must_use]
pub(crate) fn canonical_f64_hash_bits(value: f64) -> u64 {
    if value.is_nan() {
        0x7ff8_0000_0000_0000_u64
    } else if value == 0.0 {
        0.0_f64.to_bits()
    } else {
        value.to_bits()
    }
}

/// Canonicalizes `f32` IEEE-754 bits for BLAKE3 hashing (`-0.0 -> +0.0`, canonical quiet `NaN`).
#[must_use]
pub(crate) fn canonical_f32_hash_bits(value: f32) -> u32 {
    if value.is_nan() {
        0x7fc0_0000_u32
    } else if value == 0.0 {
        0.0_f32.to_bits()
    } else {
        value.to_bits()
    }
}

fn hash_function_info(f: &Function, hasher: &mut blake3::Hasher, ctx: &DigestCtx<'_>) {
    hasher.update(&[9_u8]);
    let info = f.info();
    if info.what == "C" {
        let ptr = f.to_pointer() as usize;
        if let Some(canonical_name) = ctx.cfunc_name(ptr) {
            hasher.update(&[1_u8]);
            hasher.update(&(canonical_name.len() as u64).to_le_bytes());
            hasher.update(canonical_name.as_bytes());
        } else {
            hasher.update(&[0_u8]);
            hasher.update(b"cfunc:unknown");
            if let Some(src) = info.source {
                hasher.update(&(src.len() as u64).to_le_bytes());
                hasher.update(src.as_bytes());
            }
            if let Some(name) = info.name {
                hasher.update(&(name.len() as u64).to_le_bytes());
                hasher.update(name.as_bytes());
            }
            hasher.update(&[info.num_upvalues, info.num_params, u8::from(info.is_vararg)]);
        }
        return;
    }
    hasher.update(&[2_u8]);
    if let Some(src) = info.source {
        hasher.update(&(src.len() as u64).to_le_bytes());
        hasher.update(src.as_bytes());
    }
    if let Some(name) = info.name {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
    }
    hasher.update(&info.line_defined.unwrap_or(0).to_le_bytes());
    hasher.update(&info.last_line_defined.unwrap_or(0).to_le_bytes());
    hasher.update(&[info.num_upvalues, info.num_params, u8::from(info.is_vararg)]);
    hasher.update(info.what.as_bytes());
}

fn push_sorted_table_for_digest(
    tbl: &Table,
    visited: &mut BTreeMap<usize, u32>,
    stack: &mut Vec<Value>,
    hasher: &mut blake3::Hasher,
    ctx: &mut DigestCtx<'_>,
    depth: usize,
    ancestors: &[usize],
) -> mlua::Result<()> {
    let ptr_id = tbl.to_pointer() as usize;
    if let Some(rel_idx) = ancestors.iter().rposition(|&a| a == ptr_id) {
        let rel_depth = u32::try_from(ancestors.len().saturating_sub(1 + rel_idx)).unwrap_or(0);
        hasher.update(&[0xFC_u8]);
        hasher.update(&rel_depth.to_le_bytes());
        return Ok(());
    }
    if let Some(&cid) = visited.get(&ptr_id) {
        hasher.update(&[5_u8]);
        hasher.update(&cid.to_le_bytes());
        return Ok(());
    }
    let cid = u32::try_from(visited.len()).unwrap_or(u32::MAX);
    visited.insert(ptr_id, cid);
    hasher.update(&[4_u8]);
    hasher.update(&cid.to_le_bytes());
    hasher.update(&[u8::from(tbl.is_readonly())]);
    let metatable = tbl.metatable();
    hasher.update(&[u8::from(metatable.is_some())]);

    let single_ancestor = [ptr_id];
    let mut owned_ancestors;
    let next_ancestors: &[usize] = if ancestors.is_empty() {
        &single_ancestor
    } else {
        owned_ancestors = Vec::with_capacity(ancestors.len().saturating_add(1));
        owned_ancestors.extend_from_slice(ancestors);
        owned_ancestors.push(ptr_id);
        &owned_ancestors
    };

    let entries =
        sorted_table_entries_with_ctx(tbl, ctx, false, None, depth, next_ancestors, Some(visited))?;
    hasher.update(&(entries.len() as u64).to_le_bytes());
    if let Some(mt) = metatable {
        stack.push(Value::Table(mt));
    }
    for (_, k, v) in entries.into_iter().rev() {
        stack.push(v);
        stack.push(k);
    }
    Ok(())
}

/// Computes a deterministic, pointer-free BLAKE3 digest for a single Luau value subgraph.
///
/// Shares `ctx`'s node/byte budgets and `string`/`buffer` content digest cache across the entire
/// operation, while keeping per-subgraph cycle/DAG IDs isolated from sibling tie-breaks.
fn canonical_value_digest_ctx(
    root: &Value,
    ctx: &mut DigestCtx<'_>,
    depth: usize,
    ancestors: &[usize],
) -> mlua::Result<[u8; 32]> {
    let mut hasher = blake3::Hasher::new();
    hash_lua_value_with_ctx(
        root.clone(),
        &mut hasher,
        ctx,
        &mut BTreeMap::new(),
        depth,
        ancestors,
    )?;
    Ok(*hasher.finalize().as_bytes())
}

fn hash_lua_value_with_ctx(
    root: Value,
    hasher: &mut blake3::Hasher,
    ctx: &mut DigestCtx<'_>,
    visited: &mut BTreeMap<usize, u32>,
    depth: usize,
    ancestors: &[usize],
) -> mlua::Result<()> {
    let mut stack: Vec<Value> = Vec::with_capacity(64);
    stack.push(root);

    while let Some(val) = stack.pop() {
        if !ctx.charge_node() {
            hasher.update(&[0xFF_u8]);
            break;
        }
        let val_ptr = val.to_pointer() as usize;
        match val {
            Value::Nil => {
                hasher.update(&[0_u8]);
            }
            Value::Boolean(b) => {
                hasher.update(&[1_u8, u8::from(b)]);
            }
            Value::Integer(i) => {
                hasher.update(&[2_u8]);
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "Luau numbers are IEEE-754 f64; normalize integer and float encodings identically"
                )]
                let bits = canonical_f64_hash_bits(i as f64);
                hasher.update(&bits.to_le_bytes());
            }
            Value::Number(n) => {
                hasher.update(&[2_u8]);
                hasher.update(&canonical_f64_hash_bits(n).to_le_bytes());
            }
            Value::String(s) => {
                let Some((len, digest)) = ctx.hash_string(&s) else {
                    hasher.update(&[0xFE_u8]);
                    break;
                };
                hasher.update(&[3_u8]);
                hasher.update(&(len as u64).to_le_bytes());
                hasher.update(&digest);
            }
            Value::Table(tbl) => {
                push_sorted_table_for_digest(
                    &tbl, visited, &mut stack, hasher, ctx, depth, ancestors,
                )?;
            }
            Value::Vector(v) => {
                hasher.update(&[7_u8]);
                hasher.update(&canonical_f32_hash_bits(v.x()).to_le_bytes());
                hasher.update(&canonical_f32_hash_bits(v.y()).to_le_bytes());
                hasher.update(&canonical_f32_hash_bits(v.z()).to_le_bytes());
            }
            Value::Buffer(b) => {
                let Some((len, digest)) = ctx.hash_buffer(val_ptr, &b) else {
                    hasher.update(&[0xFE_u8]);
                    break;
                };
                hasher.update(&[8_u8]);
                hasher.update(&(len as u64).to_le_bytes());
                hasher.update(&digest);
            }
            Value::Function(f) => {
                hash_function_info(&f, hasher, ctx);
                if let Some(getters) = ctx.getters {
                    if let Some(id) = visited.get(&val_ptr) {
                        hasher.update(&[5]);
                        hasher.update(&id.to_le_bytes());
                        continue;
                    }
                    visited.insert(val_ptr, u32::try_from(visited.len()).unwrap_or(u32::MAX));
                    if let Some(getter) = getters.raw_get::<Option<Function>>(&f)? {
                        let captures = getter.call::<MultiValue>(())?;
                        hasher.update(&(captures.len() as u64).to_le_bytes());
                        stack.extend(captures.into_iter().rev());
                    } else {
                        hasher.update(&0_u64.to_le_bytes());
                    }
                }
            }
            other => {
                hasher.update(&[6_u8]);
                hasher.update(other.type_name().as_bytes());
            }
        }
    }
    if ctx.budget_exceeded {
        return Err(mlua::Error::runtime("script state exceeds hash budget"));
    }
    Ok(())
}

/// Iteratively hashes `rw.state` and all per-mod mutable globals (`mod_locals` sorted by `mod_id`,
/// including C-function references resolved via deterministic canonical dot-paths) with:
/// - **Zero Rust recursion** on main traversal (immune to stack overflow on deep chains).
/// - **Bounded `O(V + E)` work and bounded raw bytes** via shared [`DigestCtx`] pointer-memoized
///   `string`/`buffer` content digests and streaming buffer hashing (zero `b.to_vec()` copies).
/// - **Table readonly flag & metatable hashing** (cycle-safe via `visited` + `stack`).
/// - **Deep recursive canonical tie-breaking** on nested non-primitive table keys.
pub(crate) fn hash_runtime_state_and_mod_envs(
    state_tbl: Table,
    getters: &Table,
    hooks: &[(usize, &str, Option<u64>, Function)],
    mod_locals: &[(&str, Table)],
    cfunc_names: &BTreeMap<usize, String>,
    hasher: &mut blake3::Hasher,
) -> mlua::Result<()> {
    let mut ctx = DigestCtx::with_cfunc_names(
        MAX_STATE_HASH_NODES,
        MAX_STATE_HASH_BYTES,
        Some(cfunc_names),
    );
    let mut visited: BTreeMap<usize, u32> = BTreeMap::new();

    ctx.getters = Some(getters);
    hash_lua_value_with_ctx(
        Value::Table(state_tbl),
        hasher,
        &mut ctx,
        &mut visited,
        0,
        &[],
    )?;

    for (mod_id, locals_tbl) in mod_locals {
        let locals_ptr = locals_tbl.to_pointer() as usize;
        let entries = sorted_table_entries_with_ctx(
            locals_tbl,
            &mut ctx,
            false,
            None,
            0,
            &[locals_ptr],
            Some(&visited),
        )?;
        if ctx.budget_exceeded {
            return Err(mlua::Error::runtime("script state exceeds hash budget"));
        }
        if entries.is_empty() {
            continue;
        }
        hasher.update(b"rw-mod-env-v1");
        hasher.update(&(mod_id.len() as u64).to_le_bytes());
        hasher.update(mod_id.as_bytes());
        hasher.update(&(entries.len() as u64).to_le_bytes());
        for (_, k, v) in entries {
            hash_lua_value_with_ctx(k, hasher, &mut ctx, &mut visited, 0, &[])?;
            hash_lua_value_with_ctx(v, hasher, &mut ctx, &mut visited, 0, &[])?;
        }
    }
    for (kind, owner, interval, callback) in hooks {
        hasher.update(b"rw-hook-v1");
        hasher.update(&(*kind as u64).to_le_bytes());
        hasher.update(&(owner.len() as u64).to_le_bytes());
        hasher.update(owner.as_bytes());
        hasher.update(&interval.unwrap_or(0).to_le_bytes());
        hash_lua_value_with_ctx(
            Value::Function(callback.clone()),
            hasher,
            &mut ctx,
            &mut visited,
            0,
            &[],
        )?;
    }
    Ok(())
}

struct TiedEntry {
    visited_rank: u32,
    key_digest: [u8; 32],
    val_key: CanonicalKey,
    val_digest: [u8; 32],
    entry: (CanonicalKey, Value, Value),
}

fn sorted_table_entries_with_ctx(
    table: &Table,
    ctx: &mut DigestCtx<'_>,
    strict_ties: bool,
    max_entries: Option<usize>,
    depth: usize,
    ancestors: &[usize],
    visited_ids: Option<&BTreeMap<usize, u32>>,
) -> mlua::Result<Vec<(CanonicalKey, Value, Value)>> {
    let mut entries = Vec::new();
    for pair in table.pairs::<Value, Value>() {
        if let Some(cap) = max_entries
            && entries.len() >= cap
        {
            return Err(mlua::Error::runtime(format!(
                "table entry count exceeded maximum cap ({cap})"
            )));
        }
        if !ctx.charge_node() {
            if strict_ties {
                return Err(mlua::Error::runtime(
                    "rw.sorted_pairs: deterministic traversal node budget exceeded",
                ));
            }
            break;
        }
        let (k, v) = pair?;
        let key = CanonicalKey::from_value_cached(&k, ctx);
        if strict_ties && ctx.budget_exceeded {
            return Err(mlua::Error::runtime(
                "rw.sorted_pairs: deterministic key hash byte budget exceeded",
            ));
        }
        entries.push((key, k, v));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut i = 0;
    while i < entries.len() {
        let mut j = i + 1;
        while j < entries.len() && entries[j].0 == entries[i].0 {
            j += 1;
        }
        if j - i > 1 {
            if depth >= MAX_TIEBREAK_DEPTH {
                if strict_ties {
                    return Err(mlua::Error::runtime(
                        "rw.sorted_pairs: nested non-primitive table keys exceed deterministic tie-break depth",
                    ));
                }
                i = j;
                continue;
            }
            let mut keyed: Vec<TiedEntry> = Vec::with_capacity(j - i);
            for entry in entries.drain(i..j) {
                let visited_rank = visited_ids
                    .and_then(|m| m.get(&(entry.1.to_pointer() as usize)).copied())
                    .unwrap_or(u32::MAX);
                let key_digest = canonical_value_digest_ctx(&entry.1, ctx, depth + 1, ancestors)?;
                let val_key = CanonicalKey::from_value_cached(&entry.2, ctx);
                let val_digest = canonical_value_digest_ctx(&entry.2, ctx, depth + 1, ancestors)?;
                if strict_ties && ctx.budget_exceeded {
                    return Err(mlua::Error::runtime(
                        "rw.sorted_pairs: deterministic tie-break exceeded hash budget",
                    ));
                }
                keyed.push(TiedEntry {
                    visited_rank,
                    key_digest,
                    val_key,
                    val_digest,
                    entry,
                });
            }
            keyed.sort_by(|a, b| {
                a.visited_rank
                    .cmp(&b.visited_rank)
                    .then_with(|| a.key_digest.cmp(&b.key_digest))
                    .then_with(|| a.val_key.cmp(&b.val_key))
                    .then_with(|| a.val_digest.cmp(&b.val_digest))
            });
            if strict_ties {
                for pair in keyed.windows(2) {
                    if pair[0].visited_rank == pair[1].visited_rank
                        && pair[0].key_digest == pair[1].key_digest
                        && pair[0].val_digest == pair[1].val_digest
                    {
                        return Err(mlua::Error::runtime(
                            "rw.sorted_pairs: table contains indistinguishable non-primitive keys with no deterministic total order",
                        ));
                    }
                }
            }
            for (offset, tied) in keyed.into_iter().enumerate() {
                entries.insert(i + offset, tied.entry);
            }
        }
        i = j;
    }

    Ok(entries)
}

/// Collects a Luau table's entries sorted strictly by [`CanonicalKey`], breaking ties on
/// non-primitive keys (`table`, `function`, `buffer`, etc.) via deep recursive canonical
/// content digests and rejecting indistinguishable colliding non-primitive keys so raw heap
/// pointer order is NEVER observable via `rw.sorted_pairs`.
pub(crate) fn sorted_table_entries_strict(
    table: &Table,
) -> mlua::Result<Vec<(CanonicalKey, Value, Value)>> {
    let mut ctx = DigestCtx::new(MAX_SORT_TOTAL_NODES, MAX_SORT_TOTAL_BYTES);
    let root_ptr = table.to_pointer() as usize;
    sorted_table_entries_with_ctx(table, &mut ctx, true, None, 0, &[root_ptr], None)
}

/// Collects a Luau table's entries in deterministic sorted order with an explicit entry count cap
/// (used by Stage 1 `patcher.rs` readback).
pub(crate) fn sorted_table_entries_bounded(
    table: &Table,
    max_entries: usize,
) -> mlua::Result<Vec<(CanonicalKey, Value, Value)>> {
    let mut ctx = DigestCtx::new(MAX_SORT_TOTAL_NODES, MAX_SORT_TOTAL_BYTES);
    let root_ptr = table.to_pointer() as usize;
    sorted_table_entries_with_ctx(
        table,
        &mut ctx,
        false,
        Some(max_entries),
        0,
        &[root_ptr],
        None,
    )
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TokKind {
    Ident,
    KeywordLocal,
    KeywordFor,
    KeywordIn,
    KeywordDo,
    KeywordFunction,
    KeywordIf,
    KeywordThen,
    KeywordElseIf,
    KeywordElse,
    KeywordWhile,
    KeywordRepeat,
    KeywordUntil,
    KeywordEnd,
    KeywordReturn,
    KeywordLogicOp,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    SingleEq,
    Dot,
    Colon,
    DoubleColon,
    Arrow,
    Lt,
    Gt,
    Comma,
    TypeOp,
    Question,
    Ellipsis,
    StringLit,
    ExprOp,
    Semicolon,
    At,
    Other,
}

impl TokKind {
    const fn is_keyword(self) -> bool {
        matches!(
            self,
            Self::KeywordLocal
                | Self::KeywordFor
                | Self::KeywordIn
                | Self::KeywordDo
                | Self::KeywordFunction
                | Self::KeywordIf
                | Self::KeywordThen
                | Self::KeywordElseIf
                | Self::KeywordElse
                | Self::KeywordWhile
                | Self::KeywordRepeat
                | Self::KeywordUntil
                | Self::KeywordEnd
                | Self::KeywordReturn
                | Self::KeywordLogicOp
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DelimKind {
    Paren,
    Brace,
    Bracket,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TypeState {
    /// Not parsing a Luau type annotation.
    None,
    /// Expecting the start of a Luau type atom.
    ExpectType,
    /// Just saw the first `<` of Luau explicit type instantiation (`expr<<...>>`);
    /// expecting the second `<` on the immediately following token.
    ExpectExplicitInstSecondLt,
    /// Just completed a Luau type atom; only type continuations keep the type open.
    AfterAtom {
        can_open_generic: bool,
        after_fn_type_generics: bool,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct DelimEntry {
    kind: DelimKind,
    outer_type_state: TypeState,
    inner_is_type: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AngleKind {
    /// Generic type arguments `Name<T, U>` or type alias generics `type Foo<T = Default>`.
    TypeArgs,
    /// Generic function type parameter list `<T>(T) -> T`.
    FnTypeGenerics,
    /// Generic function declaration parameter list `function f<T>(...)`.
    FnDeclGenerics,
    /// Outer `<...>` of explicit type instantiation `expr<<T>>` (`Parser.cpp:4078, 5266`).
    ExplicitInstOuter,
    /// Inner `<...>` of explicit type instantiation `expr<<T>>` (`Parser.cpp:5280`).
    ExplicitInstInner,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct AngleEntry {
    delim_depth: usize,
    kind: AngleKind,
}

const fn is_expr_prefix_kind(kind: TokKind) -> bool {
    matches!(
        kind,
        TokKind::SingleEq
            | TokKind::LParen
            | TokKind::LBracket
            | TokKind::LBrace
            | TokKind::ExprOp
            | TokKind::Lt
            | TokKind::Gt
            | TokKind::Comma
            | TokKind::KeywordIn
            | TokKind::KeywordReturn
            | TokKind::KeywordLogicOp
            | TokKind::KeywordIf
            | TokKind::KeywordElseIf
            | TokKind::KeywordWhile
            | TokKind::KeywordUntil
    )
}

#[derive(Clone, Copy, Debug)]
struct SourceTok {
    kind: TokKind,
    start: usize,
    end: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum IfExprPhase {
    Cond,
    ThenBranch,
    ElseBranch,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Frame {
    /// `for ...` before `=` or `in`.
    ForHeader { delim_depth: usize },
    /// Generic `for ... in <expr> do` waiting for its matching `do`.
    ForInExpr { in_end: usize, delim_depth: usize },
    /// Numeric `for i = a, b do` waiting for `do`.
    ForNumHeader { delim_depth: usize },
    /// `while <cond> do` waiting for `do`.
    WhileCond { delim_depth: usize },
    /// `if <cond> then <stmts> [elseif ...] [else ...] end` statement (terminated by `end`).
    IfStmt { in_cond: bool, delim_depth: usize },
    /// Any other `end`-terminated block (`function`, `do`, `while...do`, `for...do`).
    EndBlock {
        delim_depth: usize,
        is_type_function: bool,
    },
    /// `repeat <stmts> until <expr>` (terminated by `until`, NOT `end`).
    RepeatBlock { delim_depth: usize },
    /// Luau `if <cond> then <expr> [elseif <cond> then <expr>]* else <expr>` (NO `end`).
    IfExpr {
        phase: IfExprPhase,
        delim_depth: usize,
    },
}

impl Frame {
    const fn delim_depth(self) -> usize {
        match self {
            Self::ForHeader { delim_depth }
            | Self::ForInExpr { delim_depth, .. }
            | Self::ForNumHeader { delim_depth }
            | Self::WhileCond { delim_depth }
            | Self::IfStmt { delim_depth, .. }
            | Self::EndBlock { delim_depth, .. }
            | Self::RepeatBlock { delim_depth }
            | Self::IfExpr { delim_depth, .. } => delim_depth,
        }
    }
}

fn in_stmt_block_at_depth(frames: &[Frame], delim_depth: usize) -> bool {
    frames
        .iter()
        .rev()
        .take_while(|f| f.delim_depth() == delim_depth)
        .any(|f| {
            matches!(
                f,
                Frame::EndBlock { .. }
                    | Frame::IfStmt { in_cond: false, .. }
                    | Frame::RepeatBlock { .. }
            )
        })
}

fn pop_finished_if_exprs(frames: &mut Vec<Frame>, delim_depth: usize) {
    while matches!(
        frames.last(),
        Some(Frame::IfExpr {
            phase: IfExprPhase::ElseBranch,
            delim_depth: d,
        }) if *d >= delim_depth
    ) {
        frames.pop();
    }
}

// Skip a balanced parameter list or a composite return type. The main
// sandbox parser has already validated nesting and the matching function end.
fn after_group(tokens: &[SourceTok], start: usize) -> usize {
    let Some(open) = tokens.get(start).map(|t| t.kind) else {
        return tokens.len();
    };
    let close = match open {
        TokKind::LParen => TokKind::RParen,
        TokKind::LBrace => TokKind::RBrace,
        TokKind::Lt => TokKind::Gt,
        _ => return tokens.len(),
    };
    let mut depth = 0usize;
    let mut nested = 0usize;
    for (index, t) in tokens.iter().enumerate().skip(start) {
        if open == TokKind::Lt {
            match t.kind {
                TokKind::LParen | TokKind::LBrace | TokKind::LBracket => {
                    nested += 1;
                    continue;
                }
                TokKind::RParen | TokKind::RBrace | TokKind::RBracket => {
                    nested = nested.saturating_sub(1);
                    continue;
                }
                _ if nested > 0 => continue,
                _ => {}
            }
        }
        if t.kind == open {
            depth += 1;
        } else if t.kind == close {
            depth -= 1;
            if depth == 0 {
                return index + 1;
            }
        }
    }
    tokens.len()
}

fn after_annotation(src: &str, tokens: &[SourceTok], mut i: usize, end: usize) -> usize {
    if i >= end || tokens[i].kind != TokKind::Colon {
        return i;
    }
    i += 1;
    let complete = TypeState::AfterAtom {
        can_open_generic: false,
        after_fn_type_generics: false,
    };
    let mut state = TypeState::ExpectType;
    while i < end {
        let token = &tokens[i];
        let named = matches!(
            state,
            TypeState::AfterAtom {
                can_open_generic: true,
                ..
            }
        );
        match token.kind {
            TokKind::TypeOp | TokKind::Arrow => state = TypeState::ExpectType,
            TokKind::Dot if named => state = TypeState::ExpectType,
            TokKind::Ellipsis if state == TypeState::ExpectType => {}
            TokKind::Question | TokKind::Ellipsis
                if matches!(state, TypeState::AfterAtom { .. }) =>
            {
                state = complete;
            }
            TokKind::Lt if named || state == TypeState::ExpectType => {
                state = TypeState::AfterAtom {
                    can_open_generic: false,
                    after_fn_type_generics: !named,
                };
                i = after_group(tokens, i);
                continue;
            }
            TokKind::LParen | TokKind::LBrace
                if state == TypeState::ExpectType
                    || (token.kind == TokKind::LParen
                        && matches!(
                            state,
                            TypeState::AfterAtom {
                                after_fn_type_generics: true,
                                ..
                            }
                        )) =>
            {
                i = after_group(tokens, i);
                state = complete;
                continue;
            }
            TokKind::StringLit if state == TypeState::ExpectType => state = complete,
            TokKind::Ident if state == TypeState::ExpectType => {
                let name = &src[token.start..token.end];
                if name == "typeof" && i + 1 < end && tokens[i + 1].kind == TokKind::LParen {
                    i = after_group(tokens, i + 1);
                    state = complete;
                    continue;
                }
                state = TypeState::AfterAtom {
                    can_open_generic: !matches!(name, "nil" | "true" | "false" | "typeof"),
                    after_fn_type_generics: false,
                };
            }
            _ => break,
        }
        i += 1;
    }
    i
}

fn function_body(
    src: &str,
    tokens: &[SourceTok],
    start: usize,
    end: usize,
) -> Option<(usize, usize)> {
    let mut i = start + 1;
    while i < end && tokens[i].kind != TokKind::LParen {
        i = if tokens[i].kind == TokKind::Lt {
            after_group(tokens, i)
        } else {
            i + 1
        };
    }
    let body = after_annotation(src, tokens, after_group(tokens, i), end);
    (body <= end).then_some((i, body))
}

fn track_captures(
    src: &str,
    tokens: &[SourceTok],
    start: usize,
    end: usize,
    names: &BTreeSet<&str>,
    insertions: &mut Vec<(usize, u8, String)>,
) -> String {
    // Read bindings in their defining scope without invoking the callback.
    // A weak-key registry keeps getters only for live closures.
    let getter = format!(
        "function() return {} end",
        names.iter().copied().collect::<Vec<_>>().join(",")
    );
    if tokens[start + 1].kind == TokKind::Ident {
        let path = tokens[start + 1..end]
            .iter()
            .take_while(|tok| matches!(tok.kind, TokKind::Ident | TokKind::Dot | TokKind::Colon))
            .map(|tok| {
                if tok.kind == TokKind::Colon {
                    "."
                } else {
                    &src[tok.start..tok.end]
                }
            })
            .collect::<String>();
        let separator = if tokens
            .get(end + 1)
            .is_some_and(|tok| tok.kind == TokKind::LParen)
        {
            ";"
        } else {
            ""
        };
        format!(" __rw_track({path},{getter}){separator} ")
    } else {
        insertions.push((tokens[start].start, 2, "__rw_track(".into()));
        format!(",{getter})")
    }
}

fn collect_local_declarations<'a>(
    src: &'a str,
    tokens: &[SourceTok],
    type_fn_spans: &[(usize, usize)],
    lists: &mut Vec<usize>,
    declarations: &mut BTreeMap<&'a str, usize>,
) {
    for (i, token) in tokens.iter().enumerate() {
        if type_fn_spans.iter().any(|&(s, e)| (s..=e).contains(&i)) {
            continue;
        }
        if token.kind == TokKind::KeywordFor {
            lists.push(i + 1);
        } else if token.kind == TokKind::KeywordLocal
            && !matches!(
                i.checked_sub(1).map(|p| tokens[p].kind),
                Some(TokKind::Dot | TokKind::Colon)
            )
        {
            if tokens
                .get(i + 1)
                .is_some_and(|t| t.kind == TokKind::KeywordFunction)
            {
                // `local function f(...)` binds `f` in the enclosing scope before the
                // function body (desugaring to `local f; f = function(...)`), so record its
                // declaration at the `local` keyword index `i` (`< start = i + 1`).
                if let Some(name_tok) = tokens.get(i + 2)
                    && name_tok.kind == TokKind::Ident
                {
                    declarations
                        .entry(&src[name_tok.start..name_tok.end])
                        .and_modify(|d| *d = (*d).min(i))
                        .or_insert(i);
                }
            } else {
                lists.push(i + 1);
            }
        }
    }
}

fn capture_instrumentation(
    mod_id: &str,
    src: &str,
    tokens: &[SourceTok],
    spans: &[(usize, usize)],
    type_fn_spans: &[(usize, usize)],
    insertions: &mut Vec<(usize, u8, String)>,
) -> Result<(), ModError> {
    use std::fmt::Write;
    let text = |i: usize| &src[tokens[i].start..tokens[i].end];
    let mut declarations = BTreeMap::new();
    let mut lists = Vec::new();
    let mut bodies = Vec::new();
    let mut work = 0usize;
    for &(start, end) in spans {
        work = work.saturating_add(end - start);
        if work > MAX_STATE_HASH_BYTES {
            return Err(ModError::ScriptError {
                mod_id: mod_id.into(),
                message: "nested function analysis exceeds script budget".into(),
            });
        }
        let Some((params, body)) = function_body(src, tokens, start, end) else {
            return Err(ModError::ScriptError {
                mod_id: mod_id.into(),
                message: "invalid function signature".into(),
            });
        };
        bodies.push((start, body, end));
        if tokens[start..params]
            .iter()
            .any(|t| t.kind == TokKind::Colon)
        {
            declarations
                .entry("self")
                .and_modify(|d: &mut usize| *d = (*d).min(params))
                .or_insert(params);
        }
        lists.push(params + 1);
    }
    collect_local_declarations(src, tokens, type_fn_spans, &mut lists, &mut declarations);
    for mut i in lists {
        while i < tokens.len() && tokens[i].kind == TokKind::Ident {
            declarations
                .entry(text(i))
                .and_modify(|d| *d = (*d).min(i))
                .or_insert(i);
            i = after_annotation(src, tokens, i + 1, tokens.len());
            if i >= tokens.len() || tokens[i].kind != TokKind::Comma {
                break;
            }
            i += 1;
        }
    }
    let mut bytes = 0usize;
    for (start, body, end) in bodies {
        let mut names = BTreeSet::new();
        for i in body..end {
            if tokens[i].kind != TokKind::Ident
                || matches!(tokens[i - 1].kind, TokKind::Dot | TokKind::Colon)
            {
                continue;
            }
            let name = text(i);
            if !matches!(
                name,
                "nil" | "true" | "false" | "local" | "break" | "continue"
            ) && declarations.get(name).is_some_and(|&d| d < start)
            {
                names.insert(name);
            }
        }
        if names.is_empty() {
            continue;
        }
        let mut code = String::new();
        let suffix = track_captures(src, tokens, start, end, &names, insertions);
        bytes = bytes.saturating_add(suffix.len());
        insertions.push((tokens[end].end, 0, suffix));
        for name in names {
            // Luau resolves shadowed bindings here. A candidate that denotes
            // an unchanged global or a read-only value needs no assignment.
            let _ = write!(
                code,
                " __rw_record({name},function(...) if not __rw_equal({name},...) then {name}=... end end); "
            );
        }
        bytes = bytes.saturating_add(code.len());
        if bytes > MAX_STATE_HASH_BYTES {
            return Err(ModError::ScriptError {
                mod_id: mod_id.into(),
                message: "capture instrumentation exceeds script budget".into(),
            });
        }
        insertions.push((tokens[body].start, 0, code));
    }
    Ok(())
}

/// Validates and instruments Luau source before compilation so non-deterministic generalized
/// table iteration (`for k, v in tbl do`) is deterministically rejected at runtime without
/// shifting line numbers or affecting `ipairs` / `rw.sorted_pairs` / numeric `for` loops.
pub(crate) fn prepare_sandboxed_source(mod_id: &str, src: &str) -> Result<String, ModError> {
    prepare_source(mod_id, src, false)
}

/// The VM's safe API exposes no setters for closed-over variables. Have the
/// compiler bind a private setter in the same lexical scope as each use.
pub(crate) fn prepare_runtime_source(mod_id: &str, src: &str) -> Result<String, ModError> {
    let body = prepare_source(mod_id, src, true)?;
    Ok(format!(
        "return function(__rw_record, __rw_equal, __rw_track, ...) {body}\nend"
    ))
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass Luau block/expression state machine matching generic-for and if-expr syntax"
)]
fn prepare_source(mod_id: &str, src: &str, runtime: bool) -> Result<String, ModError> {
    let tokens = lex_luau_tokens(src);
    for tok in &tokens {
        let name = &src[tok.start..tok.end];
        if tok.kind == TokKind::Ident
            && matches!(
                name,
                GUARD_ITER_IDENT | "__rw_record" | "__rw_equal" | "__rw_track"
            )
        {
            return Err(ModError::ScriptError {
                mod_id: mod_id.to_owned(),
                message: format!("reserved sandbox identifier '{name}' is not permitted"),
            });
        }
    }

    let mut insertions: Vec<(usize, u8, String)> = Vec::new();
    let mut functions = Vec::new();
    let mut spans = Vec::new();
    let mut type_fn_starts: Vec<(usize, usize)> = Vec::new();
    let mut type_fn_spans: Vec<(usize, usize)> = Vec::new();
    let mut type_fn_depth = 0usize;
    let mut frames: Vec<Frame> = Vec::new();
    let mut delim_stack: Vec<DelimEntry> = Vec::new();
    let mut type_angle_stack: Vec<AngleEntry> = Vec::new();
    let mut type_state = TypeState::None;
    let mut in_fn_header: Option<usize> = None;
    let mut pending_type_alias_eq: Option<usize> = None;
    let mut prev_kind = TokKind::Other;
    let mut prev_then_else_was_expr = false;
    let mut prev_was_table_field_sep = false;
    let mut prev_ident_is_typeof = false;
    let mut prev_ident_is_type_fn_prefix = false;

    for (idx, &tok) in tokens.iter().enumerate() {
        let mut this_then_else_was_expr = false;
        let mut this_was_table_field_sep = false;
        let mut this_ident_is_typeof = false;
        let mut this_ident_is_type_fn_prefix = false;
        let delim_depth = delim_stack.len();
        let is_kw = !matches!(prev_kind, TokKind::Dot | TokKind::Colon | TokKind::At);
        let effective_kind = if !is_kw && tok.kind.is_keyword() {
            TokKind::Ident
        } else {
            tok.kind
        };
        let mut next_prev_kind = effective_kind;
        let in_type_angle_here = type_angle_stack
            .last()
            .is_some_and(|a| a.delim_depth == delim_depth);
        let in_type_delim = delim_stack.last().is_some_and(|d| d.inner_is_type);

        match effective_kind {
            TokKind::LParen => {
                if in_fn_header == Some(delim_depth) {
                    in_fn_header = None;
                }
                if prev_ident_is_typeof && type_state != TypeState::None {
                    delim_stack.push(DelimEntry {
                        kind: DelimKind::Paren,
                        outer_type_state: TypeState::AfterAtom {
                            can_open_generic: false,
                            after_fn_type_generics: false,
                        },
                        inner_is_type: false,
                    });
                    type_state = TypeState::None;
                } else if type_state == TypeState::ExpectType
                    || matches!(
                        type_state,
                        TypeState::AfterAtom {
                            after_fn_type_generics: true,
                            ..
                        }
                    )
                {
                    delim_stack.push(DelimEntry {
                        kind: DelimKind::Paren,
                        outer_type_state: TypeState::AfterAtom {
                            can_open_generic: false,
                            after_fn_type_generics: false,
                        },
                        inner_is_type: true,
                    });
                    type_state = TypeState::ExpectType;
                } else {
                    type_state = TypeState::None;
                    delim_stack.push(DelimEntry {
                        kind: DelimKind::Paren,
                        outer_type_state: TypeState::None,
                        inner_is_type: false,
                    });
                }
            }
            TokKind::LBrace => {
                if in_fn_header == Some(delim_depth) {
                    in_fn_header = None;
                }
                if type_state == TypeState::ExpectType {
                    delim_stack.push(DelimEntry {
                        kind: DelimKind::Brace,
                        outer_type_state: TypeState::AfterAtom {
                            can_open_generic: false,
                            after_fn_type_generics: false,
                        },
                        inner_is_type: true,
                    });
                    type_state = TypeState::ExpectType;
                } else {
                    type_state = TypeState::None;
                    delim_stack.push(DelimEntry {
                        kind: DelimKind::Brace,
                        outer_type_state: TypeState::None,
                        inner_is_type: false,
                    });
                }
            }
            TokKind::LBracket => {
                if in_fn_header == Some(delim_depth) {
                    in_fn_header = None;
                }
                let in_type_brace = delim_stack
                    .last()
                    .is_some_and(|d| d.kind == DelimKind::Brace && d.inner_is_type);
                if type_state == TypeState::ExpectType
                    || (in_type_brace && matches!(type_state, TypeState::AfterAtom { .. }))
                {
                    delim_stack.push(DelimEntry {
                        kind: DelimKind::Bracket,
                        outer_type_state: TypeState::AfterAtom {
                            can_open_generic: false,
                            after_fn_type_generics: false,
                        },
                        inner_is_type: true,
                    });
                    type_state = TypeState::ExpectType;
                } else {
                    type_state = TypeState::None;
                    delim_stack.push(DelimEntry {
                        kind: DelimKind::Bracket,
                        outer_type_state: TypeState::None,
                        inner_is_type: false,
                    });
                }
            }
            TokKind::RParen | TokKind::RBrace | TokKind::RBracket => {
                let expected = match effective_kind {
                    TokKind::RParen => DelimKind::Paren,
                    TokKind::RBrace => DelimKind::Brace,
                    _ => DelimKind::Bracket,
                };
                let Some(opened) = delim_stack.pop() else {
                    return Err(ModError::ScriptError {
                        mod_id: mod_id.to_owned(),
                        message: String::from("unmatched closing delimiter in Luau source"),
                    });
                };
                if opened.kind != expected {
                    return Err(ModError::ScriptError {
                        mod_id: mod_id.to_owned(),
                        message: String::from("mismatched closing delimiter in Luau source"),
                    });
                }
                if type_angle_stack
                    .last()
                    .is_some_and(|a| a.delim_depth >= delim_depth)
                {
                    return Err(ModError::ScriptError {
                        mod_id: mod_id.to_owned(),
                        message: String::from(
                            "unclosed generic type parameter list before closing delimiter",
                        ),
                    });
                }
                if in_fn_header.is_some_and(|d| d >= delim_depth) {
                    in_fn_header = None;
                }
                if pending_type_alias_eq.is_some_and(|d| d >= delim_depth) {
                    pending_type_alias_eq = None;
                }
                while matches!(
                    frames.last(),
                    Some(Frame::IfExpr {
                        phase: IfExprPhase::ElseBranch,
                        delim_depth: d,
                    }) if *d == delim_depth
                ) {
                    frames.pop();
                }
                // Fail closed: reject any unclosed control-flow frame (`ForHeader`, `ForInExpr`,
                // `IfStmt`, unfinished `IfExpr`, `EndBlock`, `RepeatBlock`, etc.) at `)` / `}` / `]`.
                if frames
                    .last()
                    .is_some_and(|frame| frame.delim_depth() >= delim_depth)
                {
                    return Err(ModError::ScriptError {
                        mod_id: mod_id.to_owned(),
                        message: String::from(
                            "unclosed control-flow block or 'for'/'if' header before closing delimiter",
                        ),
                    });
                }
                type_state = opened.outer_type_state;
            }
            TokKind::Lt => {
                if in_fn_header == Some(delim_depth) && !in_type_angle_here {
                    type_angle_stack.push(AngleEntry {
                        delim_depth,
                        kind: AngleKind::FnDeclGenerics,
                    });
                    type_state = TypeState::ExpectType;
                } else if type_state == TypeState::ExpectExplicitInstSecondLt {
                    type_angle_stack.push(AngleEntry {
                        delim_depth,
                        kind: AngleKind::ExplicitInstInner,
                    });
                    type_state = TypeState::ExpectType;
                } else if type_state == TypeState::ExpectType {
                    type_angle_stack.push(AngleEntry {
                        delim_depth,
                        kind: AngleKind::FnTypeGenerics,
                    });
                    type_state = TypeState::ExpectType;
                } else if matches!(
                    type_state,
                    TypeState::AfterAtom {
                        can_open_generic: true,
                        ..
                    }
                ) {
                    type_angle_stack.push(AngleEntry {
                        delim_depth,
                        kind: AngleKind::TypeArgs,
                    });
                    type_state = TypeState::ExpectType;
                } else if type_state == TypeState::None
                    && tokens.get(idx + 1).is_some_and(|n| n.kind == TokKind::Lt)
                {
                    // Luau explicit type instantiation: `expr<<T, U>>` (`Parser.cpp:4078, 5266`).
                    type_angle_stack.push(AngleEntry {
                        delim_depth,
                        kind: AngleKind::ExplicitInstOuter,
                    });
                    type_state = TypeState::ExpectExplicitInstSecondLt;
                } else {
                    type_state = TypeState::None;
                }
            }
            TokKind::Gt => {
                if in_type_angle_here && let Some(angle) = type_angle_stack.pop() {
                    type_state = match angle.kind {
                        AngleKind::FnDeclGenerics
                        | AngleKind::ExplicitInstOuter
                        | AngleKind::ExplicitInstInner => TypeState::None,
                        AngleKind::FnTypeGenerics => TypeState::AfterAtom {
                            can_open_generic: false,
                            after_fn_type_generics: true,
                        },
                        AngleKind::TypeArgs => TypeState::AfterAtom {
                            can_open_generic: false,
                            after_fn_type_generics: false,
                        },
                    };
                    // Closing `>` of a generic type or explicit type instantiation is NOT a value
                    // comparison operator, so a following `if` starts a statement rather than an
                    // `if`-expression.
                    next_prev_kind = TokKind::Ident;
                } else {
                    type_state = TypeState::None;
                }
            }
            TokKind::DoubleColon | TokKind::Arrow => {
                type_state = TypeState::ExpectType;
            }
            TokKind::Colon => {
                if in_fn_header != Some(delim_depth) {
                    let is_method_call = tokens.get(idx + 1).is_some_and(|next| {
                        let next_is_ident = next.kind == TokKind::Ident || next.kind.is_keyword();
                        let next_is_typeof =
                            next.kind == TokKind::Ident && &src[next.start..next.end] == "typeof";
                        let after_is_call_arg = tokens.get(idx + 2).is_some_and(|after| {
                            matches!(
                                after.kind,
                                TokKind::LParen | TokKind::LBrace | TokKind::StringLit
                            )
                        });
                        let after_is_explicit_inst = tokens
                            .get(idx + 2)
                            .is_some_and(|after| after.kind == TokKind::Lt)
                            && tokens
                                .get(idx + 3)
                                .is_some_and(|after2| after2.kind == TokKind::Lt);
                        next_is_ident
                            && ((!next_is_typeof && after_is_call_arg)
                                || (next_is_typeof && after_is_explicit_inst))
                    });
                    if is_method_call {
                        type_state = TypeState::None;
                    } else {
                        type_state = TypeState::ExpectType;
                    }
                }
            }
            TokKind::Dot => {
                if in_fn_header == Some(delim_depth) && !in_type_angle_here {
                    // `function M.f(...)` header continues.
                } else if matches!(
                    type_state,
                    TypeState::AfterAtom {
                        can_open_generic: true,
                        ..
                    }
                ) {
                    type_state = TypeState::ExpectType;
                } else {
                    type_state = TypeState::None;
                }
            }
            TokKind::TypeOp => {
                if type_state != TypeState::None {
                    type_state = TypeState::ExpectType;
                }
            }
            TokKind::Question => {
                if matches!(type_state, TypeState::AfterAtom { .. }) {
                    type_state = TypeState::AfterAtom {
                        can_open_generic: false,
                        after_fn_type_generics: false,
                    };
                }
            }
            TokKind::Ellipsis => {
                if matches!(type_state, TypeState::AfterAtom { .. }) {
                    type_state = TypeState::AfterAtom {
                        can_open_generic: false,
                        after_fn_type_generics: false,
                    };
                }
            }
            TokKind::Semicolon => {
                pop_finished_if_exprs(&mut frames, delim_depth);
                if in_type_delim {
                    type_state = TypeState::ExpectType;
                } else {
                    type_state = TypeState::None;
                    // Inside `{ ... }` value table constructors (and outside any nested statement
                    // block such as `function() ... end`), `;` is a Luau table field separator
                    // (`fieldsep`), so a following `if` is an `if`-expression rather than a statement.
                    if delim_stack
                        .last()
                        .is_some_and(|d| d.kind == DelimKind::Brace && !d.inner_is_type)
                        && !in_stmt_block_at_depth(&frames, delim_depth)
                    {
                        this_was_table_field_sep = true;
                    }
                }
            }
            TokKind::Comma => {
                pop_finished_if_exprs(&mut frames, delim_depth);
                if in_type_angle_here || in_type_delim {
                    type_state = TypeState::ExpectType;
                } else {
                    type_state = TypeState::None;
                }
            }
            TokKind::Ident => {
                if in_fn_header == Some(delim_depth) && !in_type_angle_here {
                    // Function name token in `function f<T>(...)`.
                } else if type_state == TypeState::ExpectType {
                    let text = &src[tok.start..tok.end];
                    this_ident_is_typeof = text == "typeof";
                    let can_open_generic = !matches!(text, "nil" | "true" | "false" | "typeof");
                    type_state = TypeState::AfterAtom {
                        can_open_generic,
                        after_fn_type_generics: false,
                    };
                } else if in_type_delim && matches!(type_state, TypeState::AfterAtom { .. }) {
                    // Table type property modifiers such as `{ read x: Array<number> }`.
                    type_state = TypeState::AfterAtom {
                        can_open_generic: true,
                        after_fn_type_generics: false,
                    };
                } else {
                    type_state = TypeState::None;
                    if is_kw
                        && &src[tok.start..tok.end] == "type"
                        && prev_kind != TokKind::KeywordLocal
                        && !is_expr_prefix_kind(prev_kind)
                        && !prev_then_else_was_expr
                        && !prev_was_table_field_sep
                    {
                        if tokens
                            .get(idx + 1)
                            .is_some_and(|n| n.kind == TokKind::Ident)
                            && tokens.get(idx + 2).is_some_and(|n2| {
                                matches!(n2.kind, TokKind::SingleEq | TokKind::Lt)
                            })
                        {
                            type_state = TypeState::ExpectType;
                            pending_type_alias_eq = Some(delim_depth);
                        } else if tokens
                            .get(idx + 1)
                            .is_some_and(|n| n.kind == TokKind::KeywordFunction)
                            && tokens
                                .get(idx + 2)
                                .is_some_and(|n2| n2.kind == TokKind::Ident)
                            && tokens
                                .get(idx + 3)
                                .is_some_and(|n3| matches!(n3.kind, TokKind::LParen | TokKind::Lt))
                        {
                            this_ident_is_type_fn_prefix = true;
                        }
                    }
                }
            }
            TokKind::KeywordLocal | TokKind::At => {
                type_state = TypeState::None;
                if in_fn_header == Some(delim_depth) {
                    in_fn_header = None;
                }
                if pending_type_alias_eq == Some(delim_depth) {
                    pending_type_alias_eq = None;
                }
                pop_finished_if_exprs(&mut frames, delim_depth);
            }
            TokKind::StringLit => {
                if type_state == TypeState::ExpectType {
                    type_state = TypeState::AfterAtom {
                        can_open_generic: false,
                        after_fn_type_generics: false,
                    };
                } else {
                    type_state = TypeState::None;
                }
            }
            TokKind::KeywordFor => {
                type_state = TypeState::None;
                if in_fn_header == Some(delim_depth) {
                    in_fn_header = None;
                }
                if pending_type_alias_eq == Some(delim_depth) {
                    pending_type_alias_eq = None;
                }
                pop_finished_if_exprs(&mut frames, delim_depth);
                frames.push(Frame::ForHeader { delim_depth });
            }
            TokKind::SingleEq => {
                if in_type_angle_here {
                    // Default generic type parameter: `type Foo<T = number> = ...`
                    type_state = TypeState::ExpectType;
                } else if pending_type_alias_eq == Some(delim_depth) {
                    pending_type_alias_eq = None;
                    type_state = TypeState::ExpectType;
                } else {
                    type_state = TypeState::None;
                    if matches!(
                        frames.last(),
                        Some(Frame::ForHeader { delim_depth: base }) if *base == delim_depth
                    ) {
                        frames.pop();
                        frames.push(Frame::ForNumHeader { delim_depth });
                    }
                }
            }
            TokKind::KeywordIn => {
                type_state = TypeState::None;
                if in_fn_header == Some(delim_depth) {
                    in_fn_header = None;
                }
                if pending_type_alias_eq == Some(delim_depth) {
                    pending_type_alias_eq = None;
                }
                pop_finished_if_exprs(&mut frames, delim_depth);
                if matches!(
                    frames.last(),
                    Some(Frame::ForHeader { delim_depth: base }) if *base == delim_depth
                ) {
                    frames.pop();
                    frames.push(Frame::ForInExpr {
                        in_end: tok.end,
                        delim_depth,
                    });
                } else {
                    return Err(ModError::ScriptError {
                        mod_id: mod_id.to_owned(),
                        message: String::from(
                            "unexpected 'in' keyword without matching generic 'for' header",
                        ),
                    });
                }
            }
            TokKind::KeywordFunction => {
                type_state = TypeState::None;
                if pending_type_alias_eq == Some(delim_depth) {
                    pending_type_alias_eq = None;
                }
                let is_type_fn = prev_ident_is_type_fn_prefix;
                if is_type_fn {
                    type_fn_depth += 1;
                    type_fn_starts.push((frames.len(), idx));
                } else if type_fn_depth == 0 {
                    functions.push((frames.len(), idx));
                }
                in_fn_header = Some(delim_depth);
                frames.push(Frame::EndBlock {
                    delim_depth,
                    is_type_function: is_type_fn,
                });
            }
            TokKind::KeywordIf => {
                type_state = TypeState::None;
                if in_fn_header == Some(delim_depth) {
                    in_fn_header = None;
                }
                if pending_type_alias_eq == Some(delim_depth) {
                    pending_type_alias_eq = None;
                }
                let is_if_expr = is_expr_prefix_kind(prev_kind)
                    || prev_then_else_was_expr
                    || prev_was_table_field_sep;
                if is_if_expr {
                    frames.push(Frame::IfExpr {
                        phase: IfExprPhase::Cond,
                        delim_depth,
                    });
                } else {
                    pop_finished_if_exprs(&mut frames, delim_depth);
                    frames.push(Frame::IfStmt {
                        in_cond: true,
                        delim_depth,
                    });
                }
            }
            TokKind::KeywordThen => {
                type_state = TypeState::None;
                pop_finished_if_exprs(&mut frames, delim_depth);
                match frames.last_mut() {
                    Some(Frame::IfExpr {
                        phase,
                        delim_depth: d,
                    }) if *phase == IfExprPhase::Cond && *d == delim_depth => {
                        *phase = IfExprPhase::ThenBranch;
                        this_then_else_was_expr = true;
                    }
                    Some(Frame::IfStmt {
                        in_cond,
                        delim_depth: d,
                    }) if *in_cond && *d == delim_depth => {
                        *in_cond = false;
                    }
                    _ => {
                        return Err(ModError::ScriptError {
                            mod_id: mod_id.to_owned(),
                            message: String::from(
                                "unexpected 'then' without matching 'if'/'elseif'",
                            ),
                        });
                    }
                }
            }
            TokKind::KeywordElseIf => {
                type_state = TypeState::None;
                pop_finished_if_exprs(&mut frames, delim_depth);
                match frames.last_mut() {
                    Some(Frame::IfExpr {
                        phase,
                        delim_depth: d,
                    }) if *phase == IfExprPhase::ThenBranch && *d == delim_depth => {
                        *phase = IfExprPhase::Cond;
                    }
                    Some(Frame::IfStmt {
                        in_cond,
                        delim_depth: d,
                    }) if !*in_cond && *d == delim_depth => {
                        *in_cond = true;
                    }
                    _ => {
                        return Err(ModError::ScriptError {
                            mod_id: mod_id.to_owned(),
                            message: String::from("unexpected 'elseif' without matching 'if'"),
                        });
                    }
                }
            }
            TokKind::KeywordElse => {
                type_state = TypeState::None;
                pop_finished_if_exprs(&mut frames, delim_depth);
                match frames.last_mut() {
                    Some(Frame::IfExpr {
                        phase,
                        delim_depth: d,
                    }) if *phase == IfExprPhase::ThenBranch && *d == delim_depth => {
                        *phase = IfExprPhase::ElseBranch;
                        this_then_else_was_expr = true;
                    }
                    Some(Frame::IfStmt {
                        in_cond,
                        delim_depth: d,
                    }) if !*in_cond && *d == delim_depth => {}
                    _ => {
                        return Err(ModError::ScriptError {
                            mod_id: mod_id.to_owned(),
                            message: String::from("unexpected 'else' without matching 'if'"),
                        });
                    }
                }
            }
            TokKind::KeywordWhile => {
                type_state = TypeState::None;
                if in_fn_header == Some(delim_depth) {
                    in_fn_header = None;
                }
                if pending_type_alias_eq == Some(delim_depth) {
                    pending_type_alias_eq = None;
                }
                pop_finished_if_exprs(&mut frames, delim_depth);
                frames.push(Frame::WhileCond { delim_depth });
            }
            TokKind::KeywordRepeat => {
                type_state = TypeState::None;
                if in_fn_header == Some(delim_depth) {
                    in_fn_header = None;
                }
                if pending_type_alias_eq == Some(delim_depth) {
                    pending_type_alias_eq = None;
                }
                pop_finished_if_exprs(&mut frames, delim_depth);
                frames.push(Frame::RepeatBlock { delim_depth });
            }
            TokKind::KeywordUntil => {
                type_state = TypeState::None;
                pop_finished_if_exprs(&mut frames, delim_depth);
                if matches!(
                    frames.last(),
                    Some(Frame::RepeatBlock { delim_depth: base }) if *base == delim_depth
                ) {
                    frames.pop();
                } else {
                    return Err(ModError::ScriptError {
                        mod_id: mod_id.to_owned(),
                        message: String::from("unexpected 'until' without matching 'repeat'"),
                    });
                }
            }
            TokKind::KeywordDo => {
                type_state = TypeState::None;
                if in_fn_header == Some(delim_depth) {
                    in_fn_header = None;
                }
                if pending_type_alias_eq == Some(delim_depth) {
                    pending_type_alias_eq = None;
                }
                pop_finished_if_exprs(&mut frames, delim_depth);
                match frames.last().copied() {
                    Some(Frame::ForInExpr {
                        in_end,
                        delim_depth: base,
                    }) if base == delim_depth => {
                        frames.pop();
                        if type_fn_depth == 0 {
                            insertions.push((in_end, 1, " __rw_guard_iter(".into()));
                            insertions.push((tok.start, 0, ") ".into()));
                        }
                        frames.push(Frame::EndBlock {
                            delim_depth,
                            is_type_function: false,
                        });
                    }
                    Some(
                        Frame::ForNumHeader { delim_depth: base }
                        | Frame::WhileCond { delim_depth: base },
                    ) if base == delim_depth => {
                        frames.pop();
                        frames.push(Frame::EndBlock {
                            delim_depth,
                            is_type_function: false,
                        });
                    }
                    Some(Frame::ForHeader { delim_depth: base }) if base == delim_depth => {
                        return Err(ModError::ScriptError {
                            mod_id: mod_id.to_owned(),
                            message: String::from(
                                "malformed 'for' header: encountered 'do' before '=' or 'in'",
                            ),
                        });
                    }
                    _ => {
                        frames.push(Frame::EndBlock {
                            delim_depth,
                            is_type_function: false,
                        });
                    }
                }
            }
            TokKind::KeywordEnd => {
                type_state = TypeState::None;
                if in_fn_header == Some(delim_depth) {
                    in_fn_header = None;
                }
                if pending_type_alias_eq == Some(delim_depth) {
                    pending_type_alias_eq = None;
                }
                pop_finished_if_exprs(&mut frames, delim_depth);
                if matches!(
                    frames.last(),
                    Some(
                        Frame::EndBlock { delim_depth: base, .. }
                        | Frame::IfStmt {
                            in_cond: false,
                            delim_depth: base,
                        }
                    ) if *base == delim_depth
                ) {
                    if let Some(&(depth, start)) = functions.last()
                        && depth + 1 == frames.len()
                    {
                        spans.push((start, idx));
                        functions.pop();
                    }
                    if let Some(&(depth, start)) = type_fn_starts.last()
                        && depth + 1 == frames.len()
                    {
                        type_fn_spans.push((start, idx));
                        type_fn_starts.pop();
                    }
                    if matches!(
                        frames.pop(),
                        Some(Frame::EndBlock {
                            is_type_function: true,
                            ..
                        })
                    ) {
                        type_fn_depth = type_fn_depth.saturating_sub(1);
                    }
                } else {
                    return Err(ModError::ScriptError {
                        mod_id: mod_id.to_owned(),
                        message: String::from("unexpected 'end' without matching block"),
                    });
                }
            }
            TokKind::KeywordReturn | TokKind::KeywordLogicOp | TokKind::ExprOp | TokKind::Other => {
                type_state = TypeState::None;
                if in_fn_header == Some(delim_depth) {
                    in_fn_header = None;
                }
                if pending_type_alias_eq == Some(delim_depth) {
                    pending_type_alias_eq = None;
                }
            }
        }

        prev_kind = next_prev_kind;
        prev_then_else_was_expr = this_then_else_was_expr;
        prev_was_table_field_sep = this_was_table_field_sep;
        prev_ident_is_typeof = this_ident_is_typeof;
        prev_ident_is_type_fn_prefix = this_ident_is_type_fn_prefix;
    }

    pop_finished_if_exprs(&mut frames, 0);
    // Fail closed: never return un-instrumented source if any delimiter, generic angle list,
    // `for`, `if`, or control-flow block remained unmatched at EOF.
    if !delim_stack.is_empty() || !frames.is_empty() || !type_angle_stack.is_empty() {
        return Err(ModError::ScriptError {
            mod_id: mod_id.to_owned(),
            message: String::from(
                "unterminated delimiter or control-flow block ('for'/'if'/'function')",
            ),
        });
    }

    if runtime {
        capture_instrumentation(
            mod_id,
            src,
            &tokens,
            &spans,
            &type_fn_spans,
            &mut insertions,
        )?;
    }
    if insertions.is_empty() {
        return Ok(src.to_owned());
    }

    insertions.sort_by_key(|&(pos, order, _)| (pos, order));
    let mut out = String::with_capacity(src.len() + insertions.len() * 20);
    let mut cursor = 0;
    for (pos, _, text) in insertions {
        if pos >= cursor && pos <= src.len() {
            out.push_str(&src[cursor..pos]);
            out.push_str(&text);
            cursor = pos;
        }
    }
    out.push_str(&src[cursor..]);
    Ok(out)
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass Luau lexer handling comments, long strings, and backtick interpolation"
)]
fn lex_luau_tokens(src: &str) -> Vec<SourceTok> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut tokens = Vec::new();
    // Tracks active Luau backtick string interpolation `{ ... }` brace nesting depths.
    let mut interp_braces: Vec<usize> = Vec::new();

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Comments (`--` or `--[=[ ... ]=]`)
        if b == b'-' && i + 1 < len && bytes[i + 1] == b'-' {
            i += 2;
            if let Some(eq_count) = match_long_bracket(bytes, i) {
                i = skip_long_bracket_body(bytes, i + 2 + eq_count, eq_count);
            } else {
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            continue;
        }
        // Short strings (`"..."` / `'...'`)
        if b == b'"' || b == b'\'' {
            let start = i;
            let quote = b;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(len);
                } else if bytes[i] == quote {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            tokens.push(SourceTok {
                kind: TokKind::StringLit,
                start,
                end: i,
            });
            continue;
        }
        // Luau backtick interpolated strings (`` `...{expr}...` ``)
        if b == b'`' {
            let start = i;
            i += 1;
            let entered_interp = scan_backtick_literal(bytes, &mut i);
            if entered_interp {
                interp_braces.push(0);
                tokens.push(SourceTok {
                    kind: TokKind::LParen,
                    start: i.saturating_sub(1),
                    end: i,
                });
            } else {
                tokens.push(SourceTok {
                    kind: TokKind::StringLit,
                    start,
                    end: i,
                });
            }
            continue;
        }
        // Long strings (`[=[ ... ]=]`)
        if b == b'['
            && let Some(eq_count) = match_long_bracket(bytes, i)
        {
            let start = i;
            i = skip_long_bracket_body(bytes, i + 2 + eq_count, eq_count);
            tokens.push(SourceTok {
                kind: TokKind::StringLit,
                start,
                end: i,
            });
            continue;
        }
        // Identifiers & keywords
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let kind = match &src[start..i] {
                "local" => TokKind::KeywordLocal,
                "for" => TokKind::KeywordFor,
                "in" => TokKind::KeywordIn,
                "do" => TokKind::KeywordDo,
                "function" => TokKind::KeywordFunction,
                "if" => TokKind::KeywordIf,
                "then" => TokKind::KeywordThen,
                "elseif" => TokKind::KeywordElseIf,
                "else" => TokKind::KeywordElse,
                "while" => TokKind::KeywordWhile,
                "repeat" => TokKind::KeywordRepeat,
                "until" => TokKind::KeywordUntil,
                "end" => TokKind::KeywordEnd,
                "return" => TokKind::KeywordReturn,
                "and" | "or" | "not" => TokKind::KeywordLogicOp,
                _ => TokKind::Ident,
            };
            tokens.push(SourceTok {
                kind,
                start,
                end: i,
            });
            continue;
        }
        // Numbers (stop before `..` so tight `1..if true then "a" else "b"` lexes `..` cleanly)
        if b.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < len
                && (bytes[i].is_ascii_alphanumeric()
                    || bytes[i] == b'_'
                    || (bytes[i] == b'.' && !(i + 1 < len && bytes[i + 1] == b'.')))
            {
                i += 1;
            }
            tokens.push(SourceTok {
                kind: TokKind::Other,
                start,
                end: i,
            });
            continue;
        }
        // Delimiters & interpolation closing `}`
        let start = i;
        match b {
            b'(' => {
                i += 1;
                tokens.push(SourceTok {
                    kind: TokKind::LParen,
                    start,
                    end: i,
                });
            }
            b')' => {
                i += 1;
                tokens.push(SourceTok {
                    kind: TokKind::RParen,
                    start,
                    end: i,
                });
            }
            b'{' => {
                if let Some(depth) = interp_braces.last_mut() {
                    *depth = depth.saturating_add(1);
                }
                i += 1;
                tokens.push(SourceTok {
                    kind: TokKind::LBrace,
                    start,
                    end: i,
                });
            }
            b'}' => {
                i += 1;
                if let Some(depth) = interp_braces.last_mut() {
                    if *depth == 0 {
                        interp_braces.pop();
                        tokens.push(SourceTok {
                            kind: TokKind::RParen,
                            start,
                            end: i,
                        });
                        if scan_backtick_literal(bytes, &mut i) {
                            interp_braces.push(0);
                            tokens.push(SourceTok {
                                kind: TokKind::LParen,
                                start: i.saturating_sub(1),
                                end: i,
                            });
                        }
                    } else {
                        *depth -= 1;
                        tokens.push(SourceTok {
                            kind: TokKind::RBrace,
                            start,
                            end: i,
                        });
                    }
                } else {
                    tokens.push(SourceTok {
                        kind: TokKind::RBrace,
                        start,
                        end: i,
                    });
                }
            }
            b'[' => {
                i += 1;
                tokens.push(SourceTok {
                    kind: TokKind::LBracket,
                    start,
                    end: i,
                });
            }
            b']' => {
                i += 1;
                tokens.push(SourceTok {
                    kind: TokKind::RBracket,
                    start,
                    end: i,
                });
            }
            b'=' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    i += 2;
                    tokens.push(SourceTok {
                        kind: TokKind::ExprOp,
                        start,
                        end: i,
                    });
                } else {
                    i += 1;
                    tokens.push(SourceTok {
                        kind: TokKind::SingleEq,
                        start,
                        end: i,
                    });
                }
            }
            b'.' => {
                if i + 1 < len && bytes[i + 1] == b'.' {
                    i += 2;
                    let kind = if i < len && bytes[i] == b'.' {
                        i += 1;
                        // `...` is a primary varargs expression / type pack, never an infix operator prefix.
                        TokKind::Ellipsis
                    } else {
                        if i < len && bytes[i] == b'=' {
                            i += 1;
                        }
                        TokKind::ExprOp
                    };
                    tokens.push(SourceTok {
                        kind,
                        start,
                        end: i,
                    });
                } else {
                    i += 1;
                    tokens.push(SourceTok {
                        kind: TokKind::Dot,
                        start,
                        end: i,
                    });
                }
            }
            b':' => {
                if i + 1 < len && bytes[i + 1] == b':' {
                    i += 2;
                    tokens.push(SourceTok {
                        kind: TokKind::DoubleColon,
                        start,
                        end: i,
                    });
                } else {
                    i += 1;
                    tokens.push(SourceTok {
                        kind: TokKind::Colon,
                        start,
                        end: i,
                    });
                }
            }
            b'-' => {
                i += 1;
                if i < len && bytes[i] == b'>' {
                    i += 1;
                    tokens.push(SourceTok {
                        kind: TokKind::Arrow,
                        start,
                        end: i,
                    });
                } else {
                    if i < len && bytes[i] == b'=' {
                        i += 1;
                    }
                    tokens.push(SourceTok {
                        kind: TokKind::ExprOp,
                        start,
                        end: i,
                    });
                }
            }
            b'<' => {
                i += 1;
                let kind = if i < len && bytes[i] == b'=' {
                    i += 1;
                    TokKind::ExprOp
                } else {
                    TokKind::Lt
                };
                tokens.push(SourceTok {
                    kind,
                    start,
                    end: i,
                });
            }
            b'>' => {
                i += 1;
                let kind = if i < len && bytes[i] == b'=' {
                    i += 1;
                    TokKind::ExprOp
                } else {
                    TokKind::Gt
                };
                tokens.push(SourceTok {
                    kind,
                    start,
                    end: i,
                });
            }
            b',' => {
                i += 1;
                tokens.push(SourceTok {
                    kind: TokKind::Comma,
                    start,
                    end: i,
                });
            }
            b'|' | b'&' => {
                i += 1;
                tokens.push(SourceTok {
                    kind: TokKind::TypeOp,
                    start,
                    end: i,
                });
            }
            b'?' => {
                i += 1;
                tokens.push(SourceTok {
                    kind: TokKind::Question,
                    start,
                    end: i,
                });
            }
            b'~' | b'+' | b'*' | b'/' | b'%' | b'^' | b'#' => {
                i += 1;
                if b == b'/' && i < len && bytes[i] == b'/' {
                    i += 1;
                }
                if i < len && bytes[i] == b'=' {
                    i += 1;
                }
                tokens.push(SourceTok {
                    kind: TokKind::ExprOp,
                    start,
                    end: i,
                });
            }
            b';' => {
                i += 1;
                tokens.push(SourceTok {
                    kind: TokKind::Semicolon,
                    start,
                    end: i,
                });
            }
            b'@' => {
                i += 1;
                tokens.push(SourceTok {
                    kind: TokKind::At,
                    start,
                    end: i,
                });
            }
            _ => {
                i += 1;
                tokens.push(SourceTok {
                    kind: TokKind::Other,
                    start,
                    end: i,
                });
            }
        }
    }
    tokens
}

fn match_long_bracket(bytes: &[u8], start: usize) -> Option<usize> {
    if start >= bytes.len() || bytes[start] != b'[' {
        return None;
    }
    let mut pos = start + 1;
    let mut eq_count = 0;
    while pos < bytes.len() && bytes[pos] == b'=' {
        eq_count += 1;
        pos += 1;
    }
    if pos < bytes.len() && bytes[pos] == b'[' {
        Some(eq_count)
    } else {
        None
    }
}

fn skip_long_bracket_body(bytes: &[u8], mut pos: usize, eq_count: usize) -> usize {
    let len = bytes.len();
    while pos < len {
        if bytes[pos] == b']' {
            let mut k = pos + 1;
            let mut eqs = 0;
            while k < len && bytes[k] == b'=' && eqs < eq_count {
                eqs += 1;
                k += 1;
            }
            if eqs == eq_count && k < len && bytes[k] == b']' {
                return k + 1;
            }
        }
        pos += 1;
    }
    len
}

/// Scans inside a Luau backtick string until either an unescaped `{` (returns `true`)
/// or the closing `` ` `` / EOF (returns `false`).
fn scan_backtick_literal(bytes: &[u8], pos: &mut usize) -> bool {
    let len = bytes.len();
    while *pos < len {
        match bytes[*pos] {
            b'\\' => {
                *pos = (*pos + 2).min(len);
            }
            b'{' => {
                *pos += 1;
                return true;
            }
            b'`' => {
                *pos += 1;
                return false;
            }
            _ => {
                *pos += 1;
            }
        }
    }
    false
}

pub(crate) fn sorted_keys(lua: &Lua, tbl: &Table) -> mlua::Result<Table> {
    let entries = sorted_table_entries_strict(tbl)?;
    let keys = lua.create_table_with_capacity(entries.len(), 0)?;
    for (idx, (_, key, _)) in entries.into_iter().enumerate() {
        keys.raw_set(idx + 1, key)?;
    }
    Ok(keys)
}

/// Builds the deterministic `rw.sorted_pairs(tbl)` Luau function.
pub(crate) fn make_sorted_pairs_fn(lua: &Lua) -> mlua::Result<Function> {
    lua.create_function(|lua, tbl: Table| {
        let keys = sorted_keys(lua, &tbl)?;
        let mut cursor: usize = 0;
        let iter = lua.create_function_mut(move |_lua, ()| {
            cursor = cursor.saturating_add(1);
            let key: Value = keys.raw_get(cursor)?;
            if key.is_nil() {
                return Ok((Value::Nil, Value::Nil));
            }
            let val: Value = tbl.raw_get(key.clone())?;
            Ok((key, val))
        })?;
        Ok(iter)
    })
}

/// Translates an [`mlua::Error`] into a structured [`ModError`] and triggers GC recovery
/// after memory-limit errors so the VM remains healthy for subsequent calls.
pub(crate) fn translate_lua_error(
    mod_id: &str,
    lua: &Lua,
    guard: Option<&InterruptGuard>,
    config: LuauRuntimeConfig,
    err: &mlua::Error,
) -> ModError {
    if guard.is_some_and(InterruptGuard::is_tripped) || is_instruction_limit_error(err) {
        return ModError::InstructionLimitExceeded {
            mod_id: mod_id.to_owned(),
            limit: config.instruction_limit,
        };
    }
    if is_memory_error(err) {
        // Reclaim abandoned allocations so the VM stays healthy for future invocations.
        let _ = lua.gc_collect();
        return ModError::MemoryLimitExceeded {
            mod_id: mod_id.to_owned(),
            limit_bytes: config.max_memory_bytes,
        };
    }
    ModError::ScriptError {
        mod_id: mod_id.to_owned(),
        message: err.to_string(),
    }
}

fn is_instruction_limit_error(err: &mlua::Error) -> bool {
    match err {
        mlua::Error::ExternalError(arc) => arc.is::<InstructionLimitMarker>(),
        mlua::Error::CallbackError { cause, .. } => is_instruction_limit_error(cause),
        _ => false,
    }
}

fn is_memory_error(err: &mlua::Error) -> bool {
    match err {
        mlua::Error::MemoryError(_) => true,
        mlua::Error::CallbackError { cause, .. } => is_memory_error(cause),
        mlua::Error::RuntimeError(msg) => {
            msg.contains("not enough memory") || msg.contains("memory limit")
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w18_p1_9_prepare_sandboxed_source_keyword_property_access_followed_by_if_stmt() {
        // Every Luau keyword that triggers `is_if_expr` must be normalized to `TokKind::Ident`
        // when appearing after `.` or `:` so a subsequent `if` statement is NOT misclassified
        // as `Frame::IfExpr` (which previously caused `unexpected 'end' without matching block`).
        for kw in [
            "local", "if", "in", "return", "and", "or", "not", "while", "until", "elseif", "for",
            "do", "then", "else", "end", "function", "repeat",
        ] {
            let dot_src = format!("local x = t.{kw}\nif true then end");
            let prepared = prepare_sandboxed_source("kw_test", &dot_src)
                .unwrap_or_else(|e| panic!("prepare_sandboxed_source rejected 't.{kw}\\nif': {e}"));
            assert_eq!(prepared, dot_src);

            let colon_src = format!("local x = t:{kw}()\nif true then end");
            let prepared_colon =
                prepare_sandboxed_source("kw_test", &colon_src).unwrap_or_else(|e| {
                    panic!("prepare_sandboxed_source rejected 't:{kw}()\\nif': {e}")
                });
            assert_eq!(prepared_colon, colon_src);
        }

        // Tight number concatenation before `if`-expr (`1..if`) must keep `..` separate from `1`.
        let concat_src = r#"local s = 1..if true then "a" else "b""#;
        assert_eq!(
            prepare_sandboxed_source("concat_test", concat_src).unwrap(),
            concat_src
        );

        // Generic type annotations followed by `if` statements must keep `if` as `IfStmt`.
        let gen_src = "local function f(): Map<string, Array<number>>\n if true then return {} end\n return {}\nend";
        assert_eq!(
            prepare_sandboxed_source("gen_test", gen_src).unwrap(),
            gen_src
        );

        // Comparison `>` before `if`-expr inside a `for ... in` closure MUST still wrap `for ... in`.
        let cmp_bypass =
            "for k, v in (function() if x > if true then 1 else 2 then end return t end)() do end";
        let wrapped = prepare_sandboxed_source("cmp_test", cmp_bypass).unwrap();
        assert!(
            wrapped.contains("__rw_guard_iter("),
            "comparison '>' before if-expr must keep generic-for guarded: {wrapped}"
        );
    }

    #[test]
    fn w19_luau748_valid_explicit_type_instantiation_indexers_and_casts() {
        let lua = Lua::new();

        // Valid Luau 748 explicit type instantiation (`expr<<...>>`), `{ read/write [K]: V }`
        // table-type indexers, primitive-named generics (erased by Luau's compiler), and valid
        // `::` type assertions before `<`/`>` MUST compile in raw Luau 748 AND pass
        // `prepare_sandboxed_source` unchanged.
        let valid_cases = [
            (
                "eti_standalone_if",
                "local function f<T>(x: T) return x end\nlocal g = f<<number>>\nif true then end",
            ),
            (
                "eti_nested_if",
                "type Array<T> = { T }\nlocal function f<T>(x: T) return x end\nlocal g = f<<Array<number>>>\nif true then end",
            ),
            (
                "eti_double_nested_if",
                "type Array<T> = { T }\ntype Map<K, V> = { [K]: V }\nlocal function f<T>(x: T) return x end\nlocal g = f<<Map<string, Array<number>>>>\nif true then end",
            ),
            (
                "eti_typeof_gt_if_expr",
                "local function f<T>(x: T) return x end\nlocal g = f<<typeof(5 > if true then 1 else 2)>>\nif true then end",
            ),
            (
                "eti_empty_if",
                "local function f<T>(x: T) return x end\nlocal g = f<<>>\nif true then end",
            ),
            (
                "eti_generic_fn_type_if",
                "local function f<T>(x: T) return x end\nlocal g = f<<<U>(U) -> U>>\nif true then end",
            ),
            (
                "eti_fn_returning_generic_if",
                "type Array<T> = { T }\nlocal function f<T>(x: T) return x end\nlocal g = f<<() -> Array<number>>>\nif true then end",
            ),
            (
                "eti_paren_receiver_if",
                "local function f<T>(x: T) return x end\nlocal g = (f)<<number>>\nif true then end",
            ),
            (
                "eti_index_receiver_if",
                "local t = { f = function<T>(x: T) return x end }\nlocal g = t['f']<<number>>\nif true then end",
            ),
            (
                "eti_spaced_angles_if",
                "local function f<T>(x: T) return x end\nlocal g = f< <number> >\nif true then end",
            ),
            (
                "eti_chained_if",
                "local function f<T>(x: T) return x end\nlocal g = f<<number>><<string>>\nif true then end",
            ),
            (
                "eti_method_typeof_if",
                "local t = { typeof = function<T>(self, x: T) return x end }\nlocal y = t:typeof<<number>>(1)\nif true then end",
            ),
            (
                "eti_gt_if_expr",
                "local function f<T>(x: T) return x end\nlocal ok = f<<number>> > if true then 1 else 2",
            ),
            (
                "eti_lt_if_expr",
                "local function f<T>(x: T) return x end\nlocal ok = f<<number>> < if true then 1 else 2",
            ),
            (
                "read_indexer_nested_table_type",
                "type Array<T> = { T }\ntype T = { read [{ a: number; b: string }]: Array<number> }\nif true then end",
            ),
            (
                "write_indexer_generic",
                "type Array<T> = { T }\ntype Map<K, V> = { [K]: V }\ntype T = { write [Map<string, number>]: Array<string> }\nif true then end",
            ),
            (
                "read_indexer_typeof_gt_if",
                "type T = { read [typeof(5 > if true then 1 else 2)]: number }\nif true then end",
            ),
            (
                "eti_with_read_indexer_if",
                "type Array<T> = { T }\nlocal function f<T>(x: T) return x end\nlocal g = f<<{ read [Array<number>]: Array<string> }>>\nif true then end",
            ),
        ];
        for (name, src) in valid_cases {
            lua.load(src)
                .into_function()
                .unwrap_or_else(|e| panic!("raw Luau 748 rejected valid case '{name}': {e}"));
            let prepared = prepare_sandboxed_source(name, src)
                .unwrap_or_else(|e| panic!("prepare_sandboxed_source rejected '{name}': {e}"));
            assert_eq!(
                prepared, src,
                "valid case '{name}' without generic-for should pass unchanged"
            );
        }
    }

    #[test]
    fn w19_luau748_valid_cast_and_primitive_generic_parity() {
        let lua = Lua::new();

        // Luau 748 Parser.cpp:3637 parses `Name<...>` unconditionally on ANY Name, including
        // primitive names (`number`/`string`/etc.), and Luau::compile erases types cleanly;
        // valid `::` casts before `<`/`>` also compile and pass unchanged.
        let valid_cast_cases = [
            (
                "prim_generic_number_if",
                "type number<T> = { T }\nlocal x: number<string> = {}\nif true then end",
            ),
            (
                "prim_generic_uninit_if",
                "local x: number<string>\nif true then end",
            ),
            (
                "cast_prim_generic_if",
                "local a = 1\nlocal x = a :: number<string>\nif true then end",
            ),
            (
                "valid_paren_cast_lt",
                "local a: any, b = 1, 2\nlocal ok = (a :: number) < b",
            ),
            (
                "valid_cast_paren_type_lt",
                "local a: any, b, c = 1, 2, 3\nlocal ok = a :: (number) < b and c > if true then 1 else 2",
            ),
            (
                "valid_cast_optional_lt",
                "local a: any, b, c = 1, 2, 3\nlocal ok = a :: number? < b and c > if true then 1 else 2",
            ),
            (
                "valid_cast_generic_lt",
                "type Box<T> = number\nlocal a: any, b, c = 1, 2, 3\nlocal ok = a :: Box<number> < b and c > if true then 1 else 2",
            ),
            (
                "valid_cast_typeof_lt",
                "local a: any, b, c = 1, 2, 3\nlocal ok = a :: typeof(1) < b and c > if true then 1 else 2",
            ),
            (
                "valid_cast_gt_if_expr",
                "type MyType = number\nlocal a: any = 5\nlocal ok = a :: MyType > if true then 1 else 2",
            ),
            (
                "valid_spaced_generic_eq",
                "type Array<T> = { T }\ntype Map<K, V> = { [K]: V }\nlocal x: Array<number> = {}\nlocal y: Map<string, Array<number>> = {}",
            ),
        ];
        for (name, src) in valid_cast_cases {
            lua.load(src)
                .into_function()
                .unwrap_or_else(|e| panic!("raw Luau 748 rejected valid case '{name}': {e}"));
            let prepared = prepare_sandboxed_source(name, src)
                .unwrap_or_else(|e| panic!("prepare_sandboxed_source rejected '{name}': {e}"));
            assert_eq!(prepared, src);
        }
    }

    #[test]
    fn w19_luau748_invalid_syntax_parity_and_bypass_guards() {
        let lua = Lua::new();

        // 1. Luau 748 syntax-error parity for Wave 18 #552 `[P1-3]` claims + unclosed `<<`:
        //    Raw Luau 748 (`Parser.cpp:3637` and `Lexer.cpp:831-835` + `Parser.cpp:5020`) ITSELF
        //    rejects all of these as syntax errors, and `prepare_sandboxed_source` fails closed.
        let invalid_luau748_cases = [
            (
                "cast_num_lt",
                "local a, b = 1, 2; local ok = a :: number < b",
            ),
            (
                "if_cast_num_lt",
                "local x = 5; if x :: number < 10 then end",
            ),
            (
                "cast_mytype_lt",
                "type MyType = number; local a, b = 1, 2; local ok = a :: MyType < b",
            ),
            (
                "cast_num_lt_and_gt_if",
                "local a, b, c = 1, 2, 3; local ok = a :: number < b and c > if true then 1 else 2",
            ),
            (
                "cast_mytype_lt_and_gt_if",
                "type MyType = number; local a, b, c = 1, 2, 3; local ok = a :: MyType < b and c > if true then 1 else 2",
            ),
            (
                "tight_generic_gt_eq",
                "type Array<T> = { T }; local x: Array<number>={}",
            ),
            (
                "tight_nested_generic_gt_eq",
                "type Array<T> = { T }; type Map<K, V> = { [K]: V }; local y: Map<string, Array<number>>={}",
            ),
            (
                "unclosed_eti_single_gt",
                "local function f<T>(x: T) return x end; local g = f<<number>\nif true then end",
            ),
            (
                "unclosed_eti_eof",
                "local function f<T>(x: T) return x end; local g = f<<number",
            ),
        ];
        for (name, src) in invalid_luau748_cases {
            assert!(
                lua.load(src).into_function().is_err(),
                "expected raw Luau 748 to reject invalid syntax '{name}'"
            );
            assert!(
                prepare_sandboxed_source(name, src).is_err(),
                "expected prepare_sandboxed_source to fail closed on invalid syntax '{name}'"
            );
        }

        // 2. Generalized-iteration bypass attempts using `f<<...>>` or `::` casts MUST remain
        //    instrumented with `__rw_guard_iter(`.
        for (name, bypass) in [
            (
                "eti_for_in_closure_bypass",
                "local function f<T>(x: T) return x end; for k, v in (function() local g = f<<number>> if true then return { a = 1 } end return {} end)() do end",
            ),
            (
                "eti_direct_call_for_in_bypass",
                "local function f<T>(x: T) return x end; for k, v in f<<typeof({ a = 1 })>>({ a = 1 }) do end",
            ),
            (
                "cast_opt_lt_if_for_in_bypass",
                "for k, v in (function() local a: any = 1; if a :: number? < if true then 2 else 0 then return { a = 1 } end return {} end)() do end",
            ),
        ] {
            let wrapped = prepare_sandboxed_source(name, bypass)
                .unwrap_or_else(|e| panic!("bypass '{name}' should instrument cleanly: {e}"));
            assert!(
                wrapped.contains("__rw_guard_iter("),
                "bypass '{name}' MUST wrap generic-for with __rw_guard_iter: {wrapped}"
            );
        }
    }

    #[test]
    fn p3dm002_local_type_and_attribute_do_not_misclassify_type_function_or_alias() {
        for (name, src) in [
            (
                "local_type_dotted_fn",
                "local secret = 0\nlocal M = {}\nlocal type\nfunction M.hook()\n for k, v in { a = 1 } do secret += v end\nend",
            ),
            (
                "local_type_bare_fn",
                "local secret = 0\nlocal type\nfunction hook()\n for k, v in { a = 1 } do secret += v end\nend",
            ),
            (
                "attr_type_bare_fn",
                "local secret = 0\n@type\nfunction hook()\n for k, v in { a = 1 } do secret += v end\nend",
            ),
        ] {
            let prepared = prepare_runtime_source(name, src)
                .unwrap_or_else(|e| panic!("prepare_runtime_source failed for '{name}': {e}"));
            assert!(
                prepared.contains("__rw_guard_iter("),
                "{name}: MUST guard generic-for: {prepared}"
            );
            assert!(
                prepared.contains("__rw_track("),
                "{name}: MUST instrument upvalue tracking: {prepared}"
            );
            assert!(
                prepared.contains("__rw_record("),
                "{name}: MUST instrument upvalue rollback recording: {prepared}"
            );
        }

        // Valid `local type` followed by `a = b < c` must NOT open a type alias generic angle.
        let cmp_src = "local a, b, c = 0, 1, 2\nlocal type\na = b < c";
        assert_eq!(
            prepare_sandboxed_source("local_type_cmp", cmp_src).unwrap(),
            cmp_src
        );

        // Genuine `type function` and `export type function` still bypass runtime instrumentation.
        for (name, src) in [
            (
                "type_fn",
                "type function Foo(t)\n for k, v in { a = 1 } do end\n return t\nend",
            ),
            (
                "export_type_fn_generic",
                "export type function Bar<T>(t)\n for k, v in { a = 1 } do end\n return t\nend",
            ),
        ] {
            let prepared = prepare_sandboxed_source(name, src)
                .unwrap_or_else(|e| panic!("genuine {name} should prepare cleanly: {e}"));
            assert_eq!(prepared, src);
        }
    }
}
