//! Hook-local undo log. Keep the original objects alive and restore them in
//! place, including tables that are reachable through several different paths.

use crate::sandbox::{MAX_STATE_HASH_BYTES, MAX_STATE_HASH_NODES};
use mlua::{Buffer, Function, Lua, Table, Value};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

#[derive(Default)]
pub(crate) struct UndoLog {
    seen: BTreeSet<usize>,
    entries: Vec<TableUndo>,
    buffers: Vec<(Buffer, Vec<u8>)>,
    bindings: Vec<(Function, Value)>,
    nodes: usize,
    buffer_bytes: usize,
    scope: Option<Table>,
    failed: Option<mlua::Error>,
}

struct TableUndo {
    table: Table,
    metatable: Option<Table>,
    entries: Vec<(Value, Value)>,
}

// Restoration only runs host-generated binding setters and raw table operations.
// Always reinstate the previous cap, including on an early return.
struct RestoreLimit<'a> {
    lua: &'a Lua,
    previous: usize,
}

impl Drop for RestoreLimit<'_> {
    fn drop(&mut self) {
        let _ = self.lua.set_memory_limit(self.previous);
    }
}

impl UndoLog {
    pub(crate) fn capture_error(&self) -> Option<mlua::Error> {
        self.failed.clone()
    }

    pub(crate) fn capture(&mut self, root: Value) -> mlua::Result<()> {
        let mut pending = vec![root];
        while let Some(value) = pending.pop() {
            self.nodes += 1;
            if self.nodes > MAX_STATE_HASH_NODES {
                return Err(mlua::Error::runtime(
                    "hook state snapshot exceeds node budget",
                ));
            }
            if !matches!(value, Value::Table(_) | Value::Buffer(_))
                || !self.seen.insert(value.to_pointer() as usize)
            {
                continue;
            }
            match value {
                Value::Table(table) => {
                    let metatable = table.metatable();
                    if let Some(mt) = &metatable {
                        pending.push(Value::Table(mt.clone()));
                    }
                    let mut entries = Vec::new();
                    for pair in table.pairs::<Value, Value>() {
                        let (key, value) = pair?;
                        if self.nodes + pending.len() + 2 > MAX_STATE_HASH_NODES {
                            return Err(mlua::Error::runtime(
                                "hook state snapshot exceeds node budget",
                            ));
                        }
                        pending.push(key.clone());
                        pending.push(value.clone());
                        entries.push((key, value));
                    }
                    if !table.is_readonly() {
                        self.entries.push(TableUndo {
                            table,
                            metatable,
                            entries,
                        });
                    }
                }
                Value::Buffer(buffer) => {
                    self.buffer_bytes = self.buffer_bytes.saturating_add(buffer.len());
                    if self.buffer_bytes > MAX_STATE_HASH_BYTES {
                        return Err(mlua::Error::runtime(
                            "hook state snapshot exceeds buffer budget",
                        ));
                    }
                    let bytes = buffer.to_vec();
                    self.buffers.push((buffer, bytes));
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub(crate) fn capture_locals(&mut self, locals: Table) -> mlua::Result<()> {
        // The host-owned fallback chain is frozen and includes all standard
        // libraries. Never walk or rewrite it while restoring mod variables.
        if let Some(mt) = locals.metatable() {
            self.seen.insert(mt.to_pointer() as usize);
        }
        self.capture(Value::Table(locals))
    }

    pub(crate) fn restore(self, lua: &Lua) -> mlua::Result<()> {
        let _limit = RestoreLimit {
            lua,
            previous: lua.set_memory_limit(0)?,
        };
        for saved in &self.entries {
            saved.table.set_readonly(false);
            saved.table.clear()?;
            saved.table.set_metatable(saved.metatable.clone())?;
        }
        for (buffer, bytes) in self.buffers {
            buffer.write_bytes(0, &bytes);
        }
        // Nested calls may observe the same binding after an earlier edit.
        // Undo in reverse order to restore the first observed value.
        for (assign, value) in self.bindings.into_iter().rev() {
            assign.call::<()>(value)?;
        }
        lua.gc_collect()?;
        for saved in self.entries {
            // A conservatively captured name may resolve to a mod global.
            // Discard any such writes made by binding restoration.
            saved.table.clear()?;
            for (key, value) in saved.entries {
                saved.table.raw_set(key, value)?;
            }
        }
        Ok(())
    }
}

pub(crate) struct RuntimeGuards {
    pub record: Function,
    pub sorted: Function,
    pub track: Function,
    pub getters: Table,
    pub state: Table,
}

/// Only trusted wrappers and compiler-inserted closures receive these handles.
/// Neither function is a field of an exposed global or mod environment.
pub(crate) fn install_runtime_guards(
    lua: &Lua,
    log: Rc<RefCell<Option<UndoLog>>>,
) -> mlua::Result<RuntimeGuards> {
    let record_log = Rc::clone(&log);
    let record = lua.create_function(move |_, (value, assign): (Value, Option<Function>)| {
        if let Some(undo) = record_log.borrow_mut().as_mut() {
            // A protected Luau call must not swallow an incomplete snapshot.
            if let Some(error) = &undo.failed {
                return Err(error.clone());
            }
            if let Err(error) = undo.capture(value.clone()) {
                undo.failed = Some(error.clone());
                return Err(error);
            }
            if let Some(assign) = assign {
                undo.bindings.push((assign, value));
            }
        }
        Ok(())
    })?;
    let scope = lua.create_function(move |lua, ()| {
        let mut log = log.borrow_mut();
        let Some(undo) = log.as_mut() else {
            return Ok(None);
        };
        if undo.scope.is_none() {
            undo.scope = Some(lua.create_table()?);
        }
        Ok(undo.scope.clone())
    })?;
    let sorted_keys = lua.create_function(|lua, t: Table| crate::sandbox::sorted_keys(lua, &t))?;
    let (sorted, track, getters, state) = lua
        .load(include_str!("runtime_guards.luau"))
        .set_compiler(mlua::chunk::Compiler::new().set_debug_level(0))
        .call((&record, scope, sorted_keys))?;
    Ok(RuntimeGuards {
        record,
        sorted,
        track,
        getters,
        state,
    })
}
