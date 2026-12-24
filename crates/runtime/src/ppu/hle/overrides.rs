//! Game overrides: a handler a game registers for one firmware import, which wins over the
//! library's own, Rust or C.
//!
//! An override is its own kind of registration (`ps3_hle_override`), not a context handler
//! that happens to be registered first: the table prefers a Rust library handler to any C
//! one, so as each library moved to Rust a game's `ps3_hle_register_ctx` for one of its
//! imports would have stopped being called without a word. Overrides are collected as the
//! game registers them and resolved once, at the start of guest execution, when every
//! library has registered and the ELF's import table is known
//! ([`crate::hle::ffi::ph_hle_check_elf_imports`]). Resolving pins each one in
//! the NID table, so the dispatch path is unchanged. One registered after that is resolved at
//! once.
//!
//! Two mistakes stop the start-up with a message rather than letting a title misbehave later:
//! an override of a NID the game does not import (a wrong NID or name never runs), and two
//! overrides of one NID (which one runs would depend on registration order).

use std::collections::HashSet;
use std::ffi::{CStr, c_char};
use std::sync::{Mutex, PoisonError};

use super::table::{CtxFn, Table};

struct Override {
    nid: u32,
    /// The caller's static name (a C string), kept as an address so the state is `Send`.
    name: usize,
    f: CtxFn,
}

impl Override {
    fn name(&self) -> String {
        if self.name == 0 {
            return "?".into();
        }
        // SAFETY: a NUL-terminated name the registering game keeps for good.
        unsafe { CStr::from_ptr(self.name as *const c_char) }
            .to_string_lossy()
            .into_owned()
    }
}

impl Default for Overrides {
    fn default() -> Self {
        Self::new()
    }
}

/// Registered overrides and, once resolved, the ELF's imports (`None`: not known, so not
/// checked).
pub struct Overrides {
    pending: Vec<Override>,
    seen: Vec<u32>,
    errors: Vec<String>,
    resolved: Option<Option<HashSet<u32>>>,
}

impl Overrides {
    pub const fn new() -> Self {
        Self {
            pending: Vec::new(),
            seen: Vec::new(),
            errors: Vec::new(),
            resolved: None,
        }
    }

    /// Records an override; after [`Self::resolve`], applies it to `table` at once.
    pub fn add(
        &mut self,
        table: &Table,
        nid: u32,
        name: *const c_char,
        f: CtxFn,
    ) -> Result<(), Vec<String>> {
        let o = Override {
            nid,
            name: name as usize,
            f,
        };
        if self.seen.contains(&nid) {
            self.errors.push(format!(
                "import 0x{nid:08X} ({}) is overridden twice",
                o.name()
            ));
        }
        self.seen.push(nid);
        self.pending.push(o);
        match &self.resolved {
            Some(imports) => {
                let imports = imports.clone();
                self.apply(table, imports.as_ref())
            }
            None => Ok(()),
        }
    }

    /// Pins every override in `table`. `imports` is the ELF's import NIDs, when known.
    pub fn resolve(
        &mut self,
        table: &Table,
        imports: Option<&HashSet<u32>>,
    ) -> Result<(), Vec<String>> {
        self.resolved = Some(imports.cloned());
        self.apply(table, imports)
    }

    fn apply(&mut self, table: &Table, imports: Option<&HashSet<u32>>) -> Result<(), Vec<String>> {
        for o in self.pending.drain(..) {
            if imports.is_some_and(|i| !i.contains(&o.nid)) {
                self.errors.push(format!(
                    "import 0x{:08X} ({}) is overridden but the game does not import it",
                    o.nid,
                    o.name()
                ));
                continue;
            }
            if !table.pin(o.nid, o.name as *const c_char, o.f) {
                self.errors.push(format!(
                    "the NID table is full: 0x{:08X} ({})",
                    o.nid,
                    o.name()
                ));
            }
        }
        if self.errors.is_empty() {
            Ok(())
        } else {
            Err(std::mem::take(&mut self.errors))
        }
    }
}

static OVERRIDES: Mutex<Overrides> = Mutex::new(Overrides::new());

fn fail(errors: &[String]) -> ! {
    for e in errors {
        eprintln!("[hle] override: {e}");
    }
    eprintln!("[hle] fix the game's HLE overrides; stopping");
    std::process::exit(70);
}

/// Registers a game override of `nid`.
pub fn add(nid: u32, name: *const c_char, f: CtxFn) {
    let r = OVERRIDES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .add(&super::table::TABLE, nid, name, f);
    if let Err(e) = r {
        fail(&e);
    }
}

/// Resolves the overrides registered so far against the ELF's imports (empty: unknown).
pub fn resolve(imports: &[u32]) {
    let set: HashSet<u32> = imports.iter().copied().collect();
    let known = (!set.is_empty()).then_some(&set);
    let r = OVERRIDES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .resolve(&super::table::TABLE, known);
    if let Err(e) = r {
        fail(&e);
    }
}
