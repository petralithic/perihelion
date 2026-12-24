//! cellNet: the network core's start and stop, and its DNS resolvers.
//!
//! A lookup runs on the host's resolver when the title starts it, so a poll always finds it
//! done.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::{Mutex, PoisonError};

use crate::hle::{CELL_OK, err, guest};
use crate::libs::Lifecycle;

const NOT_INITIALIZED: i32 = err(0x8013_0101);
const ALREADY_INITIALIZED: i32 = err(0x8013_0102);
const INVALID_ARG: i32 = err(0x8013_0103);
const NO_MEMORY: i32 = err(0x8013_0104);

const RESOLVERS: usize = 8;

/// A resolver: whether its lookup has run.
#[derive(Clone, Copy)]
struct Resolver {
    done: bool,
}

static LIFE: Lifecycle = Lifecycle::new();
static RESOLVER: Mutex<[Option<Resolver>; RESOLVERS]> = Mutex::new([None; RESOLVERS]);

fn resolvers() -> std::sync::MutexGuard<'static, [Option<Resolver>; RESOLVERS]> {
    RESOLVER.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The first IPv4 address of `host`.
fn lookup(host: &str) -> Option<[u8; 4]> {
    (host, 0).to_socket_addrs().ok()?.find_map(|a| match a {
        SocketAddr::V4(v) => Some(v.ip().octets()),
        SocketAddr::V6(_) => None,
    })
}

pub fn cellNetInitialize() -> i32 {
    if LIFE.init(ALREADY_INITIALIZED) != CELL_OK {
        return ALREADY_INITIALIZED;
    }
    *resolvers() = [None; RESOLVERS];
    CELL_OK
}

pub fn cellNetFinalize() -> i32 {
    if LIFE.end() { CELL_OK } else { NOT_INITIALIZED }
}

pub fn cellNetResolverCreate(id: u32) -> i32 {
    if id == 0 {
        return INVALID_ARG;
    }
    let mut r = resolvers();
    let Some(i) = r.iter().position(Option::is_none) else {
        return NO_MEMORY;
    };
    r[i] = Some(Resolver { done: false });
    guest::w32(id, i as u32);
    CELL_OK
}

pub fn cellNetResolverDestroy(id: u32) -> i32 {
    match resolvers().get_mut(id as usize) {
        Some(r @ Some(_)) => {
            *r = None;
            CELL_OK
        }
        _ => INVALID_ARG,
    }
}

/// Looks `hostname` up now and writes the address to `addr` in network order, the way the
/// title reads an `in_addr`.
pub fn cellNetResolverStartAsynDNS(id: u32, hostname: u32, addr: u32, _timeout: u32) -> i32 {
    if !matches!(resolvers().get(id as usize), Some(Some(_))) || hostname == 0 || addr == 0 {
        return INVALID_ARG;
    }
    let name = String::from_utf8_lossy(&guest::cstr(hostname, 256)).into_owned();
    let found = lookup(&name);
    if let Some(Some(r)) = resolvers().get_mut(id as usize) {
        r.done = true;
    }
    match found {
        Some(ip) => {
            guest::write(addr, &ip);
            CELL_OK
        }
        None => {
            eprintln!("[cellNet] DNS lookup failed for {name}");
            INVALID_ARG
        }
    }
}

/// `result`: 0 once the lookup has run, 1 while it has not.
pub fn cellNetResolverPollDNS(id: u32, result: u32) -> i32 {
    let Some(Some(r)) = resolvers().get(id as usize).copied() else {
        return INVALID_ARG;
    };
    if result != 0 {
        guest::w32(result, u32::from(!r.done));
    }
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    static SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn resolvers_and_lookups() {
        let _g = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        guest::reset();
        LIFE.end();
        assert_eq!(cellNetFinalize(), NOT_INITIALIZED);
        assert_eq!(cellNetInitialize(), CELL_OK);
        assert_eq!(cellNetInitialize(), ALREADY_INITIALIZED);
        for i in 0..8 {
            assert_eq!(cellNetResolverCreate(0x100), CELL_OK);
            assert_eq!(guest::r32(0x100), i);
        }
        assert_eq!(cellNetResolverCreate(0x100), NO_MEMORY);
        assert_eq!(cellNetResolverDestroy(3), CELL_OK);
        assert_eq!(cellNetResolverDestroy(3), INVALID_ARG);
        assert_eq!(cellNetResolverPollDNS(3, 0x104), INVALID_ARG);
        assert_eq!(cellNetResolverPollDNS(2, 0x104), CELL_OK);
        assert_eq!(guest::r32(0x104), 1);
        guest::write(0x200, b"127.0.0.1\0");
        assert_eq!(cellNetResolverStartAsynDNS(2, 0x200, 0x108, 0), CELL_OK);
        // Network order, as the guest's in_addr holds it (the C wrote it byte-swapped).
        assert_eq!(guest::read(0x108, 4), [127, 0, 0, 1]);
        assert_eq!(cellNetResolverPollDNS(2, 0x104), CELL_OK);
        assert_eq!(guest::r32(0x104), 0);
        assert_eq!(cellNetResolverStartAsynDNS(9, 0x200, 0x108, 0), INVALID_ARG);
        assert_eq!(cellNetResolverStartAsynDNS(2, 0, 0x108, 0), INVALID_ARG);
        assert_eq!(cellNetFinalize(), CELL_OK);
    }
}
