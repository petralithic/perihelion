//! A client's settings, and its connections.
//!
//! The signatures are PSL1GHT's `http/http.h`. The user agent and the default headers go out
//! with every later request of the client. The rest changes how the console makes its
//! connections, which this library does its own way: one HTTP/1.1 connection for each request,
//! straight to the server, answers passed on as they are. Such a setting is accepted, and
//! logged when it asks for something else.

use super::{CLIENTS, INVALID_PARAMETER, NOT_FOUND, client, guest, lock, rc, text, with};
use crate::hle::err;
use crate::lv2::cell::first;
use std::sync::Mutex;
use std::sync::atomic::AtomicU32;

/// Nothing to report within the time given.
const TIMEOUT: i32 = err(0x8071_010A);

type Headers = Vec<(String, String)>;

/// Each client's default headers.
static HEADERS: Mutex<[Headers; CLIENTS]> = Mutex::new([const { Vec::new() }; CLIENTS]);

/// The headers a new request of client `id` starts with.
pub(super) fn headers(id: u32) -> Headers {
    lock(&HEADERS).get(id as usize).cloned().unwrap_or_default()
}

/// Forgets them, for the next client with this id.
pub(super) fn forget(id: usize) {
    if let Some(h) = lock(&HEADERS).get_mut(id) {
        h.clear();
    }
}

/// `CELL_OK` when client `id` is there.
fn there(id: u32) -> Result<(), i32> {
    with(|s| client(s, id).map(|_| ()))
}

fn set_header(id: u32, name: String, value: String) -> Result<(), i32> {
    there(id)?;
    let mut all = lock(&HEADERS);
    let mine = all.get_mut(id as usize).ok_or(NOT_FOUND)?;
    mine.retain(|(k, _)| !k.eq_ignore_ascii_case(&name));
    mine.push((name, value));
    Ok(())
}

pub fn cellHttpClientSetUserAgent(id: u32, agent: u32) -> i32 {
    if agent == 0 {
        return INVALID_PARAMETER;
    }
    rc(set_header(id, "User-Agent".to_owned(), text(agent, 1024)))
}

/// `CellHttpHeader`: the name and value pointers.
pub fn cellHttpClientSetHeader(id: u32, header: u32) -> i32 {
    if header == 0 {
        return INVALID_PARAMETER;
    }
    let (name, value) = (guest::r32(header), guest::r32(header + 4));
    if name == 0 || value == 0 {
        return INVALID_PARAMETER;
    }
    rc(set_header(id, text(name, 1024), text(value, 8192)))
}

/// Accepts a setting; `ours` when it is what this library does anyway.
fn accept(id: u32, name: &str, value: u32, ours: bool, calls: &AtomicU32) -> i32 {
    if !ours && first(calls, 1) {
        println!("[cellHttp] {name}({value}) has no effect");
    }
    rc(there(id))
}

macro_rules! settings {
    ($($name:ident => $ours:expr),* $(,)?) => {$(
        pub fn $name(id: u32, value: u32) -> i32 {
            static CALLS: AtomicU32 = AtomicU32::new(0);
            let ours: fn(u32) -> bool = $ours;
            accept(id, stringify!($name), value, ours(value), &CALLS)
        }
    )*};
}

settings! {
    // Null: straight to the server.
    cellHttpClientSetProxy => |proxy| proxy == 0,
    cellHttpClientSetPipeline => |on| on == 0,
    cellHttpClientSetKeepAlive => |on| on == 0,
    cellHttpClientSetAutoRedirect => |on| on == 0,
    cellHttpClientSetAutoAuthentication => |on| on == 0,
    cellHttpClientSetCookieStatus => |on| on == 0,
    cellHttpClientSetResponseBufferMax => |_| true,
}

pub fn cellHttpClientSetVersion(id: u32, major: u32, minor: u32) -> i32 {
    static CALLS: AtomicU32 = AtomicU32::new(0);
    let ours = (major, minor) == (1, 1);
    accept(id, "cellHttpClientSetVersion", major, ours, &CALLS)
}

/// The callback judges a server's certificate; there is no TLS here, so it is never asked.
pub fn cellHttpClientSetSslCallback(id: u32, _callback: u32, _arg: u32) -> i32 {
    rc(there(id))
}

/// Ends the connections of the client's transactions.
pub fn cellHttpClientCloseAllConnections(id: u32) -> i32 {
    rc(with(|s| {
        client(s, id)?;
        for t in s.transactions.iter().flatten() {
            if t.client == id as usize {
                t.hang_up();
            }
        }
        Ok(())
    }))
}

/// Which transaction has something to read isn't tracked: each call reads its own connection
/// and waits for it. Answers that nothing came, without the wait.
pub fn cellHttpClientPollConnections(id: u32, _transaction: u32, _timeout: u64) -> i32 {
    static CALLS: AtomicU32 = AtomicU32::new(0);
    if first(&CALLS, 1) {
        println!("[cellHttp] PollConnections reports no transaction");
    }
    match there(id) {
        Ok(()) => TIMEOUT,
        Err(e) => e,
    }
}
