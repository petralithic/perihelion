//! cellHttp: plain HTTP/1.1 requests over the host's sockets.
//!
//! A client holds the timeouts; a transaction is one request and its response. Titles send,
//! read the status and headers, then read the body until RecvResponse gives no more.
//!
//! No lock is held across the network: a call takes its transaction's own lock, and
//! AbortTransaction shuts the socket from outside it, so an abort ends a blocked read.
//!
//! Fixed in the port, each with a test:
//! - a request body was read from its guest address as if it were a host one, and crashed;
//! - client ids were written little-endian, so every client but id 0 was unknown;
//! - `Transfer-Encoding: chunked` reached the title with its framing in the text;
//! - a body sent in parts (RequestSetContentLength, then several SendRequests) opened a new
//!   connection for each part;
//! - an `https` request went out unencrypted. There is no TLS here, so it now fails at
//!   once with CONNECTION_FAILED. A Crack in Time takes any SendRequest error but 0x80711008 as
//!   a request that ended with no status, and carries on.
//!
//! The error codes are the C library's.

#![allow(non_snake_case, reason = "the firmware's names")]

use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use crate::hle::{CELL_OK, err, guest};
use crate::libs::rc;

pub mod settings;

const NOT_INITIALIZED: i32 = err(0x8071_0101);
const ALREADY_INITIALIZED: i32 = err(0x8071_0102);
const NO_MEMORY: i32 = err(0x8071_0103);
const NOT_FOUND: i32 = err(0x8071_0104);
const INVALID_PARAMETER: i32 = err(0x8071_0105);
const NO_BUFFER: i32 = err(0x8071_0106);
const CONNECTION_FAILED: i32 = err(0x8071_0107);
const SEND_FAILED: i32 = err(0x8071_0108);
const RECV_FAILED: i32 = err(0x8071_0109);
const ABORTED: i32 = err(0x8071_010C);
const NO_CONTENT_LENGTH: i32 = err(0x8071_0017);

const CLIENTS: usize = 8;
const TRANSACTIONS: usize = 32;
const MAX_HEADERS: usize = 8192;
/// The most body moved per host read or guest write.
const STEP: usize = 1 << 16;

#[derive(Clone, Copy)]
struct Timeouts {
    connect: u64,
    send: u64,
    recv: u64,
}

const TIMEOUTS: Timeouts = Timeouts {
    connect: 30_000_000,
    send: 120_000_000,
    recv: 120_000_000,
};

struct Transaction {
    client: usize,
    /// Set by AbortTransaction, which does not take `work`.
    aborted: AtomicBool,
    /// The open socket, to shut from another thread.
    socket: Mutex<Option<TcpStream>>,
    work: Mutex<Exchange>,
}

struct State {
    clients: [Option<Timeouts>; CLIENTS],
    transactions: [Option<Arc<Transaction>>; TRANSACTIONS],
}

/// `None` before cellHttpInit.
static STATE: Mutex<Option<State>> = Mutex::new(None);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn with<T>(f: impl FnOnce(&mut State) -> Result<T, i32>) -> Result<T, i32> {
    f(lock(&STATE).as_mut().ok_or(NOT_INITIALIZED)?)
}

fn client(s: &mut State, id: u32) -> Result<&mut Timeouts, i32> {
    s.clients
        .get_mut(id as usize)
        .and_then(Option::as_mut)
        .ok_or(NOT_FOUND)
}

fn transaction(id: u32) -> Result<Arc<Transaction>, i32> {
    with(|s| {
        s.transactions
            .get(id as usize)
            .and_then(Clone::clone)
            .ok_or(NOT_FOUND)
    })
}

impl Transaction {
    /// Ends the connection, waking a thread blocked on it.
    fn hang_up(&self) {
        if let Some(s) = lock(&self.socket).take() {
            let _ = s.shutdown(Shutdown::Both);
        }
    }

    fn alive(&self) -> Result<(), i32> {
        if self.aborted.load(Ordering::Acquire) {
            Err(ABORTED)
        } else {
            Ok(())
        }
    }
}

// ---- one request and response ----

struct Request {
    method: String,
    tls: bool,
    host: String,
    port: u16,
    path: String,
    headers: Vec<(String, String)>,
    content_length: Option<u64>,
}

/// How much body is left.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Body {
    /// Content-Length, this many to go.
    Length(u64),
    /// Until the server closes.
    Close,
    /// Chunked, this many left in the current chunk; `first` until one was read.
    Chunk {
        left: u64,
        first: bool,
    },
    /// Past the last chunk: header lines, then an empty one.
    Trailers,
    Done,
}

struct Response {
    status: i32,
    length: Option<u64>,
    /// The header lines after the status line.
    headers: Vec<(Vec<u8>, Vec<u8>)>,
    body: Body,
}

struct Exchange {
    request: Request,
    stream: Option<TcpStream>,
    /// Request body still to come from later SendRequests.
    to_send: u64,
    /// Received and not yet used.
    pending: Vec<u8>,
    response: Option<Response>,
}

fn micros(us: u64) -> Option<Duration> {
    (us != 0).then(|| Duration::from_micros(us))
}

fn connect(r: &Request, t: Timeouts) -> Option<TcpStream> {
    if r.tls {
        eprintln!("[cellHttp] {}: https is not supported", r.host);
        return None;
    }
    let host = r.host.trim_start_matches('[').trim_end_matches(']');
    (host, r.port).to_socket_addrs().ok()?.find_map(|a| {
        let s = match micros(t.connect) {
            Some(d) => TcpStream::connect_timeout(&a, d),
            None => TcpStream::connect(a),
        }
        .ok()?;
        s.set_write_timeout(micros(t.send)).ok()?;
        s.set_read_timeout(micros(t.recv)).ok()?;
        Some(s)
    })
}

impl Request {
    /// The length of the whole body, when the title said: by the call for it, or in a header,
    /// which is the one that is sent.
    fn body_length(&self) -> Option<u64> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
            .map_or(self.content_length, |(_, v)| v.trim().parse().ok())
    }
}

/// The request line and headers; `body` is the size of the first part sent with them.
fn head(r: &Request, body: u32) -> String {
    use std::fmt::Write as _;
    let host = if r.port == 80 {
        r.host.clone()
    } else {
        format!("{}:{}", r.host, r.port)
    };
    let mut h = format!("{} {} HTTP/1.1\r\nHost: {host}\r\n", r.method, r.path);
    let named = |n: &str| r.headers.iter().any(|(k, _)| k.eq_ignore_ascii_case(n));
    let length = r
        .content_length
        .or_else(|| (body > 0).then(|| u64::from(body)));
    if let Some(n) = length.filter(|_| !named("content-length")) {
        let _ = write!(h, "Content-Length: {n}\r\n");
    }
    for (k, v) in &r.headers {
        let _ = write!(h, "{k}: {v}\r\n");
    }
    h.push_str("\r\n");
    h
}

/// A header block, status line first and the blank line last.
fn parse_response(block: &[u8], method: &str) -> Option<Response> {
    let mut lines = block
        .split(|&b| b == b'\n')
        .map(|l| l.strip_suffix(b"\r").unwrap_or(l));
    let status = std::str::from_utf8(lines.next()?).ok()?;
    let (version, rest) = status.split_once(' ')?;
    if !version.starts_with("HTTP/") {
        return None;
    }
    let status: i32 = rest.trim_start().split(' ').next()?.parse().ok()?;
    let headers: Vec<(Vec<u8>, Vec<u8>)> = lines
        .filter_map(|l| {
            let i = l.iter().position(|&b| b == b':').filter(|&i| i > 0)?;
            Some((l[..i].to_vec(), l[i + 1..].trim_ascii().to_vec()))
        })
        .collect();
    let value = |name: &str| {
        headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name.as_bytes()))
            .and_then(|(_, v)| std::str::from_utf8(v).ok())
    };
    let length = value("content-length").and_then(|v| v.parse().ok());
    let chunked = value("transfer-encoding").is_some_and(|v| {
        v.rsplit(',')
            .next()
            .is_some_and(|c| c.trim().eq_ignore_ascii_case("chunked"))
    });
    let body = if method.eq_ignore_ascii_case("HEAD") || matches!(status, 100..=199 | 204 | 304) {
        Body::Done
    } else if chunked {
        Body::Chunk {
            left: 0,
            first: true,
        }
    } else {
        length.map_or(Body::Close, Body::Length)
    };
    Some(Response {
        status,
        length: length.filter(|_| !chunked),
        headers,
        body,
    })
}

impl Exchange {
    /// Reads more into `pending`; false at the end of the connection.
    fn fill(&mut self) -> Result<bool, i32> {
        let s = self.stream.as_mut().ok_or(CONNECTION_FAILED)?;
        let mut buf = vec![0; STEP];
        let n = loop {
            match s.read(&mut buf) {
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                r => break r.map_err(|_| RECV_FAILED)?,
            }
        };
        self.pending.extend_from_slice(&buf[..n]);
        Ok(n > 0)
    }

    /// Reads and parses the response's headers, once. Interim 1xx responses are skipped.
    fn read_head(&mut self) -> Result<&mut Response, i32> {
        while self.response.is_none() {
            if let Some(i) = self.pending.windows(4).position(|w| w == b"\r\n\r\n") {
                let block: Vec<u8> = self.pending.drain(..i + 4).collect();
                let r = parse_response(&block, &self.request.method).ok_or(RECV_FAILED)?;
                if !(100..200).contains(&r.status) {
                    self.response = Some(r);
                }
            } else if self.pending.len() >= MAX_HEADERS || !self.fill()? {
                return Err(RECV_FAILED);
            }
        }
        self.response.as_mut().ok_or(RECV_FAILED)
    }

    /// A line of the chunk framing, without its CRLF.
    fn line(&mut self) -> Result<Vec<u8>, i32> {
        loop {
            if let Some(i) = self.pending.iter().position(|&b| b == b'\n') {
                let l: Vec<u8> = self.pending.drain(..=i).collect();
                return Ok(l.trim_ascii_end().to_vec());
            }
            if self.pending.len() >= MAX_HEADERS || !self.fill()? {
                return Err(RECV_FAILED);
            }
        }
    }

    fn body_is(&mut self, body: Body) {
        if let Some(r) = &mut self.response {
            r.body = body;
        }
    }

    /// The next chunk's size, 0 after the last. A line that times out leaves everything before
    /// it read, so that the next call goes on from there.
    fn next_chunk(&mut self, first: bool) -> Result<u64, i32> {
        if !first {
            self.line()?; // the CRLF after the chunk's data
            self.body_is(Body::Chunk {
                left: 0,
                first: true,
            });
        }
        let l = self.line()?;
        let digits = l.split(|&b| b == b';').next().unwrap_or(&l).trim_ascii();
        let n = std::str::from_utf8(digits)
            .ok()
            .and_then(|d| u64::from_str_radix(d, 16).ok())
            .ok_or(RECV_FAILED)?;
        Ok(n)
    }

    /// Up to `max` more body bytes; empty at its end.
    fn body(&mut self, max: usize) -> Result<Vec<u8>, i32> {
        let mut kind = self.read_head()?.body;
        if let Body::Chunk { left: 0, first } = kind {
            kind = match self.next_chunk(first)? {
                0 => Body::Trailers,
                left => Body::Chunk { left, first: false },
            };
            self.body_is(kind);
        }
        if kind == Body::Trailers {
            while !self.line()?.is_empty() {}
            kind = Body::Done;
        }
        let left = match kind {
            Body::Done | Body::Trailers | Body::Length(0) => 0,
            Body::Length(n) | Body::Chunk { left: n, .. } => n,
            Body::Close => u64::MAX,
        };
        let want = usize::try_from(left).unwrap_or(usize::MAX).min(max);
        let ended = want > 0 && self.pending.is_empty() && !self.fill()?;
        if ended && kind != Body::Close {
            // Cut short: the title must not take what came for all of it.
            return Err(RECV_FAILED);
        }
        let n = want.min(self.pending.len());
        let out: Vec<u8> = self.pending.drain(..n).collect();
        let used = n as u64;
        self.body_is(match kind {
            _ if ended => Body::Done,
            Body::Length(n) => Body::Length(n - used),
            Body::Chunk { left, first } => Body::Chunk {
                left: left - used,
                first,
            },
            k => k,
        });
        Ok(out)
    }
}

// ---- library and clients ----

pub fn cellHttpInit(_pool: u32, _size: u32) -> i32 {
    let mut s = lock(&STATE);
    if s.is_some() {
        return ALREADY_INITIALIZED;
    }
    *s = Some(State {
        clients: [None; CLIENTS],
        transactions: [const { None }; TRANSACTIONS],
    });
    CELL_OK
}

pub fn cellHttpEnd() -> i32 {
    let Some(s) = lock(&STATE).take() else {
        return NOT_INITIALIZED;
    };
    s.transactions.iter().flatten().for_each(|t| t.hang_up());
    CELL_OK
}

pub fn cellHttpCreateClient(id: u32) -> i32 {
    rc(with(|s| {
        if id == 0 {
            return Err(INVALID_PARAMETER);
        }
        let i = s
            .clients
            .iter()
            .position(Option::is_none)
            .ok_or(NO_MEMORY)?;
        s.clients[i] = Some(TIMEOUTS);
        settings::forget(i);
        guest::w32(id, i as u32);
        Ok(())
    }))
}

pub fn cellHttpDestroyClient(id: u32) -> i32 {
    rc(with(|s| {
        client(s, id)?;
        s.clients[id as usize] = None;
        for t in &mut s.transactions {
            if let Some(t) = t.take_if(|t| t.client == id as usize) {
                t.hang_up();
            }
        }
        Ok(())
    }))
}

/// Sets one of the client's timeouts, for the connections it opens from now on.
fn timeout(id: u32, set: impl FnOnce(&mut Timeouts)) -> i32 {
    rc(with(|s| client(s, id).map(set)))
}

/// Microseconds; 0 waits for ever.
pub fn cellHttpClientSetConnTimeout(id: u32, us: u64) -> i32 {
    timeout(id, |t| t.connect = us)
}

pub fn cellHttpClientSetSendTimeout(id: u32, us: u64) -> i32 {
    timeout(id, |t| t.send = us)
}

pub fn cellHttpClientSetRecvTimeout(id: u32, us: u64) -> i32 {
    timeout(id, |t| t.recv = us)
}

// ---- transactions ----

/// A guest string as text safe to put in a request line or header.
fn text(ea: u32, max: u32) -> String {
    let mut s = String::from_utf8_lossy(&guest::cstr(ea, max)).into_owned();
    s.retain(|c| c != '\r' && c != '\n');
    s
}

/// `uri` is a `CellHttpUri`: scheme, host, user name, password and path pointers, the port.
pub fn cellHttpCreateTransaction(id: u32, client_id: u32, method: u32, uri: u32) -> i32 {
    rc(with(|s| {
        if id == 0 || method == 0 || uri == 0 {
            return Err(INVALID_PARAMETER);
        }
        client(s, client_id)?;
        let i = s
            .transactions
            .iter()
            .position(Option::is_none)
            .ok_or(NO_MEMORY)?;
        let field = |at: u32, or: &str| match guest::r32(uri + at) {
            0 => or.to_owned(),
            ea => text(ea, 4096),
        };
        let tls = field(0, "http").eq_ignore_ascii_case("https");
        let port = match guest::r32(uri + 20) {
            0 if tls => 443,
            0 => 80,
            p => u16::try_from(p).map_err(|_| INVALID_PARAMETER)?,
        };
        let mut path = field(16, "/");
        if !path.starts_with('/') {
            path.insert(0, '/');
        }
        let request = Request {
            method: text(method, 16),
            tls,
            host: field(4, "unknown"),
            port,
            path,
            headers: settings::headers(client_id),
            content_length: None,
        };
        s.transactions[i] = Some(Arc::new(Transaction {
            client: client_id as usize,
            aborted: AtomicBool::new(false),
            socket: Mutex::new(None),
            work: Mutex::new(Exchange {
                request,
                stream: None,
                to_send: 0,
                pending: Vec::new(),
                response: None,
            }),
        }));
        guest::w32(id, i as u32);
        Ok(())
    }))
}

pub fn cellHttpDestroyTransaction(id: u32) -> i32 {
    rc(with(|s| {
        s.transactions
            .get_mut(id as usize)
            .and_then(Option::take)
            .ok_or(NOT_FOUND)
            .map(|t| t.hang_up())
    }))
}

/// Ends the transaction; a call blocked on it returns.
pub fn cellHttpAbortTransaction(id: u32) -> i32 {
    rc(transaction(id).map(|t| {
        t.aborted.store(true, Ordering::Release);
        t.hang_up();
    }))
}

pub fn cellHttpRequestSetContentLength(id: u32, length: u64) -> i32 {
    rc(transaction(id).map(|t| lock(&t.work).request.content_length = Some(length)))
}

/// `CellHttpHeader`: the name and value pointers.
pub fn cellHttpRequestAddHeader(id: u32, header: u32) -> i32 {
    rc(transaction(id).and_then(|t| {
        if header == 0 {
            return Err(INVALID_PARAMETER);
        }
        let (name, value) = (guest::r32(header), guest::r32(header + 4));
        if name == 0 || value == 0 {
            return Err(INVALID_PARAMETER);
        }
        lock(&t.work)
            .request
            .headers
            .push((text(name, 1024), text(value, 8192)));
        Ok(())
    }))
}

fn send(t: &Transaction, limits: Timeouts, buf: u32, size: u32) -> Result<(), i32> {
    let mut x = lock(&t.work);
    t.alive()?;
    let size = if buf == 0 { 0 } else { size };
    if x.to_send == 0 || x.stream.is_none() {
        // A new request (or the same one again) on a new connection.
        t.hang_up();
        x.pending.clear();
        x.response = None;
        let s = connect(&x.request, limits).ok_or(CONNECTION_FAILED)?;
        *lock(&t.socket) = s.try_clone().ok();
        t.alive()?; // aborted while connecting
        x.stream = Some(s);
        x.to_send = x.request.body_length().unwrap_or(0);
        let head = head(&x.request, size);
        if let Some(s) = &mut x.stream {
            s.write_all(head.as_bytes()).map_err(|_| SEND_FAILED)?;
        }
    }
    let mut at = 0;
    while at < size {
        let n = (size - at).min(STEP as u32);
        let part = guest::read(buf.wrapping_add(at), n);
        if let Some(s) = &mut x.stream {
            s.write_all(&part).map_err(|_| SEND_FAILED)?;
        }
        at += n;
    }
    x.to_send = x.to_send.saturating_sub(u64::from(size));
    Ok(())
}

/// Sends the request, or the next part of a body whose length was set beforehand.
pub fn cellHttpSendRequest(id: u32, buf: u32, size: u32, sent: u32) -> i32 {
    let found = transaction(id).and_then(|t| {
        let limits = with(|s| client(s, t.client as u32).copied())?;
        Ok((t, limits))
    });
    let (t, limits) = match found {
        Ok(f) => f,
        Err(e) => return e,
    };
    let mut r = send(&t, limits, buf, size);
    if r.is_err() {
        t.hang_up();
        lock(&t.work).stream = None;
        r = t.alive().and(r);
    }
    if sent != 0 {
        guest::w32(sent, if r.is_ok() && buf != 0 { size } else { 0 });
    }
    rc(r)
}

/// Fills `buf` as far as the body goes, returning the count and any error past it.
fn receive(t: &Transaction, buf: u32, size: u32) -> (u32, Result<(), i32>) {
    let mut x = lock(&t.work);
    let mut got = 0;
    let r = t.alive().and_then(|()| {
        x.read_head()?;
        while got < size {
            let part = x.body(((size - got) as usize).min(STEP))?;
            if part.is_empty() {
                break;
            }
            guest::write(buf.wrapping_add(got), &part);
            got += part.len() as u32;
        }
        Ok(())
    });
    (got, r)
}

/// Fills the buffer unless the body ends; 0 bytes is its end. With no buffer it only reads
/// the headers.
pub fn cellHttpRecvResponse(id: u32, buf: u32, size: u32, received: u32) -> i32 {
    let t = match transaction(id) {
        Ok(t) => t,
        Err(e) => return e,
    };
    let (got, r) = receive(&t, buf, if buf == 0 { 0 } else { size });
    if received != 0 {
        guest::w32(received, got);
    }
    // What did arrive is the title's; it meets the error on its next call.
    if got > 0 {
        CELL_OK
    } else {
        rc(t.alive().and(r))
    }
}

/// The response's headers, read now if they have not been.
fn response<T>(id: u32, f: impl FnOnce(&Response) -> Result<T, i32>) -> Result<T, i32> {
    let t = transaction(id)?;
    let mut x = lock(&t.work);
    t.alive()?;
    match x.read_head() {
        Ok(r) => f(r),
        Err(e) => t.alive().and(Err(e)),
    }
}

pub fn cellHttpResponseGetStatusCode(id: u32, code: u32) -> i32 {
    rc(response(id, |r| {
        if code == 0 {
            return Err(INVALID_PARAMETER);
        }
        guest::wi32(code, r.status);
        Ok(())
    }))
}

pub fn cellHttpResponseGetContentLength(id: u32, length: u32) -> i32 {
    rc(response(id, |r| {
        if length == 0 {
            return Err(INVALID_PARAMETER);
        }
        guest::write(length, &r.length.ok_or(NO_CONTENT_LENGTH)?.to_be_bytes());
        Ok(())
    }))
}

/// The `CellHttpHeader` array, then its strings, in the caller's pool. `required` is the size
/// it takes; with no pool only that is written.
pub fn cellHttpResponseGetAllHeaders(
    id: u32,
    headers: u32,
    items: u32,
    pool: u32,
    size: u32,
    required: u32,
) -> i32 {
    let put = |ea: u32, v: u32| {
        if ea != 0 {
            guest::w32(ea, v);
        }
    };
    rc(response(id, |r| {
        let (mut array, mut strings) = (Vec::new(), Vec::new());
        let base = pool.wrapping_add(r.headers.len() as u32 * 8);
        for s in r.headers.iter().flat_map(|(k, v)| [k, v]) {
            array.extend_from_slice(&base.wrapping_add(strings.len() as u32).to_be_bytes());
            strings.extend_from_slice(s);
            strings.push(0);
        }
        array.extend_from_slice(&strings);
        put(required, array.len() as u32);
        if pool == 0 || (size as usize) < array.len() {
            put(items, 0);
            return if pool == 0 { Ok(()) } else { Err(NO_BUFFER) };
        }
        guest::write(pool, &array);
        put(headers, pool);
        put(items, r.headers.len() as u32);
        Ok(())
    }))
}

#[cfg(test)]
mod tests;
