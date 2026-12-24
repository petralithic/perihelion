//! cellHttpUtil: parsing and building URIs, percent escaping and form encoding.
//!
//! `CellHttpUri` is 28 bytes: five string pointers (scheme, host, user name, password, path),
//! the port and four reserved bytes, the layout cellHttpCreateTransaction reads. ParseUri puts
//! the strings in the caller's pool. The C library wrote a 2,708-byte struct of inline arrays
//! there instead, over whatever followed the title's 28 bytes, and cellHttp then read the
//! text as pointers.
//!
//! `required` is the size a buffer needs, the NUL included; with no buffer the calls only
//! report it.

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{CELL_OK, err, guest};

const INVALID_PARAM: i32 = err(0x8071_1001);
const NO_BUFFER: i32 = err(0x8071_1003);
const PARSE_FAILED: i32 = err(0x8071_1004);

/// The longest string read from the guest.
const MAX: u32 = 0x1_0000;

#[derive(Debug, PartialEq, Eq)]
struct Uri {
    scheme: Vec<u8>,
    host: Vec<u8>,
    user: Vec<u8>,
    password: Vec<u8>,
    /// The path and query as the request line wants them; never empty.
    path: Vec<u8>,
    port: u32,
}

fn default_port(scheme: &[u8]) -> u32 {
    if scheme.eq_ignore_ascii_case(b"https") {
        443
    } else if scheme.eq_ignore_ascii_case(b"http") {
        80
    } else {
        0
    }
}

/// `s` around its first `sep`, which is dropped.
fn split(s: &[u8], sep: u8) -> Option<(&[u8], &[u8])> {
    let i = s.iter().position(|&b| b == sep)?;
    Some((&s[..i], &s[i + 1..]))
}

/// `scheme://user:password@host:port/path?query`; a fragment is dropped (it is never sent).
/// `None` for a port that is not a number up to 65535.
fn parse(url: &[u8]) -> Option<Uri> {
    let url = split(url, b'#').map_or(url, |(u, _)| u);
    let (scheme, rest) = url
        .windows(3)
        .position(|w| w == b"://")
        .map_or((&b""[..], url), |i| (&url[..i], &url[i + 3..]));
    let end = rest
        .iter()
        .position(|b| matches!(b, b'/' | b'?'))
        .unwrap_or(rest.len());
    let (authority, tail) = rest.split_at(end);
    let (login, server) = authority
        .iter()
        .rposition(|&b| b == b'@')
        .map_or((&b""[..], authority), |i| {
            (&authority[..i], &authority[i + 1..])
        });
    let (user, password) = split(login, b':').unwrap_or((login, b""));
    let (host, port) = match server.iter().rposition(|&b| b == b':') {
        // A colon inside [::1] is part of the address.
        Some(i) if !server[i..].contains(&b']') => (&server[..i], &server[i + 1..]),
        _ => (server, &b""[..]),
    };
    let port = if port.is_empty() {
        default_port(scheme)
    } else {
        u32::from(std::str::from_utf8(port).ok()?.parse::<u16>().ok()?)
    };
    let mut path = tail.to_vec();
    if path.first() != Some(&b'/') {
        path.insert(0, b'/');
    }
    Some(Uri {
        scheme: scheme.to_vec(),
        host: host.to_vec(),
        user: user.to_vec(),
        password: password.to_vec(),
        path,
        port,
    })
}

fn escape(s: &[u8]) -> Vec<u8> {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = Vec::with_capacity(s.len());
    for &b in s {
        if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
            out.push(b);
        } else {
            out.extend_from_slice(&[b'%', HEX[usize::from(b >> 4)], HEX[usize::from(b & 15)]]);
        }
    }
    out
}

/// `%XX` to its byte; a `%` without two hex digits after it stays.
fn unescape(s: &[u8]) -> Vec<u8> {
    let hex = |b: u8| char::from(b).to_digit(16);
    let mut out = Vec::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        let code = match s[i..] {
            [b'%', h, l, ..] => hex(h).zip(hex(l)),
            _ => None,
        };
        if let Some((h, l)) = code {
            out.push((h << 4 | l) as u8);
            i += 3;
        } else {
            out.push(s[i]);
            i += 1;
        }
    }
    out
}

/// `bytes` to `out`, and their count to `required`. No `out` is a size query.
fn give(out: u32, size: u32, bytes: &[u8], required: u32) -> i32 {
    if out == 0 && required == 0 {
        return INVALID_PARAM;
    }
    if required != 0 {
        guest::w32(required, bytes.len() as u32);
    }
    if out == 0 {
        return CELL_OK;
    }
    if bytes.len() > size as usize {
        return NO_BUFFER;
    }
    guest::write(out, bytes);
    CELL_OK
}

fn terminated(mut s: Vec<u8>) -> Vec<u8> {
    s.push(0);
    s
}

pub fn cellHttpUtilParseUri(uri: u32, url: u32, pool: u32, size: u32, required: u32) -> i32 {
    if url == 0 || (pool == 0 && required == 0) || (pool != 0 && uri == 0) {
        return INVALID_PARAM;
    }
    let Some(u) = parse(&guest::cstr(url, MAX)) else {
        return PARSE_FAILED;
    };
    let mut strings = Vec::new();
    let mut fields = [0; 7];
    for (field, s) in fields
        .iter_mut()
        .zip([&u.scheme, &u.host, &u.user, &u.password, &u.path])
    {
        *field = pool.wrapping_add(strings.len() as u32);
        strings.extend_from_slice(s);
        strings.push(0);
    }
    fields[5] = u.port;
    let r = give(pool, size, &strings, required);
    if r == CELL_OK && pool != 0 {
        for (at, v) in (uri..).step_by(4).zip(fields) {
            guest::w32(at, v);
        }
    }
    r
}

pub fn cellHttpUtilEscapeUri(out: u32, size: u32, src: u32, len: u32, required: u32) -> i32 {
    if src == 0 {
        return INVALID_PARAM;
    }
    give(
        out,
        size,
        &terminated(escape(&guest::read(src, len))),
        required,
    )
}

/// The output is bytes, not a string: `required` is their count.
pub fn cellHttpUtilUnescapeUri(out: u32, size: u32, src: u32, required: u32) -> i32 {
    if src == 0 {
        return INVALID_PARAM;
    }
    give(out, size, &unescape(&guest::cstr(src, MAX)), required)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses() {
        let u = parse(b"https://me:pw@example.com:8443/a/b?q=1#frag").unwrap();
        assert_eq!(
            (&u.scheme[..], &u.host[..], u.port),
            (&b"https"[..], &b"example.com"[..], 8443)
        );
        assert_eq!(
            (&u.user[..], &u.password[..], &u.path[..]),
            (&b"me"[..], &b"pw"[..], &b"/a/b?q=1"[..])
        );
        let u = parse(b"http://example.com?q").unwrap();
        assert_eq!(
            (&u.host[..], &u.path[..], u.port),
            (&b"example.com"[..], &b"/?q"[..], 80)
        );
        // An @ or a colon after the host belongs to the path.
        let u = parse(b"https://h/x@y:z").unwrap();
        assert_eq!(
            (&u.host[..], &u.user[..], u.port),
            (&b"h"[..], &b""[..], 443)
        );
        assert_eq!(&parse(b"http://[::1]/").unwrap().host[..], b"[::1]");
        assert_eq!(parse(b"http://h:99999/"), None);
    }

    /// The C cleared 2,708 bytes at `uri` and left text where cellHttp reads pointers.
    #[test]
    fn a_parsed_uri_is_28_bytes_of_pointers() {
        guest::reset();
        guest::write(0x1000, &[0xEE; 0x1000]);
        guest::write(0x100, b"http://example.com/news\0");
        assert_eq!(cellHttpUtilParseUri(0, 0x100, 0, 0, 0x80), CELL_OK);
        let need = guest::r32(0x80);
        assert_eq!(need, 5 + 12 + 1 + 1 + 6);
        assert_eq!(
            cellHttpUtilParseUri(0x1000, 0x100, 0x3000, need - 1, 0),
            NO_BUFFER
        );
        assert_eq!(
            guest::r32(0x1000),
            0xEEEE_EEEE,
            "nothing written on failure"
        );
        assert_eq!(
            cellHttpUtilParseUri(0x1000, 0x100, 0x3000, need, 0),
            CELL_OK
        );
        let s = |at| guest::cstr(guest::r32(at), 64);
        assert_eq!(s(0x1000), b"http");
        assert_eq!(s(0x1004), b"example.com");
        assert_eq!((s(0x1008), s(0x100C)), (vec![], vec![]));
        assert_eq!(s(0x1010), b"/news");
        assert_eq!(guest::r32(0x1014), 80);
        assert_eq!(guest::read(0x1000 + 28, 64), [0xEE; 64]);
    }

    #[test]
    fn escapes_and_back() {
        guest::reset();
        guest::write(0x100, b"a b/\xFF~\0");
        assert_eq!(cellHttpUtilEscapeUri(0, 0, 0x100, 6, 0x80), CELL_OK);
        assert_eq!(guest::r32(0x80), 13);
        assert_eq!(cellHttpUtilEscapeUri(0x200, 12, 0x100, 6, 0), NO_BUFFER);
        assert_eq!(cellHttpUtilEscapeUri(0x200, 13, 0x100, 6, 0), CELL_OK);
        assert_eq!(guest::cstr(0x200, 64), b"a%20b%2F%FF~");
        assert_eq!(cellHttpUtilUnescapeUri(0x300, 64, 0x200, 0x80), CELL_OK);
        assert_eq!(
            (guest::read(0x300, 6), guest::r32(0x80)),
            (b"a b/\xFF~".to_vec(), 6)
        );
        assert_eq!(unescape(b"100%"), b"100%");
        assert_eq!(cellHttpUtilEscapeUri(0, 0, 0x100, 6, 0), INVALID_PARAM);
    }
}
