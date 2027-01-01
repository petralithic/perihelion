//! `sys_net` sockets on a console with no network: none opens, and every call on one finds a
//! descriptor that isn't open. Addresses are still turned into text and back.
//!
//! A call that fails answers `0x80010200 | errno`, the errno being BSD's, as this repository's
//! earlier C `sysNet` did.

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{err, guest};
use crate::lv2::cell::first;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::sync::atomic::AtomicU32;

const EBADF: i32 = err(0x8001_0200 | 9);
const ENETDOWN: i32 = err(0x8001_0200 | 50);

const AF_INET: i32 = 2;
const AF_INET6: i32 = 24;

macro_rules! fails {
    ($($name:ident => $answer:ident),* $(,)?) => {$(
        pub fn $name() -> i32 {
            static CALLS: AtomicU32 = AtomicU32::new(0);
            if first(&CALLS, 1) {
                println!(concat!("[sys_net] ", stringify!($name), ": no network (", stringify!($answer), ")"));
            }
            $answer
        }
    )*};
}

fails! {
    socket => ENETDOWN,
    accept => EBADF, bind => EBADF, connect => EBADF, listen => EBADF, recv => EBADF,
    recvfrom => EBADF, send => EBADF, sendto => EBADF, setsockopt => EBADF, shutdown => EBADF,
    socketclose => EBADF, socketselect => EBADF,
}

/// One to four numbers, decimal, octal (`0`) or hexadecimal (`0x`), the last filling the bytes
/// that are left.
fn parse(text: &str) -> Option<u32> {
    let number = |s: &str| {
        let (digits, radix) = match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            Some(hex) => (hex, 16),
            None if s.len() > 1 && s.starts_with('0') => (&s[1..], 8),
            None => (s, 10),
        };
        // `from_str_radix` takes a sign.
        if !digits.starts_with(|c: char| c.is_ascii_hexdigit()) {
            return None;
        }
        u32::from_str_radix(digits, radix).ok()
    };
    let parts: Vec<u32> = text.split('.').map(number).collect::<Option<_>>()?;
    let (&last, first) = parts.split_last()?;
    if first.len() > 3 || first.iter().any(|&p| p > 0xFF) {
        return None;
    }
    let room = 32 - 8 * first.len() as u32;
    if u64::from(last) >> room != 0 {
        return None;
    }
    let high = first.iter().fold(0_u64, |a, &p| (a << 8) | u64::from(p));
    Some(((high << room) | u64::from(last)) as u32)
}

/// The address in network order, which is the guest's own; `INADDR_NONE` for what is none.
pub fn inet_addr(text: u32) -> u32 {
    const INADDR_NONE: u32 = u32::MAX;
    if text == 0 {
        return INADDR_NONE;
    }
    std::str::from_utf8(&guest::cstr(text, 64))
        .ok()
        .and_then(parse)
        .unwrap_or(INADDR_NONE)
}

/// The text's address, or null for an unknown family or too little room.
pub fn inet_ntop(family: i32, address: u32, text: u32, size: u32) -> u32 {
    if address == 0 || text == 0 {
        return 0;
    }
    let shown = match family {
        AF_INET => Ipv4Addr::from(guest::r32(address)).to_string(),
        AF_INET6 => {
            let mut bytes = [0; 16];
            bytes.copy_from_slice(&guest::read(address, 16));
            Ipv6Addr::from(bytes).to_string()
        }
        _ => return 0,
    };
    if shown.len() >= size as usize {
        return 0;
    }
    guest::write(text, shown.as_bytes());
    guest::w8(text + shown.len() as u32, 0);
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_become_text_and_back() {
        for (text, want) in [
            ("127.0.0.1", Some(0x7F00_0001)),
            ("255.255.255.255", Some(u32::MAX)),
            ("0x7f.1", Some(0x7F00_0001)),
            ("10.010.258", Some(0x0A08_0102)),
            ("3232235777", Some(0xC0A8_0101)),
            ("256.1.1.1", None),
            ("1.2.3.256", None),
            ("1.2.3.4.5", None),
            ("1..2", None),
            ("+1.2.3.4", None),
            ("host", None),
            ("", None),
        ] {
            assert_eq!(parse(text), want, "{text}");
        }
        guest::reset();
        guest::write(0x100, b"192.168.1.20\0");
        guest::w32(0x200, inet_addr(0x100));
        assert_eq!(inet_ntop(AF_INET, 0x200, 0x300, 16), 0x300);
        assert_eq!(guest::cstr(0x300, 16), b"192.168.1.20");
        assert_eq!(
            inet_ntop(AF_INET, 0x200, 0x300, 12),
            0,
            "no room for the NUL"
        );
        assert_eq!(inet_ntop(1, 0x200, 0x300, 16), 0);
        assert_eq!(inet_addr(0), u32::MAX);
    }

    #[test]
    fn no_socket_opens() {
        assert_eq!(socket(), err(0x8001_0232));
        assert_eq!(connect(), err(0x8001_0209));
        assert!(socketselect() < 0);
    }

    #[test]
    fn the_names_are_the_ones_imported() {
        for (name, nid) in [
            ("socket", 0x9C05_6962),
            ("socketclose", 0x6DB6_E8CD),
            ("socketselect", 0x3F09_E20A),
            ("inet_addr", 0xDABB_C2C0),
            ("inet_ntop", 0xC98A_3146),
        ] {
            assert_eq!(crate::hle::nid(name.as_bytes()), nid, "{name}");
        }
    }
}
