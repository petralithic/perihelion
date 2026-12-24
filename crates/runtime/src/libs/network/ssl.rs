//! cellSsl and cellHttps: start and stop, random numbers, and certificates that are never
//! there. No TLS connection is ever made.

#![allow(non_snake_case, reason = "the firmware's names")]

use crate::hle::{CELL_OK, err, guest};
use crate::libs::Lifecycle;

const SSL_NOT_INITIALIZED: i32 = err(0x8072_0101);
const SSL_ALREADY_INITIALIZED: i32 = err(0x8072_0102);
const SSL_INVALID_ARG: i32 = err(0x8072_0103);

const HTTPS_NOT_INITIALIZED: i32 = err(0x8071_1101);
const HTTPS_ALREADY_INITIALIZED: i32 = err(0x8071_1102);
const HTTPS_INVALID_ARGUMENT: i32 = err(0x8071_1103);

static SSL: Lifecycle = Lifecycle::new();
static HTTPS: Lifecycle = Lifecycle::new();

pub fn cellSslInit(_pool: u32, _size: u32) -> i32 {
    SSL.init(SSL_ALREADY_INITIALIZED)
}

pub fn cellSslEnd() -> i32 {
    if SSL.end() {
        CELL_OK
    } else {
        SSL_NOT_INITIALIZED
    }
}

/// No system certificates: none needed.
pub fn cellSslCertificateLoader(_flags: u64, _buffer: u32, _size: u32, required: u32) -> i32 {
    if required != 0 {
        guest::w32(required, 0);
    }
    CELL_OK
}

/// A fixed four-byte serial (01 00 00 01) when there is room for it.
pub fn cellSslCertGetSerialNumber(_cert: u32, serial: u32, size: u32) -> i32 {
    if serial == 0 || size == 0 {
        return SSL_INVALID_ARG;
    }
    if guest::r32(size) >= 4 {
        guest::write(serial, &[1, 0, 0, 1]);
        guest::w32(size, 4);
    }
    CELL_OK
}

pub fn cellSslCertGetPublicKey(_cert: u32, _key: u32, size: u32) -> i32 {
    if size != 0 {
        guest::w32(size, 0);
    }
    CELL_OK
}

/// Valid since the epoch...
pub fn cellSslCertGetNotBefore(_cert: u32, time: u32) -> i32 {
    if time == 0 {
        return SSL_INVALID_ARG;
    }
    guest::write(time, &0u64.to_be_bytes());
    CELL_OK
}

/// ...and for ever.
pub fn cellSslCertGetNotAfter(_cert: u32, time: u32) -> i32 {
    if time == 0 {
        return SSL_INVALID_ARG;
    }
    guest::write(time, &u64::MAX.to_be_bytes());
    CELL_OK
}

/// `size` bytes from the host's random source.
pub fn cellSslGetRandomNumber(buf: u32, size: u32) -> i32 {
    if buf == 0 || size == 0 {
        return SSL_INVALID_ARG;
    }
    let mut b = vec![0u8; size as usize];
    if getrandom::fill(&mut b).is_err() {
        // The C's stand-in when the host had none.
        for (i, v) in (0u32..).zip(&mut b) {
            *v = (i.wrapping_mul(37) + 13) as u8;
        }
    }
    guest::write(buf, &b);
    CELL_OK
}

pub fn cellHttpsInit(_count: u32, _list: u32) -> i32 {
    HTTPS.init(HTTPS_ALREADY_INITIALIZED)
}

pub fn cellHttpsEnd() -> i32 {
    if HTTPS.end() {
        CELL_OK
    } else {
        HTTPS_NOT_INITIALIZED
    }
}

// Nothing hands out an HTTPS handle, so every call on one finds none.

pub fn cellHttpsSetCACert(_handle: u32, _cert: u32, _size: u32, _kind: u32) -> i32 {
    HTTPS_INVALID_ARGUMENT
}

pub fn cellHttpsSetClientCert(
    _handle: u32,
    _cert: u32,
    _size: u32,
    _key: u32,
    _key_size: u32,
) -> i32 {
    HTTPS_INVALID_ARGUMENT
}

pub fn cellHttpsClearCerts(_handle: u32) -> i32 {
    HTTPS_INVALID_ARGUMENT
}

pub fn cellHttpsSetVerifyLevel(_handle: u32, _peer: u32, _host: u32) -> i32 {
    HTTPS_INVALID_ARGUMENT
}

pub fn cellHttpsGetCertInfo(_handle: u32, _info: u32) -> i32 {
    HTTPS_INVALID_ARGUMENT
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_numbers_land_in_guest_memory() {
        guest::reset();
        assert_eq!(cellSslGetRandomNumber(0x100, 64), CELL_OK);
        assert_ne!(guest::read(0x100, 64), vec![0; 64]);
        assert_eq!(guest::r32(0x140), 0, "nothing past the buffer");
        assert_eq!(cellSslGetRandomNumber(0, 4), SSL_INVALID_ARG);
        assert_eq!(cellSslGetRandomNumber(0x100, 0), SSL_INVALID_ARG);
    }

    #[test]
    fn certificates() {
        guest::reset();
        guest::w32(0x10, 8);
        assert_eq!(cellSslCertGetSerialNumber(0, 0x20, 0x10), CELL_OK);
        assert_eq!(guest::read(0x20, 4), [1, 0, 0, 1]);
        assert_eq!(guest::r32(0x10), 4);
        assert_eq!(cellSslCertGetNotAfter(0, 0x30), CELL_OK);
        assert_eq!(guest::read(0x30, 8), [0xFF; 8]);
        assert_eq!(cellSslCertGetNotBefore(0, 0), SSL_INVALID_ARG);
        assert_eq!(cellHttpsClearCerts(0), HTTPS_INVALID_ARGUMENT);
    }

    #[test]
    fn init_and_end() {
        assert_eq!(cellHttpsInit(0, 0), CELL_OK);
        assert_eq!(cellHttpsInit(0, 0), HTTPS_ALREADY_INITIALIZED);
        assert_eq!(cellHttpsEnd(), CELL_OK);
        assert_eq!(cellHttpsEnd(), HTTPS_NOT_INITIALIZED);
        assert_eq!(cellSslInit(0, 0), CELL_OK);
        assert_eq!(cellSslInit(0, 0), SSL_ALREADY_INITIALIZED);
        assert_eq!(cellSslEnd(), CELL_OK);
        assert_eq!(cellSslEnd(), SSL_NOT_INITIALIZED);
    }
}
