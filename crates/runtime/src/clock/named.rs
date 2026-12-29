//! Two clocks under the names C calls. Alone in a file: C tests define `ps3_ms_now` themselves,
//! and only an object with nothing else in it stays out of their link.

/// `unsigned long long ps3_ms_now(void)`: [`super::ms`].
#[unsafe(no_mangle)]
pub extern "C" fn ps3_ms_now() -> u64 {
    super::ms()
}

/// `unsigned long long ps3_qpc_us(void)`: [`super::us`].
#[unsafe(no_mangle)]
pub extern "C" fn ps3_qpc_us() -> u64 {
    super::us()
}
