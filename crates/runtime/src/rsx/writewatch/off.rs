//! WebAssembly: no page protection and no system watch, so there is never a [`Watch`].

use std::ffi::{c_uint, c_void};

pub enum Watch {}

#[allow(clippy::unused_self, reason = "the other hosts' interface")]
impl Watch {
    pub const fn start(_: *mut u8) -> Option<Self> {
        None
    }
    pub const fn poll(&self, _: usize) {
        match *self {}
    }
    pub const fn epoch(&self) -> u32 {
        match *self {}
    }
    pub const fn page_size(&self) -> u32 {
        match *self {}
    }
    pub const fn watched(&self, _: *const c_void, _: c_uint) -> bool {
        match *self {}
    }
    pub const fn written_since(&self, _: *const c_void, _: c_uint, _: u32) -> bool {
        match *self {}
    }
    pub const fn guest_written_since(&self, _: *const c_void, _: c_uint, _: u32) -> bool {
        match *self {}
    }
    pub const fn self_begin(&self, _: *const c_void, _: c_uint) {
        match *self {}
    }
    pub const fn self_end(&self, _: *const c_void, _: c_uint) {
        match *self {}
    }
    pub const fn written_now(&self, _: *const c_void, _: c_uint) {
        match *self {}
    }
    pub const fn host_write(&self, _: *const c_void, _: usize) {
        match *self {}
    }
    pub const fn host_write_begin(&self, _: *const c_void, _: usize) {
        match *self {}
    }
    pub const fn host_write_end(&self, _: *const c_void, _: usize) {
        match *self {}
    }
    pub const fn heap_span_mb(&self) -> u32 {
        match *self {}
    }
}
