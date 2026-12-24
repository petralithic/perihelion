//! What the dispatcher calls outside itself: guest memory, the GCM pump, the
//! PRX bridge and the stack dumps, all in the per-game scaffold or the C
//! runtime. Tests swap in [`test`], which records what was called.

use crate::ppu::context::PpuContext;

#[cfg(not(test))]
pub use real::*;
#[cfg(test)]
pub use test::*;

#[cfg(not(test))]
mod real {
    use super::PpuContext;
    use std::ffi::c_char;

    unsafe extern "C" {
        fn vm_read32(a: u64) -> u32;
        #[link_name = "vm_write64"]
        fn c_vm_write64(a: u64, v: u64);
        fn ppu_gcm_pump();
        fn ps3_indirect_call(ctx: *mut PpuContext);
        fn ppu_dump_guest_stack(ctx: *mut PpuContext, tag: *const c_char);
        fn ppu_hle_register_all();
    }

    #[inline]
    pub fn read32(a: u32) -> u32 {
        // SAFETY: the scaffold's accessor takes any guest address.
        unsafe { vm_read32(u64::from(a)) }
    }

    #[inline]
    pub fn write64(a: u64, v: u64) {
        // SAFETY: as `read32`.
        unsafe { c_vm_write64(a, v) }
    }

    #[inline]
    pub fn gcm_pump() {
        // SAFETY: called on a guest thread, as the C dispatcher did.
        unsafe { ppu_gcm_pump() }
    }

    pub use crate::ppu::prx::export as prx_export;

    pub fn indirect_call(ctx: *mut PpuContext) {
        // SAFETY: `ctx` is a live context with ctr set to a registered guest function.
        unsafe { ps3_indirect_call(ctx) }
    }

    #[cold]
    pub fn dump_stack(ctx: *mut PpuContext, tag: &std::ffi::CStr) {
        // SAFETY: diagnostics over a live context.
        unsafe { ppu_dump_guest_stack(ctx, tag.as_ptr()) }
    }

    #[cold]
    pub fn register_generated() {
        // SAFETY: the generated unit only calls ps3_hle_register.
        unsafe { ppu_hle_register_all() }
    }
}

#[cfg(test)]
pub mod test {
    use super::PpuContext;
    use std::cell::RefCell;
    use std::ffi::CStr;

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum Ev {
        Write64(u64, u64),
        Pump,
        Indirect(u64, u64, u64),
    }

    thread_local! {
        pub static LOG: RefCell<Vec<Ev>> = const { RefCell::new(Vec::new()) };
        pub static PRX: RefCell<Vec<(u32, u32)>> = const { RefCell::new(Vec::new()) };
        pub static MEM: RefCell<Vec<(u32, u32)>> = const { RefCell::new(Vec::new()) };
    }

    fn push(e: Ev) {
        LOG.with(|l| l.borrow_mut().push(e));
    }

    pub fn take() -> Vec<Ev> {
        LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }

    pub fn read32(a: u32) -> u32 {
        MEM.with(|m| m.borrow().iter().find(|e| e.0 == a).map_or(0, |e| e.1))
    }
    pub fn write64(a: u64, v: u64) {
        push(Ev::Write64(a, v));
    }
    pub fn gcm_pump() {
        push(Ev::Pump);
    }
    pub fn prx_export(nid: u32) -> u32 {
        PRX.with(|p| p.borrow().iter().find(|e| e.0 == nid).map_or(0, |e| e.1))
    }
    pub fn indirect_call(ctx: *mut PpuContext) {
        // SAFETY: tests pass a live context.
        let c = unsafe { &mut *ctx };
        push(Ev::Indirect(c.ctr, c.gpr[2], c.gpr[1]));
        c.gpr[3] = 0x77;
    }
    pub fn dump_stack(_ctx: *mut PpuContext, _tag: &CStr) {}
    pub fn register_generated() {}
}
