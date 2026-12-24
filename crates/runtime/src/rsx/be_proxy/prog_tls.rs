//! The draw engine's program record, which it hands the backend in three C `_Thread_local`
//! pointers (`rsx_draw_engine_cur_prog`, `_vp`, `_fp`) set around each `pipeline_create`.
//! Stable Rust has no extern thread-locals, so on aarch64 (Android, Linux, Apple) their
//! addresses come from the platform's own TLS access sequence, the one clang emits for C:
//! the render thread copies the record into a queued create and the worker sets it on its
//! own thread around the real call, as the C proxy did. Elsewhere [`QUEUED`] is false and a
//! create runs on the render thread after a sync.

/// `sizeof(rsx_prog_inputs)` (version 2), `sizeof(rsx_be_render_state)` (36 words and two
/// floats) and `sizeof(rsx_vertex_layout_plan)` (two words, a count, 16 attributes and 16
/// slots, padded to 4).
pub const PROG_INPUTS: usize = 304;
pub const RENDER_STATE: usize = 152;
pub const LAYOUT_PLAN: usize = 44;

pub const QUEUED: bool = cfg!(all(
    target_arch = "aarch64",
    any(
        target_os = "android",
        target_os = "linux",
        target_vendor = "apple"
    )
));

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "android", target_os = "linux")
))]
macro_rules! tls_addr {
    ($sym:literal) => {{
        let a: usize;
        // SAFETY: the general-dynamic TLS descriptor sequence for a C thread-local; the
        // resolver keeps every register but x0 and lr, and the C ABI clobbers cover more.
        unsafe {
            std::arch::asm!(
                concat!("adrp x0, :tlsdesc:", $sym),
                concat!("ldr x1, [x0, :tlsdesc_lo12:", $sym, "]"),
                concat!("add x0, x0, :tlsdesc_lo12:", $sym),
                concat!(".tlsdesccall ", $sym),
                "blr x1",
                "mrs x1, tpidr_el0",
                "add x0, x0, x1",
                out("x0") a,
                clobber_abi("C"),
            );
        }
        a as *mut *const u8
    }};
}

#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
macro_rules! tls_addr {
    ($sym:literal) => {{
        let a: usize;
        // SAFETY: the Mach-O thread-local variable sequence: the descriptor's thunk returns
        // the calling thread's address in x0 and keeps every other register.
        unsafe {
            std::arch::asm!(
                concat!("adrp x0, _", $sym, "@TLVPPAGE"),
                concat!("ldr x0, [x0, _", $sym, "@TLVPPAGEOFF]"),
                "ldr x1, [x0]",
                "blr x1",
                out("x0") a,
                clobber_abi("C"),
            );
        }
        a as *mut *const u8
    }};
}

/// The three pointers' addresses on the calling thread.
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "android", target_os = "linux", target_vendor = "apple")
))]
fn slots() -> [*mut *const u8; 3] {
    [
        tls_addr!("rsx_draw_engine_cur_prog"),
        tls_addr!("rsx_draw_engine_cur_vp"),
        tls_addr!("rsx_draw_engine_cur_fp"),
    ]
}

/// The calling thread's record: inputs, vertex program, fragment program.
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "android", target_os = "linux", target_vendor = "apple")
))]
pub fn get() -> [*const u8; 3] {
    // SAFETY: this thread's own C thread-locals, plain pointers.
    slots().map(|s| unsafe { s.read() })
}

/// Set the calling thread's record (nulls to clear it).
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "android", target_os = "linux", target_vendor = "apple")
))]
pub fn set(r: [*const u8; 3]) {
    for (s, v) in slots().into_iter().zip(r) {
        // SAFETY: as in `get`; only this thread reads them.
        unsafe { s.write(v) };
    }
}

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "android", target_os = "linux", target_vendor = "apple")
)))]
pub const fn get() -> [*const u8; 3] {
    [std::ptr::null(); 3]
}

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "android", target_os = "linux", target_vendor = "apple")
)))]
pub const fn set(_: [*const u8; 3]) {}

/// The record's payloads as the engine set them: inputs, and the vertex and fragment
/// program bytes unless fixed-function; nothing when there is no record or a program is
/// missing (the backend then records nothing either).
///
/// # Safety
///
/// `r` is the engine's current record on this thread (or nulls).
pub unsafe fn payloads<'a>(r: [*const u8; 3]) -> [&'a [u8]; 3] {
    let [i, vp, fp] = r;
    if i.is_null() {
        return [&[]; 3];
    }
    // SAFETY: the record is PROG_INPUTS bytes; version, fixed, vp_bytes, fp_bytes lead it.
    let all = unsafe { std::slice::from_raw_parts(i, PROG_INPUTS) };
    let w = |k: usize| u32::from_ne_bytes(all[k * 4..k * 4 + 4].try_into().unwrap_or([0; 4]));
    if w(1) != 0 {
        return [all, &[], &[]];
    }
    if vp.is_null() || fp.is_null() {
        return [&[]; 3];
    }
    // SAFETY: the engine's programs, vp_bytes and fp_bytes long.
    unsafe {
        [
            all,
            std::slice::from_raw_parts(vp, w(2) as usize),
            std::slice::from_raw_parts(fp, w(3) as usize),
        ]
    }
}
