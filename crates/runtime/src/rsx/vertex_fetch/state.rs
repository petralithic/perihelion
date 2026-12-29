//! One attribute of one vertex from [`State`], for the Vulkan backend's vtable path (once
//! `libs/video/rsx_vertex_fetch.c`). The draw engine converts whole draws with [`super::Plan`];
//! both decode elements with [`super::decode_element`].

use std::ffi::c_int;

use super::{DEFAULT, FLOAT, attrib_size, decode_element, freq_plain};
use crate::rsx::state::State;

impl State {
    /// Attribute `idx` of vertex `vi`. A disabled array, one with no stride, or one that
    /// `guest` has no bytes for feeds the constant register (`VERTEX_DATA4F_M`), as the
    /// hardware does: black in its place multiplied a texture away. Components an enabled
    /// array lacks are (0, 0, 0, 1), whatever the register holds: a zero w on a three-component
    /// position clips every vertex.
    ///
    /// `guest(local, offset, bytes)` is the host address of `bytes` readable bytes, or null.
    /// Bit 31 of the array offset picks the memory. It is resolved as that memory only: asking
    /// the IO table first for a local array read empty main memory wherever the two number
    /// spaces overlap.
    ///
    /// # Safety
    ///
    /// `guest` returns null or as many readable bytes as asked.
    unsafe fn attrib(
        &self,
        idx: usize,
        vi: u32,
        guest: impl FnOnce(bool, u32, u32) -> *const u8,
    ) -> [f32; 4] {
        let (Some(a), Some(&constant)) =
            (self.vertex_attribs.get(idx), self.vertex_data4f.get(idx))
        else {
            return DEFAULT;
        };
        if a.enabled == 0 || a.stride == 0 {
            return constant;
        }
        // The divisor: a per-instance array advances once every `frequency` vertices, and a
        // MODULO one (the instanced mesh) repeats every `frequency`.
        let modulo = (self.frequency_divider_op >> idx) & 1;
        let element = match (freq_plain(a.frequency, modulo), modulo) {
            (true, _) => vi,
            (false, 0) => vi / a.frequency,
            (false, _) => vi % a.frequency,
        };
        let offset = (a.offset & 0x7FFF_FFFF).wrapping_add(element.wrapping_mul(a.stride));
        // A type the hardware does not have reads as floats.
        let ty = if (1..=7).contains(&a.ty) { a.ty } else { FLOAT };
        let size = a.size.min(4);
        let p = guest(a.offset >> 31 == 0, offset, attrib_size(ty, size));
        if p.is_null() {
            return constant;
        }
        // SAFETY: `guest` gave attrib_size(ty, size) bytes.
        unsafe { decode_element(ty, size, p) }.unwrap_or(constant)
    }
}

unsafe extern "C" {
    /// The guest address of an RSX offset (`cellGcmSys.c`); `local` 0 is main memory.
    fn cellGcmResolveLocated(local: c_int, offset: u32) -> u32;
}

/// `void rsx_fetch_attrib(const rsx_state* st, int idx, u32 vi, float out[4])`:
/// [`State::attrib`] from guest memory. An index past the 16 attributes gives (0, 0, 0, 1).
///
/// # Safety
///
/// `st` is a live `rsx_state` and `out` 4 writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_fetch_attrib(st: *const State, idx: c_int, vi: u32, out: *mut f32) {
    let guest = |local: bool, offset: u32, bytes: u32| {
        // SAFETY: reads the IO table.
        let ea = unsafe { cellGcmResolveLocated(c_int::from(local), offset) };
        crate::vm::host(ea, bytes).cast_const()
    };
    // SAFETY: the caller's contract; `guest` gives addresses inside the guest space.
    unsafe {
        let v = (*st).attrib(usize::try_from(idx).unwrap_or(usize::MAX), vi, guest);
        out.cast::<[f32; 4]>().write_unaligned(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rsx::state::Attrib;

    const REG: [f32; 4] = [9.0, 8.0, 7.0, 6.0];

    fn with(a: Attrib) -> Box<State> {
        let mut s = State::boxed();
        s.vertex_attribs[2] = a;
        s.vertex_data4f[2] = REG;
        s
    }

    fn array(ty: u32, size: u32, stride: u32) -> Attrib {
        Attrib {
            ty,
            size,
            stride,
            enabled: 1,
            ..Attrib::default()
        }
    }

    /// The attribute read from `mem`, and what was asked of the guest.
    fn read(s: &State, vi: u32, mem: &[u8]) -> ([f32; 4], Option<(bool, u32, u32)>) {
        let mut asked = None;
        // SAFETY: the closure checks the range against `mem`.
        let v = unsafe {
            s.attrib(2, vi, |local, off, n| {
                asked = Some((local, off, n));
                mem.get(off as usize..(off + n) as usize)
                    .map_or(std::ptr::null(), <[u8]>::as_ptr)
            })
        };
        (v, asked)
    }

    /// A compressed normal is one component by its size field. The C filled the "missing" y and
    /// z with 0 after decoding all three.
    #[test]
    fn a_compressed_normal_keeps_y_and_z() {
        let w: u32 = 0x3FF | (0x400 << 11) | (0x1FF << 22);
        let (v, _) = read(&with(array(6, 1, 4)), 0, &w.to_be_bytes());
        assert_eq!(v, [1.0, -1024.0 / 1023.0, 1.0, 1.0]);
    }

    #[test]
    fn the_constant_register_feeds_what_has_no_array() {
        for a in [
            Attrib {
                enabled: 0,
                ..array(2, 3, 12)
            },
            array(2, 3, 0),
        ] {
            assert_eq!(read(&with(a), 1, &[0; 64]), (REG, None));
        }
        // Past the end of memory: the C read whatever host memory followed the guest's.
        assert_eq!(read(&with(array(2, 4, 16)), 4, &[0; 64]).0, REG);
        // SAFETY: never asked.
        let past = unsafe { State::boxed().attrib(16, 0, |_, _, _| unreachable!()) };
        assert_eq!(past, DEFAULT);
    }

    #[test]
    fn missing_components_are_0_0_0_1() {
        let mem: Vec<u8> = [1.5f32, 2.5].iter().flat_map(|f| f.to_be_bytes()).collect();
        assert_eq!(read(&with(array(2, 2, 8)), 0, &mem).0, [1.5, 2.5, 0.0, 1.0]);
        assert_eq!(read(&with(array(2, 1, 4)), 1, &mem).0, [2.5, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn the_divisor_and_the_memory_bit() {
        let mem = [0u8; 4096];
        let at = |frequency, op, offset, vi| {
            let mut s = with(Attrib {
                frequency,
                offset,
                ..array(7, 4, 4)
            });
            s.frequency_divider_op = op;
            read(&s, vi, &mem).1
        };
        assert_eq!(at(0, 0, 0, 7), Some((true, 28, 4)));
        assert_eq!(at(1, 0, 0, 7), Some((true, 28, 4)));
        assert_eq!(at(3, 0, 0, 7), Some((true, 8, 4)));
        assert_eq!(at(3, 1 << 2, 0, 7), Some((true, 4, 4)));
        assert_eq!(at(1, 1 << 2, 0, 7), Some((true, 0, 4)));
        // Another attribute's MODULO bit is not this one's.
        assert_eq!(at(3, !(1 << 2), 0x8000_0010, 7), Some((false, 0x18, 4)));
    }
}
