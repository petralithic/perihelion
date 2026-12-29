//! Where the runtime's own guest memory starts. Alone in a file, as C++ tests define it themselves.

use std::sync::atomic::AtomicU32;

/// `uint32_t ppu_hle_inject_base` (`vm.h`): labels, the RSX's control registers and tables. A
/// port moves it before it runs guest code, when its title claims this range.
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static ppu_hle_inject_base: AtomicU32 = AtomicU32::new(0x2000_0000);
