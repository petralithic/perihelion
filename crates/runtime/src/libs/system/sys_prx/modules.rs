//! Loading firmware or title modules (PRX) at run time. Only modules lifted ahead of time run
//! here, and the port loads those before the title starts.

use crate::hle::{CELL_ENOENT, CELL_OK, guest};

fn missing(path: u32) -> i32 {
    let path = if path == 0 {
        Vec::new()
    } else {
        guest::cstr(path, 1024)
    };
    println!(
        "[sysPrxForUser] module '{}' can't be loaded at run time: no such file",
        String::from_utf8_lossy(&path)
    );
    CELL_ENOENT
}

/// `(path, flags, options)`.
pub fn sys_prx_load_module(path: u32, _flags: u64, _options: u32) -> i32 {
    missing(path)
}

/// `(path, container, flags, options)`.
pub fn sys_prx_load_module_on_memcontainer(
    path: u32,
    _container: u32,
    _flags: u64,
    _options: u32,
) -> i32 {
    missing(path)
}

/// The title's start-up code offers the libraries it exports to modules loaded later. There
/// are none, so nobody ever asks for them.
pub fn sys_prx_register_library(library: u32) -> i32 {
    println!("[sysPrxForUser] library at 0x{library:08X} registered; no module will use it");
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_module_loads_at_run_time() {
        guest::reset();
        guest::write(0x100, b"/dev_flash/x.sprx\0");
        assert_eq!(sys_prx_load_module(0x100, 0, 0), CELL_ENOENT);
        assert_eq!(sys_prx_load_module_on_memcontainer(0, 0, 0, 0), CELL_ENOENT);
    }
}
