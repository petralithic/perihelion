//! The lv2 kernel's synchronisation objects, moving here from ps3recomp's `runtime/syscalls`
//! and `runtime/ppu/ppu_sysprx.cpp` one piece at a time behind the same C handlers.

pub mod cell;
pub mod cond;
pub mod event_flag;
pub mod event_port;
pub mod event_queue;
#[cfg(test)]
mod event_tests;
pub mod fsync;
pub mod lwmutex;
pub mod mutex;
pub mod pins;
pub mod ppu_thread;
pub mod process;
pub mod rwlock;
pub mod semaphore;
#[cfg(test)]
mod sync_tests;
pub mod time;
