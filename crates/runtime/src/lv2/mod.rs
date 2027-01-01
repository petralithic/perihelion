//! The lv2 kernel's synchronisation objects, moving here from ps3recomp's `runtime/syscalls`
//! one piece at a time behind the same C handlers.

pub mod cell;
pub mod cond;
pub mod event_flag;
pub mod event_port;
pub mod event_queue;
#[cfg(test)]
mod event_tests;
pub mod lwcond;
pub mod lwmutex;
pub mod memory;
pub mod mutex;
pub mod pins;
pub mod ppu_thread;
pub mod process;
pub mod rwlock;
pub mod semaphore;
pub mod spu_calls;
pub mod spu_group;
#[cfg(test)]
mod spu_group_tests;
pub mod spu_image;
#[cfg(test)]
mod sync_tests;
pub mod syscalls;
pub mod time;
pub mod timer;
pub mod tty;
