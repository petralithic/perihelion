/*
 * ps3recomp - Sleep and time syscalls (141, 142, 144, 145, 147).
 *
 * Implemented in Rust: crates/runtime src/lv2/time.rs. The guest clocks beside
 * them are src/clock.rs, the wait style and thread placement src/cpu.rs, and
 * the event timeline src/timeline.rs.
 */
#ifndef SYS_TIMER_H
#define SYS_TIMER_H

#include "lv2_syscall_table.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Registers the sleep and time syscalls. */
void sys_timer_init(lv2_syscall_table* tbl);

#ifdef __cplusplus
}
#endif

#endif /* SYS_TIMER_H */
