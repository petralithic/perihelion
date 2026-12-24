/*
 * ps3recomp - Kernel mutex syscalls (100-104).
 *
 * Implemented in Rust: crates/runtime src/lv2/mutex.rs. These are the
 * handlers lv2_register.c installs.
 */
#ifndef SYS_MUTEX_H
#define SYS_MUTEX_H

#include "lv2_syscall_table.h"
#include "../ppu/ppu_context.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Protocol types (also used by semaphores, rwlocks and event queues) */
#define SYS_SYNC_FIFO             0x1
#define SYS_SYNC_PRIORITY         0x2
#define SYS_SYNC_PRIORITY_INHERIT 0x3

/* Mutex attribute `recursive` values */
#define SYS_SYNC_RECURSIVE        0x10
#define SYS_SYNC_NOT_RECURSIVE    0x20

int64_t sys_mutex_create(ppu_context* ctx);
int64_t sys_mutex_destroy(ppu_context* ctx);
int64_t sys_mutex_lock(ppu_context* ctx);
int64_t sys_mutex_trylock(ppu_context* ctx);
int64_t sys_mutex_unlock(ppu_context* ctx);

void sys_mutex_init(lv2_syscall_table* tbl);

#ifdef __cplusplus
}
#endif

#endif /* SYS_MUTEX_H */
