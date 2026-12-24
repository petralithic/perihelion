/*
 * ps3recomp - Reader-writer lock syscalls (120-125, 127, 148).
 *
 * Implemented in Rust: crates/runtime src/lv2/rwlock.rs. These are the
 * handlers lv2_register.c installs.
 */
#ifndef SYS_RWLOCK_H
#define SYS_RWLOCK_H

#include "lv2_syscall_table.h"
#include "../ppu/ppu_context.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int64_t sys_rwlock_create(ppu_context* ctx);
int64_t sys_rwlock_destroy(ppu_context* ctx);
int64_t sys_rwlock_rlock(ppu_context* ctx);
int64_t sys_rwlock_tryrlock(ppu_context* ctx);
int64_t sys_rwlock_runlock(ppu_context* ctx);
int64_t sys_rwlock_wlock(ppu_context* ctx);
int64_t sys_rwlock_trywlock(ppu_context* ctx);
int64_t sys_rwlock_wunlock(ppu_context* ctx);

void sys_rwlock_init(lv2_syscall_table* tbl);

#ifdef __cplusplus
}
#endif

#endif /* SYS_RWLOCK_H */
