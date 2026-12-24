/*
 * ps3recomp - Kernel condition variable syscalls (105-110).
 *
 * Implemented in Rust: crates/runtime src/lv2/cond.rs. These are the
 * handlers lv2_register.c installs.
 */
#ifndef SYS_COND_H
#define SYS_COND_H

#include "sys_mutex.h"

#ifdef __cplusplus
extern "C" {
#endif

int64_t sys_cond_create(ppu_context* ctx);
int64_t sys_cond_destroy(ppu_context* ctx);
int64_t sys_cond_wait(ppu_context* ctx);
int64_t sys_cond_signal(ppu_context* ctx);
int64_t sys_cond_signal_all(ppu_context* ctx);
int64_t sys_cond_signal_to(ppu_context* ctx);

void sys_cond_init(lv2_syscall_table* tbl);

#ifdef __cplusplus
}
#endif

#endif /* SYS_COND_H */
