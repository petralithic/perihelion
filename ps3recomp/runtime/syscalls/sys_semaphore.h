/*
 * ps3recomp - Kernel semaphore syscalls (90-94, 114).
 *
 * Implemented in Rust: crates/runtime src/lv2/semaphore.rs. These are the
 * handlers lv2_register.c installs.
 */
#ifndef SYS_SEMAPHORE_H
#define SYS_SEMAPHORE_H

#include "lv2_syscall_table.h"
#include "../ppu/ppu_context.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int64_t sys_semaphore_create(ppu_context* ctx);
int64_t sys_semaphore_destroy(ppu_context* ctx);
int64_t sys_semaphore_wait(ppu_context* ctx);
int64_t sys_semaphore_trywait(ppu_context* ctx);
int64_t sys_semaphore_post(ppu_context* ctx);
int64_t sys_semaphore_get_value(ppu_context* ctx);

void sys_semaphore_init(lv2_syscall_table* tbl);

#ifdef __cplusplus
}
#endif

#endif /* SYS_SEMAPHORE_H */
