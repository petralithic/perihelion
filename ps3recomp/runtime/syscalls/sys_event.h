/*
 * ps3recomp - Event queue, port and flag syscalls (82-87, 118, 128-139).
 *
 * Implemented in Rust: crates/runtime src/lv2/event_queue.rs, event_port.rs and
 * event_flag.rs. These are what the C libraries and lv2_register.c call.
 */
#ifndef SYS_EVENT_H
#define SYS_EVENT_H

#include "lv2_syscall_table.h"
#include "../ppu/ppu_context.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Queue ids are 1 to this (event_queue.rs MAX). */
#define SYS_EVENT_QUEUE_MAX  128

int64_t sys_event_flag_set(ppu_context* ctx);

/* Queues an event: 0, -1 when the queue is full, -2 when there is no such queue. */
int sys_event_queue_push_by_id(uint32_t queue_id,
                               uint64_t source, uint64_t data1,
                               uint64_t data2,  uint64_t data3);

/* The queue with that IPC key, or 0. */
uint32_t sys_event_find_queue_by_key(uint64_t key);

/* A queue a library makes for the game (cellAudioCreateNotifyEventQueue); 0 when none is free. */
uint32_t sys_event_queue_create_direct(uint64_t key, int32_t size);

/* Registers the queue, port and flag syscalls. */
void sys_event_init(lv2_syscall_table* tbl);

#ifdef __cplusplus
}
#endif

#endif /* SYS_EVENT_H */
