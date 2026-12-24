/*
 * ps3_tprof -- an in-process sampling profile of chosen host threads.
 *
 * The profiler is Rust (Perihelion crates/runtime tprof.rs), which has the
 * switches (PS3_TPROF=<path>, PS3_TPROF_TRIGGER, PS3_TPROF_SECONDS,
 * PS3_TPROF_INTERVAL_US, PS3_TPROF_CAP, PS3_TPROF_PPU) and the output format.
 * macOS arm64 only; elsewhere both calls do nothing.
 */
#ifndef PS3EMU_PS3_TPROF_H
#define PS3EMU_PS3_TPROF_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Add the calling thread to the sampled set: kind 'S' (SPU) or 'P' (PPU), who
 * its id. A registered thread calls ps3_tprof_thread_exit() before it ends. */
void ps3_tprof_thread(char kind, uint32_t who);

/* Remove the calling thread before it ends, waiting out a sample in progress. */
void ps3_tprof_thread_exit(void);

#ifdef __cplusplus
}
#endif

#endif
