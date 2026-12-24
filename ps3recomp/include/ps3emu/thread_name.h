/*
 * ps3_thread_name: name the calling host thread ("ppu main", "spu <group>:0",
 * "audio mix", ...), so a debugger, a profiler or a per-thread CPU table can
 * tell the guest's PPU and SPU threads and the runtime's own threads apart.
 *
 * Windows only for now: SetThreadDescription (Windows 10 1607 and later) is
 * looked up at run time, so older systems just skip it. Elsewhere it does
 * nothing; pthread_setname_np needs _GNU_SOURCE on glibc before the first
 * pthread.h, which a header included this late cannot promise.
 */
#ifndef PS3EMU_THREAD_NAME_H
#define PS3EMU_THREAD_NAME_H

#include <stdarg.h>
#include <stdio.h>

#ifdef _WIN32
#include <windows.h>

static inline void ps3_thread_name(const char* fmt, ...)
{
    typedef HRESULT (WINAPI *set_desc_fn)(HANDLE, PCWSTR);
    static set_desc_fn set_desc;
    static int looked_up;
    if (!looked_up) {
        set_desc = (set_desc_fn)(void*)GetProcAddress(GetModuleHandleA("kernel32.dll"),
                                                      "SetThreadDescription");
        looked_up = 1;
    }
    if (!set_desc) return;
    char s[64];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(s, sizeof s, fmt, ap);
    va_end(ap);
    WCHAR w[64];
    int i = 0;
    for (; s[i] && i < 63; i++) w[i] = (WCHAR)(unsigned char)s[i];
    w[i] = 0;
    set_desc(GetCurrentThread(), w);
}
#else
/* Elsewhere the name goes to Perihelion's Rust runtime (crates/runtime/src/thread.rs), which
 * names the thread and, on Apple platforms unless PS3_THREAD_QOS=0, gives it a scheduling class
 * by its role. Weak: a build that doesn't link the Rust runtime (the C tests) just skips it.
 * Apple's linker refuses an undefined weak function unless told (-U); the tests' CMake does.
 * Port to do: the Windows branch above moves to the same Rust function. */
#ifdef __cplusplus
extern "C"
#endif
__attribute__((weak)) void ps3_host_thread_started(const char* name);

static inline void ps3_thread_name(const char* fmt, ...)
{
    if (!ps3_host_thread_started) return;
    char s[64];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(s, sizeof s, fmt, ap);
    va_end(ap);
    ps3_host_thread_started(s);
}
#endif

#endif /* PS3EMU_THREAD_NAME_H */
