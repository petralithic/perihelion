/*
 * ps3recomp - the Win32 names C not ported yet still uses off Windows
 *
 * On Windows this is <windows.h>. Elsewhere it has the scalar types, interlocked
 * operations, locks, condition variables, clocks and events those files call,
 * and nothing they don't: it shrinks as they are ported and goes with the last.
 * The functions without a body here are Rust (crates/runtime/src/platform).
 *
 * Usable from C and C++.
 *
 * Win32's SRWLOCK and CONDITION_VARIABLE are pointer-sized, start as zero, and
 * are stored inline in a `void*` slot by several structs (spu_context). A
 * pthread object does not fit there, so here they are `void*` too: the real
 * object is allocated on first use and published into the slot with a
 * compare-exchange, then kept for the life of the process.
 *
 * LONG is 32 bits here as on Windows. `long` is not, on a 64-bit host: the
 * interlocked operations work at the width of the object they are given.
 */
#ifndef PS3RECOMP_WIN32_COMPAT_H
#define PS3RECOMP_WIN32_COMPAT_H

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else

#include <pthread.h>
#include <errno.h>
#include <limits.h>
#include <sched.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------------------
 * Scalar types and constants
 * -----------------------------------------------------------------------*/
#ifndef FALSE
#  define FALSE 0
#endif
#ifndef TRUE
#  define TRUE 1
#endif
#ifndef INFINITE
#  define INFINITE 0xFFFFFFFFu
#endif
#ifndef WINAPI
#  define WINAPI
#endif

typedef int                BOOL;
typedef uint32_t           DWORD;
typedef uint32_t           ULONG;
typedef int32_t            LONG;
typedef long long          LONGLONG;  /* long long, not int64_t: distinct from `long` everywhere */
typedef unsigned long long ULONGLONG;
typedef size_t             SIZE_T;
typedef void*              PVOID;
typedef void*              LPVOID;
typedef void*              HANDLE;
typedef const char*        LPCSTR;

typedef union {
    struct { DWORD LowPart; LONG HighPart; };
    struct { DWORD LowPart; LONG HighPart; } u;
    LONGLONG QuadPart;
} LARGE_INTEGER;

#define WAIT_OBJECT_0          0u
#define WAIT_TIMEOUT           258u

#define THREAD_PRIORITY_ABOVE_NORMAL  1
#define THREAD_PRIORITY_HIGHEST       2
#define THREAD_PRIORITY_TIME_CRITICAL 15

/* ---------------------------------------------------------------------------
 * The pthread object behind a void* slot, made on first use
 *
 * __atomic builtins rather than <stdatomic.h>, whose spellings are C only.
 * -----------------------------------------------------------------------*/
static inline void* ps3_lazy_obj(void** slot, size_t sz,
                                 void (*init)(void*))
{
    void* cur = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (cur) return cur;
    void* fresh = calloc(1, sz);
    if (!fresh) return NULL;
    init(fresh);
    void* expected = NULL;
    if (__atomic_compare_exchange_n(slot, &expected, fresh, 0 /* strong */,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
        return fresh;
    free(fresh);                 /* lost the race; use the winner's object */
    return expected;
}

/* Absolute CLOCK_REALTIME deadline `ms` from now, for pthread_cond_timedwait.
 * REALTIME rather than MONOTONIC because Darwin has no
 * pthread_condattr_setclock; a wall-clock step during a wait is the accepted
 * price of one code path on every host. */
static inline struct timespec ps3__deadline_ms(DWORD ms)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec  += (time_t)(ms / 1000u);
    ts.tv_nsec += (long)(ms % 1000u) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
    return ts;
}

/* ---------------------------------------------------------------------------
 * Interlocked operations and barriers
 *
 * Sequentially consistent, as the MSVC intrinsics are. Increment and Decrement
 * return the new value, the others the previous one. They take a pointer to
 * int, long or long long and work at that width: C selects with _Generic, C++
 * by overloading.
 * -----------------------------------------------------------------------*/
#define PS3__ILK_DEFINE(SUF, T) \
static inline T ps3__ilk_inc_##SUF(volatile T* t)            { return __atomic_add_fetch(t, 1, __ATOMIC_SEQ_CST); } \
static inline T ps3__ilk_dec_##SUF(volatile T* t)            { return __atomic_sub_fetch(t, 1, __ATOMIC_SEQ_CST); } \
static inline T ps3__ilk_xchg_##SUF(volatile T* t, T v)      { return __atomic_exchange_n(t, v, __ATOMIC_SEQ_CST); } \
static inline T ps3__ilk_and_##SUF(volatile T* t, T v)       { return __atomic_fetch_and(t, v, __ATOMIC_SEQ_CST); } \
static inline T ps3__ilk_or_##SUF(volatile T* t, T v)        { return __atomic_fetch_or(t, v, __ATOMIC_SEQ_CST); } \
static inline T ps3__ilk_cas_##SUF(volatile T* t, T x, T c)  \
{ __atomic_compare_exchange_n(t, &c, x, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); return c; }

PS3__ILK_DEFINE(i, int)          /* LONG */
PS3__ILK_DEFINE(l, long)
PS3__ILK_DEFINE(ll, long long)
#undef PS3__ILK_DEFINE

#ifdef __cplusplus
/* Overloads cannot carry C linkage, and this section sits inside extern "C". */
extern "C++" {
#define PS3__ILK_OVERLOADS(NAME, OP) \
static inline int       NAME(volatile int* t)       { return ps3__ilk_##OP##_i(t); } \
static inline long      NAME(volatile long* t)      { return ps3__ilk_##OP##_l(t); } \
static inline long long NAME(volatile long long* t) { return ps3__ilk_##OP##_ll(t); }
#define PS3__ILK_OVERLOADS2(NAME, OP) \
static inline int       NAME(volatile int* t, int v)             { return ps3__ilk_##OP##_i(t, v); } \
static inline long      NAME(volatile long* t, long v)           { return ps3__ilk_##OP##_l(t, v); } \
static inline long long NAME(volatile long long* t, long long v) { return ps3__ilk_##OP##_ll(t, v); }
PS3__ILK_OVERLOADS(InterlockedIncrement, inc)
PS3__ILK_OVERLOADS(InterlockedDecrement, dec)
PS3__ILK_OVERLOADS2(InterlockedExchange, xchg)
PS3__ILK_OVERLOADS2(InterlockedAnd, and)
PS3__ILK_OVERLOADS2(InterlockedOr, or)
static inline int       InterlockedCompareExchange(volatile int* t, int x, int c)                   { return ps3__ilk_cas_i(t, x, c); }
static inline long      InterlockedCompareExchange(volatile long* t, long x, long c)                { return ps3__ilk_cas_l(t, x, c); }
static inline long long InterlockedCompareExchange(volatile long long* t, long long x, long long c) { return ps3__ilk_cas_ll(t, x, c); }
#undef PS3__ILK_OVERLOADS
#undef PS3__ILK_OVERLOADS2
} /* extern "C++" */
#else /* C */
#define PS3__ILK_PICK(p, OP) _Generic((p), \
    volatile int*:       ps3__ilk_##OP##_i,  int*:       ps3__ilk_##OP##_i,  \
    volatile long*:      ps3__ilk_##OP##_l,  long*:      ps3__ilk_##OP##_l,  \
    volatile long long*: ps3__ilk_##OP##_ll, long long*: ps3__ilk_##OP##_ll)
#define InterlockedIncrement(p)            PS3__ILK_PICK((p), inc)((p))
#define InterlockedDecrement(p)            PS3__ILK_PICK((p), dec)((p))
#define InterlockedExchange(p, v)          PS3__ILK_PICK((p), xchg)((p), (v))
#define InterlockedAnd(p, v)               PS3__ILK_PICK((p), and)((p), (v))
#define InterlockedOr(p, v)                PS3__ILK_PICK((p), or)((p), (v))
#define InterlockedCompareExchange(p, x, c) PS3__ILK_PICK((p), cas)((p), (x), (c))
#endif
#define InterlockedExchange64        InterlockedExchange
#define InterlockedCompareExchange64 InterlockedCompareExchange

static inline PVOID InterlockedCompareExchangePointer(PVOID volatile* t, PVOID exchange, PVOID comparand)
{
    __atomic_compare_exchange_n(t, &comparand, exchange, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return comparand;
}

/* The intrinsic spellings are the same operations. */
#define _InterlockedIncrement    InterlockedIncrement
#define _InterlockedDecrement    InterlockedDecrement
#define _InterlockedExchange     InterlockedExchange
#define _InterlockedAnd          InterlockedAnd
#define _InterlockedOr           InterlockedOr

/* A full hardware fence. */
static inline void MemoryBarrier(void)     { __atomic_thread_fence(__ATOMIC_SEQ_CST); }

/* Spin hint: tells the core this is a wait loop, so it can back off rather
 * than burn the pipeline. Purely advisory -- doing nothing is correct, just
 * slower, which is why the fallback is empty rather than a syscall. */
static inline void YieldProcessor(void)
{
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

/* ---------------------------------------------------------------------------
 * SRW locks: a pthread_rwlock_t behind the slot
 * -----------------------------------------------------------------------*/
typedef void*  SRWLOCK;
#define SRWLOCK_INIT NULL

static inline void ps3__rwl_init(void* p) { pthread_rwlock_init((pthread_rwlock_t*)p, NULL); }
static inline pthread_rwlock_t* ps3_srw(SRWLOCK* l)
{ return (pthread_rwlock_t*)ps3_lazy_obj((void**)l, sizeof(pthread_rwlock_t), ps3__rwl_init); }

static inline void InitializeSRWLock(SRWLOCK* l)          { *l = NULL; }
static inline void AcquireSRWLockExclusive(SRWLOCK* l)    { pthread_rwlock_wrlock(ps3_srw(l)); }
static inline void ReleaseSRWLockExclusive(SRWLOCK* l)    { pthread_rwlock_unlock(ps3_srw(l)); }
static inline BOOL TryAcquireSRWLockExclusive(SRWLOCK* l) { return pthread_rwlock_trywrlock(ps3_srw(l)) == 0; }
/* aph: a try-lock that never creates the lock. A lock nobody has taken
 * yet has no holder to serialize with: FALSE, and no allocation. */
static inline BOOL ps3_try_acquire_srw_existing(SRWLOCK* l)
{
    pthread_rwlock_t* r = (pthread_rwlock_t*)__atomic_load_n((void**)l, __ATOMIC_ACQUIRE);
    return r && pthread_rwlock_trywrlock(r) == 0;
}
static inline void AcquireSRWLockShared(SRWLOCK* l)       { pthread_rwlock_rdlock(ps3_srw(l)); }
static inline void ReleaseSRWLockShared(SRWLOCK* l)       { pthread_rwlock_unlock(ps3_srw(l)); }

/* ---------------------------------------------------------------------------
 * Critical sections: a recursive mutex, as on Windows, stored inline
 * -----------------------------------------------------------------------*/
typedef struct {
    pthread_mutex_t m;
    int             initialised;
} CRITICAL_SECTION;

static inline void InitializeCriticalSection(CRITICAL_SECTION* cs)
{
    pthread_mutexattr_t a;
    pthread_mutexattr_init(&a);
    pthread_mutexattr_settype(&a, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&cs->m, &a);
    pthread_mutexattr_destroy(&a);
    cs->initialised = 1;
}
static inline void EnterCriticalSection(CRITICAL_SECTION* cs)    { pthread_mutex_lock(&cs->m); }
static inline void LeaveCriticalSection(CRITICAL_SECTION* cs)    { pthread_mutex_unlock(&cs->m); }
static inline void DeleteCriticalSection(CRITICAL_SECTION* cs)
{ if (cs->initialised) { pthread_mutex_destroy(&cs->m); cs->initialised = 0; } }

/* ---------------------------------------------------------------------------
 * Condition variables: pointer-sized slot; the object is a mutex, a condvar
 * and a generation counter.
 *
 * Win32 condition variables sleep against an SRW lock in either mode or a
 * critical section, and pthread_cond_wait only knows mutexes. So the wait does
 * not hand the caller's lock to pthread at all: it records the generation
 * under the object's own mutex, releases the caller's lock, sleeps until the
 * generation moves (or the deadline passes), then re-takes the caller's lock
 * in the mode it was held. Wake bumps the generation under the same mutex.
 * There is no lost wakeup: the caller holds its lock while the generation is
 * read, and a waker must hold that lock to change the predicate, so its bump
 * is ordered after the read. Spurious wakeups are allowed, as on Windows.
 * -----------------------------------------------------------------------*/
typedef void*  CONDITION_VARIABLE;
#define CONDITION_VARIABLE_INIT NULL

/* waiters: threads inside a sleep on it, counted under m. A wake with none
 * makes no pthread_cond call: Bionic's signal/broadcast always enters the
 * kernel (a futex wake) even with nobody waiting, and the SPU runtime wakes a
 * context's CV on every write to a line it has reserved -- 20,000+ times a
 * second between the main thread and the collision jobs on the Thor (v113
 * android.13 profile: those two lanes spent half their CPU in syscall()),
 * most often with the lane not asleep, and under the lock-line lock. */
typedef struct { pthread_mutex_t m; pthread_cond_t c; unsigned gen; unsigned waiters; } ps3_condvar;

static inline void ps3__cv_init(void* p)
{
    ps3_condvar* cv = (ps3_condvar*)p;
    pthread_mutex_init(&cv->m, NULL);
    pthread_cond_init(&cv->c, NULL);
    cv->gen = 0;
    cv->waiters = 0;
}
static inline ps3_condvar* ps3_cv(CONDITION_VARIABLE* c)
{ return (ps3_condvar*)ps3_lazy_obj((void**)c, sizeof(ps3_condvar), ps3__cv_init); }

static inline void InitializeConditionVariable(CONDITION_VARIABLE* c) { *c = NULL; }
/* A sleeper registers in `waiters` under m before it waits, so one that has
 * read the old generation is counted here; one that comes later reads the new
 * generation and does not sleep. The signal stays under m: v113-android.14
 * sent it after unlocking, and a thread that started to sleep in between took
 * a single wake meant for an older sleeper, which then slept to its timeout --
 * the game's audio chain hands off one-to-one dozens of times a block, and
 * its sound ran at 62% speed (owner, 2026-11-06: "everyone sounds drunk"). */
static inline void WakeConditionVariable(CONDITION_VARIABLE* c)
{
    ps3_condvar* cv = ps3_cv(c);
    if (!cv) return;
    pthread_mutex_lock(&cv->m);
    cv->gen++;
    if (cv->waiters) pthread_cond_signal(&cv->c);
    pthread_mutex_unlock(&cv->m);
}
/* aph: WakeAllConditionVariable for a waker that must never block. It
 * returns 0 without waking when a thread is entering or leaving a wait on the
 * variable right now (it holds the inner mutex), and allocates nothing: a
 * variable nobody has waited on has no waiter to wake. */
static inline BOOL ps3_try_wake_all_cv(CONDITION_VARIABLE* c)
{
    ps3_condvar* cv = (ps3_condvar*)__atomic_load_n((void**)c, __ATOMIC_ACQUIRE);
    if (!cv) return TRUE;
    if (pthread_mutex_trylock(&cv->m)) return FALSE;
    cv->gen++;
    pthread_cond_broadcast(&cv->c);
    pthread_mutex_unlock(&cv->m);
    return TRUE;
}
/* The broadcast goes out after m is released. Under m, every sleeper it woke ran straight into m still
 * held and slept again on the mutex: two more futex calls a wake (v113-android.18 call graph: the
 * collision lanes' pthread_mutex_unlock/lock syscalls). Safe for a broadcast, unlike .14's single
 * signal: everyone asleep when gen moved is still in the wait queue and gets it; a sleeper that came
 * after read the new gen, takes a spurious wake and sleeps again. */
static inline void WakeAllConditionVariable(CONDITION_VARIABLE* c)
{
    ps3_condvar* cv = ps3_cv(c);
    if (!cv) return;
    pthread_mutex_lock(&cv->m);
    cv->gen++;
    const unsigned w = cv->waiters;
    pthread_mutex_unlock(&cv->m);
    if (w) pthread_cond_broadcast(&cv->c);
}

/* The wait body, shared by the SRW and CS entry points. `unlock`/`relock`
 * are the caller's lock in the mode it holds it. */
static inline BOOL ps3__cv_sleep(ps3_condvar* cv, DWORD ms,
                                 void (*unlock)(void*), void (*relock)(void*), void* lock)
{
    if (!cv) return FALSE;
    pthread_mutex_lock(&cv->m);
    unsigned g = cv->gen;
    unlock(lock);
    int rc = 0;
    cv->waiters++;
    if (ms == INFINITE) {
        while (cv->gen == g && rc == 0) rc = pthread_cond_wait(&cv->c, &cv->m);
    } else {
        struct timespec ts = ps3__deadline_ms(ms);
        while (cv->gen == g && rc == 0) rc = pthread_cond_timedwait(&cv->c, &cv->m, &ts);
    }
    cv->waiters--;
    BOOL woke = (cv->gen != g);
    pthread_mutex_unlock(&cv->m);
    relock(lock);
    return woke;
}
static inline void ps3__srw_unlock_x(void* l) { ReleaseSRWLockExclusive((SRWLOCK*)l); }
static inline void ps3__srw_lock_x  (void* l) { AcquireSRWLockExclusive((SRWLOCK*)l); }
static inline void ps3__cs_unlock   (void* l) { LeaveCriticalSection((CRITICAL_SECTION*)l); }
static inline void ps3__cs_lock     (void* l) { EnterCriticalSection((CRITICAL_SECTION*)l); }

static inline BOOL SleepConditionVariableSRW(CONDITION_VARIABLE* c, SRWLOCK* l, DWORD ms, ULONG flags)
{
    (void)flags;   /* always 0: the lock is held exclusive */
    return ps3__cv_sleep(ps3_cv(c), ms, ps3__srw_unlock_x, ps3__srw_lock_x, l);
}
static inline BOOL SleepConditionVariableCS(CONDITION_VARIABLE* c, CRITICAL_SECTION* cs, DWORD ms)
{
    return ps3__cv_sleep(ps3_cv(c), ms, ps3__cs_unlock, ps3__cs_lock, cs);
}

#if defined(__ANDROID__)
/* A bounded SPU handoff can be shorter than Win32's millisecond wait unit.
 * QPC on this host is CLOCK_MONOTONIC nanoseconds; keep its original absolute
 * deadline through lock contention and spurious wakes. This Bionic entry point
 * is available on ARM64 from API 28 and works with our default-clock condvars.
 *
 * The SPU writers update their predicate before WakeAllConditionVariable, but
 * do not hold the caller's SRW lock. Recheck under the CV's internal mutex:
 * a notification just before we take that mutex must not be lost when we
 * snapshot its generation. The callback must not acquire another lock or
 * modify guest state. The caller retains its exclusive SRW lock on return. */
static inline BOOL ps3_android_sleep_cv_srw_until(
    CONDITION_VARIABLE* c, SRWLOCK* l, uint64_t deadline_ns,
    int (*ready)(void*), void* context)
{
    ps3_condvar* cv = ps3_cv(c);
    if (!cv) return FALSE;
    struct timespec deadline;
    deadline.tv_sec = (time_t)(deadline_ns / 1000000000ull);
    deadline.tv_nsec = (long)(deadline_ns % 1000000000ull);
    pthread_mutex_lock(&cv->m);
    unsigned generation = cv->gen;
    if (ready(context)) {
        pthread_mutex_unlock(&cv->m);
        return TRUE;
    }
    ReleaseSRWLockExclusive(l);
    int rc = 0;
    cv->waiters++;
    while (cv->gen == generation && rc == 0)
        rc = pthread_cond_timedwait_monotonic_np(&cv->c, &cv->m, &deadline);
    cv->waiters--;
    BOOL woke = (cv->gen != generation);
    pthread_mutex_unlock(&cv->m);
    AcquireSRWLockExclusive(l);
    return woke;
}
#endif

/* ---------------------------------------------------------------------------
 * Timing and threads
 * -----------------------------------------------------------------------*/
static inline unsigned long long ps3__mono_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (unsigned long long)ts.tv_sec * 1000000000ull + (unsigned long long)ts.tv_nsec;
}
static inline ULONGLONG GetTickCount64(void) { return ps3__mono_ns() / 1000000ull; }
static inline BOOL QueryPerformanceFrequency(LARGE_INTEGER* f) { f->QuadPart = 1000000000LL; return TRUE; }
static inline BOOL QueryPerformanceCounter  (LARGE_INTEGER* c) { c->QuadPart = (LONGLONG)ps3__mono_ns(); return TRUE; }

/* Hands the core over. Not sched_yield: on macOS that also lowers the caller's
 * priority for about 10 ms. */
void ps3_yield(void);
static inline void Sleep(DWORD ms)
{
    if (ms == 0) { ps3_yield(); return; }        /* Sleep(0) yields, as on Windows */
    struct timespec d = { (time_t)(ms / 1000u), (long)(ms % 1000u) * 1000000L };
    nanosleep(&d, NULL);
}
static inline BOOL  SwitchToThread(void)              { ps3_yield(); return TRUE; }

/* The kernel's thread id: logged or hashed only. */
static inline DWORD GetCurrentThreadId(void)
{
#if defined(__APPLE__)
    uint64_t tid = 0;
    pthread_threadid_np(NULL, &tid);
    return (DWORD)tid;
#elif defined(__linux__)
    /* Not gettid(3): that wrapper only appeared in glibc 2.30. */
    return (DWORD)syscall(SYS_gettid);
#else
    return (DWORD)(uintptr_t)pthread_self();
#endif
}
static inline HANDLE GetCurrentThread(void)    { return (HANDLE)(intptr_t)-2; }   /* pseudo-handle */

typedef DWORD (*PS3_THREAD_FN)(LPVOID);
/* Starts at once: no flags. A wait on the handle ends when the routine returns. */
HANDLE CreateThread(void* sa, SIZE_T stack, PS3_THREAD_FN fn, LPVOID arg, DWORD flags, DWORD* out_tid);
HANDLE CreateEventA(void* sa, BOOL manual_reset, BOOL initial_state, LPCSTR name);
BOOL   SetEvent(HANDLE h);
DWORD  WaitForSingleObject(HANDLE h, DWORD ms);
BOOL   CloseHandle(HANDLE h);
/* Linux and Android, for GetCurrentThread() only. */
BOOL   SetThreadPriority(HANDLE h, int priority);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* !_WIN32 */
#endif /* PS3RECOMP_WIN32_COMPAT_H */
