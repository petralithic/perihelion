/* A lock-line wake deferred to the unlock can still be running on another
 * thread when the context it names unregisters. spu_coh_unregister has to wait
 * for that wake before the caller frees the context (job contexts live on the
 * job's stack). Here the wake is slow, notifiers keep breaking the context's
 * reservation, and each context is poisoned and freed right after unregister:
 * a wake that outlived it sees the poison, or AddressSanitizer reports it. */
#include <assert.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../spu_coherency.c"

static atomic_int s_wakes;

void spu_ch_wake(spu_context* ctx)
{
    const uint32_t id = __atomic_load_n(&ctx->spu_id, __ATOMIC_RELAXED);
    struct timespec t = { 0, 20000 };   /* a slow wake: 20 us */
    nanosleep(&t, NULL);
    assert(__atomic_load_n(&ctx->spu_id, __ATOMIC_RELAXED) == id);   /* still the live context */
    atomic_fetch_add_explicit(&s_wakes, 1, memory_order_relaxed);
}

#define LINE 0x10000u
static atomic_int s_stop;

static void* notifier(void* unused)
{
    (void)unused;
    while (!atomic_load_explicit(&s_stop, memory_order_acquire)) {
        spu_lockline_lock();
        spu_coh_notify_write(LINE);
        spu_lockline_unlock();
    }
    return NULL;
}

int main(void)
{
    pthread_t notifiers[2];
    for (int i = 0; i < 2; ++i) assert(pthread_create(&notifiers[i], NULL, notifier, NULL) == 0);
    for (unsigned i = 0; i < 2000; ++i) {
        spu_context* c = (spu_context*)malloc(sizeof(spu_context));
        assert(c);
        spu_context_init(c, i + 1);
        spu_lockline_lock();
        spu_coh_reserve(c, LINE);
        spu_lockline_unlock();
        assert(spu_coh_reserve_fast(c, LINE));
        for (int k = 0; k < 100 && __atomic_load_n(&c->resv_valid, __ATOMIC_RELAXED); ++k) sched_yield();
        spu_coh_unregister(c);
        assert(__atomic_load_n(&c->ll_wake_refs, __ATOMIC_ACQUIRE) == 0);
        memset(c, 0xA5, sizeof(*c));
        free(c);
    }
    atomic_store_explicit(&s_stop, 1, memory_order_release);
    for (int i = 0; i < 2; ++i) assert(pthread_join(notifiers[i], NULL) == 0);
    assert(atomic_load(&s_wakes) > 0);
    printf("unregister waited for %d deferred wakes over 2000 contexts\n", atomic_load(&s_wakes));
    return 0;
}
