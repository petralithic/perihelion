/* audio_stretch.h -- pitch-preserving time stretch for the audio output (WSOLA).
 *
 * The stretcher is Rust now (crates/runtime/src/audio/stretch.rs): this keeps the names
 * cellAudio.c calls. A host that can't make the 187.5 blocks a second a PS3's SPU always makes
 * plays the sound it has a little longer, same pitch, instead of with holes; a stall carries
 * on from the sound just played and fades out if it goes on.
 *
 * The counters the 30 s report reads (fades, steps, stretched_steps, dry_steps, advanced, lagged) are copied
 * here after each pull. One thread only. */
#ifndef AUDIO_STRETCH_H
#define AUDIO_STRETCH_H

#define AST_FRAME 1024u                 /* samples per channel in a frame: 21 ms at 48 kHz */

typedef struct ps3_ast ps3_ast;
/* The same layout as crates/runtime/src/audio/stretch.rs's Stats. */
typedef struct {
    unsigned long long dry_steps, stretched_steps, steps, fades, advanced, lagged;
} ps3_ast_stats_t;

ps3_ast* ps3_ast_new(void);
void     ps3_ast_reset(ps3_ast* s);
void     ps3_ast_push(ps3_ast* s, const float* stereo, unsigned n);
void     ps3_ast_set_ratio(ps3_ast* s, double r);
double   ps3_ast_level(const ps3_ast* s);
int      ps3_ast_pull(ps3_ast* s, float* stereo, unsigned n);
void     ps3_ast_stats(const ps3_ast* s, ps3_ast_stats_t* out);

typedef struct {
    ps3_ast* h;
    unsigned long long dry_steps, stretched_steps, steps, fades, advanced, lagged;   /* as of the last pull */
} audio_stretch;

static inline void ast_sync(audio_stretch* s)
{
    ps3_ast_stats_t t;
    ps3_ast_stats(s->h, &t);
    s->dry_steps = t.dry_steps; s->stretched_steps = t.stretched_steps; s->steps = t.steps; s->fades = t.fades;
    s->advanced = t.advanced; s->lagged = t.lagged;
}
static inline void ast_init(audio_stretch* s)
{
    if (s->h) ps3_ast_reset(s->h); else s->h = ps3_ast_new();
    ast_sync(s);
}
/* Samples per channel waiting to be played, in time as they will sound at ratio 1. */
static inline double ast_level(const audio_stretch* s) { return ps3_ast_level(s->h); }
static inline void ast_push(audio_stretch* s, const float* stereo, unsigned n) { ps3_ast_push(s->h, stereo, n); }
static inline void ast_set_ratio(audio_stretch* s, double r) { ps3_ast_set_ratio(s->h, r); }
/* n samples per channel of output. 0 (and no output) before the first frame. */
static inline int ast_pull(audio_stretch* s, float* stereo, unsigned n)
{
    const int r = ps3_ast_pull(s->h, stereo, n);
    ast_sync(s);
    return r;
}

#endif /* AUDIO_STRETCH_H */
