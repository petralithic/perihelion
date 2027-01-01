/*
 * ps3recomp - on-screen touch controls, for the window's event loop
 *
 * Rust: crates/runtime/src/touch.rs, which a game's own controls plug into. Without any, they are
 * never active.
 */
#ifndef PS3RECOMP_TOUCH_CONTROLS_H
#define PS3RECOMP_TOUCH_CONTROLS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 when they are drawn and polled this frame. */
int  touch_controls_active(void);
/* SDL events from the window thread's loop. Ignores all but touches. */
union SDL_Event;
void touch_controls_event(const union SDL_Event* e);

#ifdef __cplusplus
}
#endif
#endif
