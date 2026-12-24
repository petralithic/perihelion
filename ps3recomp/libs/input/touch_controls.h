/*
 * ps3recomp - on-screen touch controls, for rsx_vulkan_backend.c's overlay and event loop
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

enum { TC_SHAPE_CROSS, TC_SHAPE_CIRCLE, TC_SHAPE_SQUARE, TC_SHAPE_TRIANGLE,
       TC_SHAPE_UP, TC_SHAPE_DOWN, TC_SHAPE_LEFT, TC_SHAPE_RIGHT,
       TC_SHAPE_PILL, TC_SHAPE_STICK,
       TC_SHAPE_FIRE /* fire (R1) and, dragged, the camera: aim while shooting with one thumb */,
       TC_SHAPE_RSTICK /* the right stick, left of the face buttons */ };

typedef struct {
    float    x, y;      /* centre, normalised (x of width, y of height)  */
    float    r;         /* radius as a fraction of the frame HEIGHT      */
    int      shape;
    uint16_t mask;      /* CELL_PAD_CTRL_* bit (0 for the sticks)        */
} tc_button;

/* 1 when the overlay should be drawn this frame. */
int  touch_controls_active(void);
/* The layout; returns the count. Same array every call. */
int  touch_controls_layout(const tc_button** out);
/* Bitmask of layout indices currently pressed, and the left stick (anchor and
 * thumb, normalised; valid when *active). */
void touch_controls_shown(uint32_t* pressed, int* active, float* ax, float* ay, float* tx, float* ty);
/* Where the frame is on the screen (normalised x0,y0-x1,y1) and its shape
 * there (width / height in pixels). Touches are mapped into it. */
void touch_controls_set_frame(float x0, float y0, float x1, float y1, float aspect);
/* The overlay's opacity, 0.05-1. */
float touch_controls_opacity(void);
/* The picture a button of the layout is drawn with (the host UI draws it), or
 * -1: the overlay draws its shape. */
int touch_controls_icon(const tc_button* k);
/* SDL events from the window thread's loop. Ignores all but touches. */
union SDL_Event;
void touch_controls_event(const union SDL_Event* e);

#ifdef __cplusplus
}
#endif
#endif
