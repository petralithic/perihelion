/*
 * ps3recomp - host settings menu and on-screen display (ACIT)
 *
 * The in-game "Settings" overlay a PC port is expected to have: display mode
 * (windowed / borderless / exclusive fullscreen), window size, VSync, aspect
 * ratio, upscaling filter and sharpness, brightness, internal resolution,
 * texture filtering and an FPS counter (F3 cycles it). Opened with F1 or Esc on the
 * keyboard, the PS / Guide button or the touchpad on a controller, or L3+R3
 * pressed together. F11 or Alt+Enter toggles fullscreen at any time.
 *
 * Split in two:
 *   - this module (platform-neutral C + SDL2): the option values, loading
 *     them from the environment (settings.txt is loaded into it at start) and
 *     writing them back to the file named by APH_SETTINGS_FILE, input,
 *     window-mode changes, the font atlas (CPU side) and the menu layout as a
 *     list of textured, coloured quads in screen pixels.
 *   - the Vulkan backend: the GPU side -- the atlas texture, the pass that
 *     draws those quads, the upscaling/letterbox pass, present mode and the
 *     sampler quality options (rsx_vulkan_backend.c).
 *
 * Threads: rsx_host_ui_event() and rsx_host_ui_attach() run on the thread
 * that owns the window and pumps its events; rsx_host_ui_build(),
 * rsx_host_ui_on_present() and rsx_host_ui_options() on the render worker;
 * rsx_host_ui_capturing() from the pad library on guest threads. Shared state
 * is behind one lock.
 */
#ifndef PS3RECOMP_RSX_HOST_UI_H
#define PS3RECOMP_RSX_HOST_UI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { RSX_UI_DISPLAY_WINDOWED = 0, RSX_UI_DISPLAY_BORDERLESS = 1, RSX_UI_DISPLAY_EXCLUSIVE = 2 };
enum { RSX_UI_VSYNC_MAILBOX = 0, RSX_UI_VSYNC_FIFO = 1, RSX_UI_VSYNC_IMMEDIATE = 2, RSX_UI_VSYNC_VRR = 3 };
/* The Presentation setting (APH_PRESENT_MODE), its Vulkan present mode and the frame cap
 * variable refresh needs: Rust, perihelion-runtime rsx::present_mode. */
int         rsx_present_mode_parse(const char* text);
int         rsx_present_mode_next(int setting, int dir);
const char* rsx_present_mode_token(int setting);
const char* rsx_present_mode_label(int setting);
int         rsx_present_mode_pick(int setting, const int* modes, uint32_t n);
void        rsx_present_mode_set_limit(int limit);
int         rsx_present_mode_limit(void);
int         rsx_present_fps_limit(int display_hz);
uint32_t    rsx_present_image_count(int setting, int picked, uint32_t min, uint32_t max);
enum { RSX_UI_UPSCALE_BILINEAR = 0, RSX_UI_UPSCALE_SHARP = 1, RSX_UI_UPSCALE_NEAREST = 2 };
enum { RSX_UI_HDR_OFF = 0, RSX_UI_HDR_ON = 1 };
/* The HDR setting (APH_HDR, APH_HDR_PAPER_WHITE, APH_HDR_PEAK), the swapchain format it picks
 * and the presentation pass's units: Rust, perihelion-runtime rsx::hdr. */
int         rsx_hdr_parse(const char* text);
const char* rsx_hdr_token(int setting);
const char* rsx_hdr_label(int setting);
int         rsx_hdr_nits_parse(const char* text, int which);   /* 0 paper white, 1 peak */
int         rsx_hdr_nits_next(int which, int v, int dir);
int         rsx_hdr_pick(int setting, const int* formats, const int* spaces, uint32_t n, int* out);
float       rsx_hdr_scale(int out, int paper_nits);
int         rsx_hdr_pq_lut(float gamma, float scale, uint16_t* out, int n);   /* Rust: rsx::hdr::pq_lut */
int         rsx_hdr_offscreen(uint32_t* w, uint32_t* h);   /* RSX_PP_OFFSCREEN=WxH:OUT: kind, or -1 */
const char* rsx_hdr_encode_program(void);
/* Rust: rsx::pipeline_key. The build and descriptor layout a pipeline cache file was saved by. */
uint64_t    rsx_pcache_key(const uint32_t* words, uint32_t n);
int         rsx_pcache_key_matches(const char* cache, uint64_t key);   /* 1: saved with key */
int         rsx_pcache_key_mark(const char* cache, uint64_t key);      /* 0: recorded */
int         rsx_hdr_write_pfm(const char* path, const uint8_t* rgba, uint32_t w, uint32_t h,
                              uint32_t pitch, float* peak);
int         rsx_hdr_write_pq_ppm(const char* path, const uint8_t* px, uint32_t w, uint32_t h,
                                 uint32_t pitch, int out, float* peak);

typedef struct rsx_host_options {
    int   display_mode;   /* RSX_UI_DISPLAY_*                                  */
    int   win_w, win_h;   /* windowed size, 0 = default                        */
    int   vsync;          /* RSX_UI_VSYNC_*                                     */
    int   aspect;         /* the picture's shape: an rsx_aspect_name() choice, 0 native .. 5 stretch */
    int   upscale;        /* RSX_UI_UPSCALE_*                                   */
    int   sharpness;      /* 0..10 (sharp upscaling only)                      */
    int   brightness;     /* -5..+5, 0 = as the game draws it                  */
    int   hdr;            /* RSX_UI_HDR_*: HDR output where the display has it */
    int   hdr_paper;      /* HDR paper white in nits: how bright the game's white is */
    int   hdr_peak;       /* the display's peak in nits (HDR metadata, highlights) */
    float res_scale;      /* internal resolution asked for (applies at start)  */
    int   aniso;          /* 0 (off), 2, 4, 8, 16                              */
    int   trilinear;      /* 0 / 1                                             */
    int   fps;            /* FPS counter: 0 off, 1 full, 2 compact (F3 cycles) */
    int   discord;        /* 1: Discord status on (when the build has an app) */
    int   skip_clank;     /* 1: a load into a Great Clock (Clank) level goes on to the next level (testing) */
    int   skip_intro;     /* 1: boot without the logos and notices (game/stubs.cpp; from the next start) */
    int   skip_press_start; /* 1: boot past PRESS START to the main menu (game/stubs.cpp; from the next start) */
    int   auto_continue;    /* 1: load the latest save at boot, past the logos and menus (game/stubs.cpp; from the next start) */
    int   armor_look;     /* 0: the armor worn; 1-4: Holoflux..Hyperflux's look, the worn armor's protection -- picked in the game's Skins menu (game/stubs.cpp) */
    int   ds_speaker;     /* 1: the DualSense speaker plays (cellAudio.c, ds_player.c) */
    int   ds_volume;      /* its volume, 0..100 percent                       */
    int   ds_haptics;     /* 1: weapons, impacts and rumble felt on the actuators (cellAudio.c) */
    int   ds_haptic_vol;  /* their strength, 0..100 percent                   */
    int   ds_rumble;      /* the game's rumble, 0 (off)..100 percent (cellPad.c, cellAudio.c) */
    int   ds_triggers;    /* 1: adaptive trigger resistance and kicks (cellPad.c) */
    int   ds_trig_str;    /* their strength, 10..100 percent (v70)            */
    int   ds_swap;        /* 1: R2 fires, L2 aims (Rift Apart layout); 0: PS3 layout */
    int   ds_lightbar;    /* 1: light bar lit                                  */
    int   ds_motion;      /* 1: the motion sensors reach the game               */
    int   shoulder_swap;  /* 1: bumpers and triggers trade places on every controller (cellPad.c) */
    int   ds_plus;        /* 1: the DualSense Plus mod is on (APH_DUALSENSE_PLUS=1: the launcher's
                           * mod or switch, or the menu's Controls page on every platform, live): speaker, haptics, adaptive triggers, light bar, motion and
                           * Fire on R2 with its prompts. 0 (default): every controller, a DualSense
                           * too, is a plain pad -- PS3 layout, the game's own prompts, rumble.
                           * rsx_host_ui_options() then reads ds_speaker, ds_haptics, ds_triggers,
                           * ds_swap, ds_lightbar and ds_motion as 0; the stored values stay. */
    int   tex_quality;    /* 0 high (as shipped), 1 medium, 2 low: top mip levels left out (applies at start) */
    int   bloom;          /* 1 on (as shipped), 0 off: whether the game's glow is added
                           * back over the scene (rsx_draw_engine.c) */
    int   msaa;           /* 1: the scene at the game's own two samples a pixel, 0 (default) one (Rust: rsx::msaa) */
    int   cpu_mode;       /* 0 efficient (SPU lanes sleep after a short spin), 1 maximum (they spin) */
    int   present_pace;   /* 1: presents held to an even 60 Hz (rsx_be_proxy.c) */
    int   kbm;            /* 1: keyboard and mouse play (cellPad.c)            */
    int   mouse_sens;     /* mouse camera speed, percent (100 = default)       */
    int   mouse_invert;   /* 1: mouse up looks down                            */
    int   aim_toggle;     /* 1: aim (the game's L2) toggles on a press instead of being held (cellPad.c) */
    int   l1_toggle;      /* 1: the game's L1 toggles the same way                                 */
    int   r1_toggle;      /* 1: R1 toggles the same way (APH_R1_MODE)                              */
    int   r2_toggle;      /* 1: R2 toggles the same way (APH_R2_MODE)                              */
    int   fov;            /* field of view, percent of the game's own (100 = as shipped, 75..150):
                           * the follow camera's angle (game/stubs.cpp aph_follow_fov) */
    int   cam_dist;       /* the follow camera's distance behind Ratchet, percent of the
                           * game's (100 = as shipped, 50..200; aph_follow_dist) */
    /* The launcher's Game and Frame rate options, also in the menu so both have the same
     * settings. The game reads them once at start (game/stubs.cpp), so a change made here
     * applies from the next start; save_ui is read at each save screen. */
    int   language;       /* 0 English, then k_lang_codes: the disc's translations (APH_LANGUAGE) */
    int   fps_cap;        /* APH_FPS_CAP: 0 unset (60 fps), frames a second, -1 display refresh,
                             -2 unlocked (crates/engine/src/fps_cap.rs)                        */
    int   start_skips_movies; /* 1: START skips a movie (APH_START_SKIPS_MOVIES)       */
    int   all_cutscenes;  /* 1: every cutscene can be skipped (APH_ALL_CUTSCENES_SKIPPABLE) */
    int   free_landing;   /* 1: every moon and planet can be landed on (APH_SPACE_FREE_LANDING) */
    int   tod_discount;   /* 1: the Tools of Destruction owners' discount (APH_TOD_DISCOUNT) */
    int   compile_shaders; /* 1: compile every listed shader before gameplay (APH_COMPILE_SHADERS=startup), 0 in the background */
    int   power_pack;     /* 1: the Power pack pre-order bonus (APH_POWER_PACK)    */
    int   cheats;         /* 1: the Cheats page (APH_CHEATS)                      */
    int   save_ui;        /* 1: the save list screen (APH_SAVE_UI)                */
    int   touch;          /* on-screen controls: 0 off, 1 auto (hidden with a controller), 2 always (Android) */
    unsigned gen;          /* bumped on every change                           */
    unsigned swap_gen;     /* bumped when the swapchain must be rebuilt        */
    unsigned sampler_gen;  /* bumped when texture filtering changed            */
} rsx_host_options;
#ifndef __cplusplus
_Static_assert(sizeof(rsx_host_options) == 244, "rsx_host_options must match host_options.rs");
#endif

/* One vertex of the overlay: screen pixels, atlas UV, RGBA8 (R in the low byte). */
typedef struct rsx_ui_vtx { float x, y, u, v; uint32_t rgba; } rsx_ui_vtx;

/* CPU font atlas: R8 coverage. Glyph 127 is a solid block (for rectangles). */
typedef struct rsx_ui_glyph { short x, y, w, h, xoff, adv; } rsx_ui_glyph;
typedef struct rsx_ui_font {
    int px;                 /* the size it was built for (0 = none)  */
    int line_h, ascent;
    int atlas_w, atlas_h;
    unsigned char* pixels;  /* atlas_w * atlas_h                     */
    rsx_ui_glyph g[96];     /* characters 32..127                    */
    unsigned gen;           /* bumped whenever pixels change         */
} rsx_ui_font;

/* The picture's shape (Rust: perihelion-runtime rsx::present, rsx::ffi). Choices: 0 native (the
 * window's shape), 16:9, 16:10, 21:9, 32:9, 5 stretch. A game that widens its view to
 * rsx_view_aspect() says so with rsx_view_set_widens(1); otherwise every choice but stretch
 * keeps the frame's own shape with black bars. */
int         rsx_aspect_parse(const char* v);          /* settings value -> choice; "keep" is 16:9 */
int         rsx_aspect_count(void);
const char* rsx_aspect_name(int choice, int label);   /* settings token, or menu text if label */
void        rsx_present_rect(int choice, uint32_t w, uint32_t h, uint32_t guest_w, uint32_t guest_h, int32_t r[4]);
double      rsx_view_aspect(void);                    /* the shape to widen the view to, 0 = the game's own */
void        rsx_view_set_widens(int on);
int         rsx_view_widens(void);                    /* the game called rsx_view_set_widens(1) */
/* How much wider (k[0]) or taller (k[1]) than the frame the render targets are drawn for a
 * game that said it widens before the renderer started; w x h 0 x 0 is APH_WINDOW_SIZE. */
void        rsx_view_target_axes(int choice, uint32_t w, uint32_t h, uint32_t guest_w, uint32_t guest_h, float k[2]);
/* The live target reshape's timing (Rust rsx::reshape): per present 0 nothing, 1 read the
 * wanted axes, 2 the test axes are in k; then 1 with the new scales in out once due. */
int         rsx_reshape_tick(int widens, float k[2]);
int         rsx_reshape_decide(const float k[2], float rs, uint32_t guest_w, uint32_t guest_h,
                               uint32_t cur_w, uint32_t cur_h, float out[2]);

/* Read the options from the environment (settings.txt has been loaded into
 * it by then). Called once, before the window opens. Idempotent. */
void rsx_host_ui_load_options(void);

/* Snapshot of the current options (any thread). */
void rsx_host_ui_options(rsx_host_options* out);
void rsx_host_ui_set_armor_look(int look);   /* the Skins menu's armor entries; saved to settings.txt */

/* The window, once created (event thread). `max_aniso`: the device's limit,
 * `res_scale_active`: the internal resolution this run uses. */
struct SDL_Window;
void rsx_host_ui_attach(struct SDL_Window* win, float max_aniso, float res_scale_active);

/* Initial window size and flags the backend should create the window with. */
void rsx_host_ui_initial_window(int* w, int* h, unsigned* sdl_flags);

/* One SDL event (event thread). Returns 1 when the user chose "Quit game". */
union SDL_Event;
int rsx_host_ui_event(const union SDL_Event* e);
/* 1 once "Quit Game" was confirmed in the menu, 2 for "Restart Game" (game/main.cpp ends
 * the game, and for 2 starts it again). */
int rsx_host_ui_quit_requested(void);

/* True while the menu owns the controls: the game then sees an idle pad.
 * Stays true after closing until every button has been released. */
int rsx_host_ui_capturing(void);

/* Open the menu at the next event pump (cellPad.c, guest threads: Select held
 * on a controller without a touchpad). */
void rsx_host_ui_request_menu(void);
/* Open the menu on Quit Game or Restart Game, asking to confirm (the game's own menus'
 * rows). Any thread. */
void rsx_host_ui_confirm_quit(void);
void rsx_host_ui_confirm_restart(void);

/* The refresh rate of the display the window is on, 0 while not known (no window yet, or
 * offscreen). Any thread. */
int rsx_host_ui_display_hz(void);
/* How the renderer's presents limit the frame rate: 1 they wait for the display's refresh
 * (VSync, and every mode in a macOS window), so the frame rate can't pass it; 2 variable refresh (FIFO under the cap
 * rsx_present_fps_limit gives); 0 no limit (each frame shown when ready); -1 not known.
 * Set by the renderer that runs. */
extern volatile int g_rsx_present_vsync;

/* Keyboard and mouse for the game (cellPad.c, guest threads). A click in the
 * window captures the mouse (relative mode) while cellPad has set
 * g_aph_kbm_on; the menu, the save screen and focus loss release it.
 * mouse_take: motion, wheel and buttons (bit 0 = left ... 4) since the last
 * call; returns 1 while captured. test_key: 1 when the test hook holds `key`
 * (a scancode, or 512 + mouse button 1-5) -- or, for -1, any key. */
extern volatile int g_aph_kbm_on;
int rsx_host_ui_mouse_take(int* dx, int* dy, int* wheel, unsigned* buttons);
int rsx_host_ui_test_key(int key);

/* Anything to draw this frame (menu open or the FPS counter on)? */
int rsx_host_ui_visible(void);

/* A frame went to the screen (render worker): feeds the FPS counter. */
void rsx_host_ui_on_present(void);

/* The font for a screen `screen_h` pixels tall: rebuilds `f` when the size
 * changed (returns 1 then: the GPU copy must be refreshed). */
int rsx_host_ui_font_for(rsx_ui_font* f, int screen_w, int screen_h);

/* Lay the overlay out for a sw x sh target: fills up to `cap` vertices
 * (triangle list) and returns how many. `f` must be the font from
 * rsx_host_ui_font_for for the same size. */
int rsx_host_ui_build(const rsx_ui_font* f, int sw, int sh, rsx_ui_vtx* out, int cap);

/* ---- Save data screen ------------------------------------------------------
 * The PS3 shows its own save list when a title asks for one (cellSaveData's
 * List calls); this is the native stand-in: the game's saves with their
 * ICON0 art, location and play time, a "New save" row when the title offers
 * one, overwrite and delete with confirmation. It runs on the guest thread
 * that made the call and blocks it until the player chooses, the way the
 * system dialog does; the game keeps rendering behind it and sees an idle
 * pad meanwhile. */
typedef struct rsx_save_entry {
    char dir[32];                 /* directory name                      */
    char title[128];              /* PARAM.SFO TITLE                     */
    char subtitle[128];           /* SUB_TITLE: A Crack in Time's place  */
    char detail[256];             /* DETAIL: its play time               */
    char when[40];                /* last written, local time            */
    long long mtime;              /* for sorting                         */
    const unsigned char* icon;    /* RGBA8 icon_w x icon_h, or NULL      */
    int icon_w, icon_h;
} rsx_save_entry;

enum { RSX_SAVE_PICK_UNAVAILABLE = -3, RSX_SAVE_PICK_NEW = -2, RSX_SAVE_PICK_CANCEL = -1 };
#define RSX_SAVE_MODE_DELETE 2   /* is_save value: the delete list (cellSaveDataDelete2) */

/* `is_save`: a save (overwrite asks first) or a load. `allow_new`: offer
 * "New save". `initial`: the row to start on (an entry index, or
 * RSX_SAVE_PICK_NEW). `del`, when not NULL, removes a save (returns 0 on
 * success). Returns the chosen entry's index, RSX_SAVE_PICK_NEW,
 * RSX_SAVE_PICK_CANCEL, or RSX_SAVE_PICK_UNAVAILABLE when there is no window
 * (or APH_SAVE_UI=0): the caller then chooses on its own. Entries must
 * stay valid until it returns. */
int rsx_host_ui_save_pick(int is_save, rsx_save_entry* entries, int n, int allow_new, int initial,
                          int (*del)(const char* dir));

/* The save screen, or a message dialog waiting for the player's answer, is
 * up: the render loop keeps presenting while it is, even if the game stops
 * flipping. */
int rsx_host_ui_modal(void);

/* A one-line notice at the top of the screen for a few seconds ("Cooling: 45 fps"); it
 * replaces one showing. Any thread; the text is copied. */
void rsx_host_ui_note(const char* line);
/* The screen's safe area (a phone's cutout, curved edges, rounded corners): its left and top
 * edges as fractions of the screen. The FPS counter is drawn that far in. Any thread; unset it
 * is zero (crates/runtime/src/screen.rs). */
void rsx_host_ui_set_safe_inset(float x, float y);
int rsx_host_ui_safe_inset(float* x, float* y);

/* ---- Message dialog --------------------------------------------------------
 * The stand-in for the box the PS3 draws when a title opens a cellMsgDialog:
 * the text in a centred panel, with Yes and No or OK for the player to answer
 * (pad, keyboard, mouse or a tap) and the progress bars. It does not block:
 * cellMsgDialog.c opens it from a guest thread and collects the answer on the
 * title's next sysutil poll. The model, the input and the layout are Rust
 * (perihelion-runtime msg_dialog.rs, from RACiT c8a5ecc); this file draws it.
 *
 * `type` holds the CellMsgDialogType bits; `text` is the title's UTF-8 message.
 * `ask`: the player answers its buttons (0: shown only). Returns the dialog's
 * id (> 0), or 0 when there is no window: the caller answers by itself then.
 * A new dialog replaces the one up. */
int  rsx_host_ui_msg_open(unsigned type, const char* text, int ask);
/* The player's answer to dialog `id`, once: 1 and *button = RSX_MSG_* (the
 * CELL_MSGDIALOG_BUTTON_* values), or 0 while there is none. */
enum { RSX_MSG_YES = 1, RSX_MSG_OK = 1, RSX_MSG_NO = 2, RSX_MSG_ESCAPE = 3 };
int  rsx_host_ui_msg_answer(int id, int* button);
/* Takes dialog `id` off the screen; nothing when another one has replaced it. */
void rsx_host_ui_msg_close(int id);
/* Progress bar `bar` (0 or 1) of dialog `id`: its percentage, and its message
 * (UTF-8) when `msg` is not NULL. */
void rsx_host_ui_msg_progress(int id, int bar, int percent, const char* msg);

/* Trophies (sceNpTrophy.c sends them): the game's set as the Settings menu's
 * Trophies page lists it, and a notice in the corner when one unlocks. Text
 * is what the overlay's font can draw (ASCII; accents folded). */
#define RSX_UI_TROPHY_MAX 60
typedef struct rsx_trophy {
    int id, grade, hidden;        /* grade: 1 platinum, 2 gold, 3 silver, 4 bronze */
    long long when;               /* unlocked at (unix seconds), 0 = locked */
    char name[128];
    char detail[256];
} rsx_trophy;
void rsx_host_ui_trophy_set(const char* title, const rsx_trophy* t, int n);
/* One trophy unlocked: the list updated; `notify` shows the notice. */
void rsx_host_ui_trophy_unlocked(int id, long long when, int notify);
/* A trophy's icon (RGBA8), scaled into the sheet's trophy cells. */
void rsx_host_ui_trophy_icon(int id, const unsigned char* rgba, int w, int h);
/* A touch button's picture (touch_controls.h TC_ICON_*, RGBA8 with alpha),
 * scaled into its cell; from then on the host UI draws that button with it, at
 * the touch controls' opacity. Any thread. */
void rsx_host_ui_touch_icon(int icon, const unsigned char* rgba, int w, int h);
/* 1 once every touch button picture is in the sheet: the host UI draws the
 * buttons with them only then, all or none. */
int rsx_host_ui_touch_icons_ready(void);

/* The overlay's image sheet (RGBA8, RSX_UI_SHEET_W x RSX_UI_SHEET_H): the
 * save icons (rows 0-791), the trophy icons (96x96 cells from row 800,
 * ten to a row) and the touch controls' button pictures. The GPU atlas is the font (as white, coverage in alpha) with
 * this sheet below it; rsx_host_ui_atlas_size gives its size. Returns the
 * sheet's generation (bumped when its pixels change) and copies the pixels
 * into `out` when it is not NULL. */
#define RSX_UI_SHEET_W 1024
#define RSX_UI_SHEET_H (800 + 6 * 96 + 2 * 128)
#define RSX_UI_TROPHY_SHEET_Y 800
#define RSX_UI_TROPHY_CELL 96
/* The touch controls' button pictures (touch_controls.h TC_ICON_*): 128x128
 * cells, eight to a row, below the trophies. */
#define RSX_UI_TOUCH_SHEET_Y (800 + 6 * 96)
#define RSX_UI_TOUCH_CELL 128
unsigned rsx_host_ui_sheet(unsigned char* out);
void rsx_host_ui_atlas_size(const rsx_ui_font* f, int* w, int* h);

/* Test hook (event thread): APH_UI_FILE=<file> holds commands, one run
 * per call (at most every 50 ms) and removed from the file: "key F1|F11|ESC|
 * UP|DOWN|LEFT|RIGHT|ENTER|TAB|PGUP|PGDN", "pad GUIDE|A|B|Y|START|UP|DOWN|
 * LEFT|RIGHT|LB|RB", "hold <ms> <key name|Mouse1-5>" (held for the game's
 * keyboard bindings), "mouse <dx> <dy>" (captured-mouse motion), "shot
 * <path>" (the next composed frame as a PPM), "wait <ms>", "text <s>" and
 * "paste <s>" (typed or pasted into the Saves page's code). */
void rsx_host_ui_poll_script(void);

/* The host's extra `[perf]` log fields (its heat state, say), as logfmt text or "";
 * NULL for none. Any thread. */
void rsx_host_ui_set_perf_extra(const char* (*f)(void));

/* A pending "shot" request: copies its path into `out` (render worker). */
int rsx_host_ui_take_shot(char* out, int n);

/* ---------------------------------------------------------------------------
 * The cheat menu (APH_CHEATS=1, the launcher's Settings > Game): a
 * "Cheats" page where the Trophies page is. The title supplies what it does
 * (game/stubs.cpp); calls come from the menu's thread and only queue work
 * the title does on its own thread.
 * -------------------------------------------------------------------------*/
enum { RSX_CHEAT_BOLTS = 1,      /* arg: bolts to add */
       RSX_CHEAT_WEAPON_UP,      /* arg: weapon id, one level up */
       RSX_CHEAT_WEAPONS_MAX,    /* every weapon owned to its top level */
       RSX_CHEAT_WEAPONS_RESET,  /* every weapon owned back to level 1 */
       RSX_CHEAT_GOD,            /* arg: 1 on, 0 off */
       RSX_CHEAT_GO };           /* arg: destination index */
typedef struct rsx_cheat_api {
    int  (*weapons)(int* ids, int max);   /* weapons owned that have levels: their ids */
    int  (*weapon)(int id, char* name, int n, int* level, int* top);   /* 0-based level and top */
    int  (*n_dests)(void);
    const char* (*dest)(int i);
    void (*command)(int cmd, int arg);
    int  (*god)(void);
} rsx_cheat_api;
void rsx_host_ui_set_cheats(const rsx_cheat_api* api);

/* ---------------------------------------------------------------------------
 * Save sync on the menu's Saves page (perihelion-runtime saves_page.rs): its
 * status, Sync now, and pairing with another device by a one-time code, shown
 * or entered. The game (or a library beside it) supplies what they do; with
 * none the page says the game has no save sync. A Rust game registers a
 * saves_page::SyncHost instead. Each function writes UTF-8 into out (n bytes,
 * NUL-terminated) and is called from the page's own threads, one at a time,
 * never from the event or render thread, so it may block on the network.
 * -------------------------------------------------------------------------*/
typedef struct rsx_sync_api {
    int  (*status)(char* out, int n);       /* where sync stands; no network      */
    int  (*sync_now)(char* out, int n);     /* what moved (empty: nothing), or the error; never a save being written */
    int  (*pair_start)(char* out, int n);   /* 1 and the code, or 0 and the error  */
    int  (*pair_wait)(int ms, char* out, int n);   /* 1 paired, 0 still waiting, -1 failed */
    void (*pair_cancel)(void);              /* give the shown code up              */
    int  (*pair_with)(const char* code, char* out, int n);   /* 1 paired, 0 and the error */
} rsx_sync_api;
/* The functions are copied; NULL removes them. Any thread. */
void rsx_host_ui_set_sync(const rsx_sync_api* api);

#ifdef __cplusplus
}
#endif

#endif /* PS3RECOMP_RSX_HOST_UI_H */
