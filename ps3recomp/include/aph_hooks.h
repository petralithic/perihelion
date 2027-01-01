/* Functions the runtime and the game sources call across each other, declared once here.
 *
 * Both sides include this header: the side that defines a function and every side that calls
 * it. A definition that drifts from its prototype is then a compile error instead of a call
 * that passes the wrong arguments (the Android companion step once read three missing
 * arguments as garbage and crashed at boot). Don't declare these with a local `extern` again.
 */
#ifndef APH_HOOKS_H
#define APH_HOOKS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Defined by the game (games/acit/game) ------------------------------------------------- */

/* menu_archive.cpp: where the menu archive lives (cellFs, sys_fs, the Rust file layer). */
void aph_menu_archive_path(char* path, size_t capacity, int read_only);

/* desktop_mouse.cpp: mouse motion into camera stick bytes (cellPad). */
void aph_mouse_feed(uint64_t now, int dx, int dy, int capture, float sensitivity, int invert,
                      int mouse_to_stick, float* push);
int aph_stick_byte(float keys, float mouse);

/* main.cpp: thread placement on phones with few big cores (cellAudio, the Vulkan backend). */
int aph_little_thread(void);
void aph_place_helper(const char* name, int background);

/* android_companion.cpp: the dual-screen companion. The step runs once per pad poll on
 * port 0 with the player's own buttons and sticks and whether the settings menu has the
 * input; it returns nonzero with buttons (and, when *sticks & 1, a left stick) to merge. */
int aph_companion_step(unsigned* mask, int* sticks, unsigned char ax[4],
                           unsigned physical, const unsigned char physical_ax[4], int modal);
/* Weak: only the Android build defines it, and hands it to ppu_fs_on_level_open below. */
__attribute__((weak)) void aph_level_file_opened(const char* path);

/* Defined by the runtime ---------------------------------------------------------------- */

/* crates/runtime src/cpu.rs */
int aph_few_cpus(void);
unsigned aph_spin_count(unsigned legacy, unsigned ns);

/* The file layer (crates/runtime/src/ppu/fs): the DualSense stream level for a sound the game
 * starts (stubs.cpp), and the hook called with the guest path each time a level's
 * level_uncached.psarc opens (set once). */
void aph_ds_stream_expect(uint32_t owner, float level, const char* name);
void ppu_fs_on_level_open(void (*hook)(const char* path));

/* Perihelion's Rust runtime (crates/runtime/src/thread.rs): a thread that just started names
 * itself, and unless PS3_THREAD_QOS=0 gets a scheduling class by role (main.cpp's frame clock
 * calls it as "rsx walker"; runtime threads reach it through ps3_thread_name). */
void ps3_host_thread_started(const char* name);

#ifdef __cplusplus
}
#endif

#endif
