/* Shader keys: a first play's pipelines compiled before they are drawn, from a list that
 * names the game's shader programs without holding them (crates/runtime/src/rsx/shader_keys.rs).
 * GPL-3.0-or-later. */
#ifndef PS3RECOMP_RSX_SHADER_KEYS_H
#define PS3RECOMP_RSX_SHADER_KEYS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The game's key list (as `shader-keys build` writes it), before the renderer starts. Copied. 0 ok. */
int  rsx_skeys_register(const uint8_t* data, size_t len);
void rsx_skeys_stop(void);

#ifdef __cplusplus
}
#endif
#endif
