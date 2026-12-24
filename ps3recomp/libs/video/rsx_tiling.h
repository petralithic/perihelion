/*
 * RSX tiled main memory: the C interface of crates/runtime/src/rsx/tiling
 * (Rust), which has the layout, its sources and the address math.
 *
 * A tile bound over main memory (cellGcmSetTile with location MAIN) lays the
 * RSX's view of that memory out in 256-byte x 64-row blocks; every RSX client
 * (render targets, textures, the 2D engines, buffer copies, vertex, index and
 * program fetches) sees memory through that mapping, the PPU and the SPUs see
 * the bytes where they lie. Local memory tiles are transparent.
 */
#ifndef RSX_TILING_H
#define RSX_TILING_H

#include "ps3emu/ps3types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define RSX_TILE_COUNT 15u
#define RSX_TILE_NO_ADDRESS 0xFFFFFFFFu

typedef struct rsx_tile {
    u32 offset;   /* location offset of the tile's first byte */
    u32 size;
    u32 pitch;
    u32 bank;
} rsx_tile;

/* Where the RSX keeps the byte at linear location offset `lin` of tile `t`:
 * a location offset, or RSX_TILE_NO_ADDRESS when it falls outside the tile
 * or the pitch has no tiling. Bits 0-4 carry over, so 32 aligned linear bytes
 * stay together. */
u32 rsx_tile_address(const rsx_tile* t, u32 lin);

/* Tile `index` now covers [offset, offset + size) at `location`
 * (RSX_LOCATION_*); a zero size or pitch, or a local location, unbinds it.
 * Any thread may look up; only main-memory tiles are kept. */
void rsx_tiling_set(u32 index, u32 location, u32 offset, u32 size, u32 pitch, u32 bank);

/* Nonzero while any main-memory tile is bound: the one check a client pays
 * when none is. */
int rsx_tiling_active(void);

/* The bound tile that overlaps [offset, offset + len) at `location` and
 * starts lowest, copied to *out. 0 when none does. */
int rsx_tiling_find(u32 location, u32 offset, u32 len, rsx_tile* out);

/* The guest bytes [*lo, *lo + *span) the RSX's view of [offset, offset +
 * len) is made of: the range widened over each tile it touches to whole
 * 64-row bands rounded out to 64 KB bank groups. Returns 0 (and the range
 * itself) when no tile is touched. */
int rsx_tiling_footprint(u32 location, u32 offset, u32 len, u32* lo, u32* span);

/* How a client reaches guest memory. `ptr` returns the host bytes of
 * [offset, offset + len) at `location`, or NULL; the copies ask for no more
 * than one 1 MB IO page at a time. `store`, when not NULL, replaces memcpy
 * for every write. */
typedef struct rsx_tiled_mem {
    u8* (*ptr)(void* user, u32 location, u32 offset, u32 len);
    void (*store)(void* user, u8* dst, const u8* src, u32 len);
    void* user;
} rsx_tiled_mem;

/* Copy [offset, offset + len) at `location` as the RSX sees it into `dst`,
 * or `src` into it: through the tiling where a bound tile covers it, as the
 * bytes lie elsewhere. A read zero-fills what `ptr` cannot reach, a write
 * skips it; both return 1 when every byte was reached. */
int rsx_tiled_read(const rsx_tiled_mem* mem, u32 location, u32 offset, void* dst, u32 len);
int rsx_tiled_write(const rsx_tiled_mem* mem, u32 location, u32 offset, const void* src, u32 len);

#ifdef __cplusplus
}
#endif

#endif /* RSX_TILING_H */
