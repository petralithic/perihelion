# Porting the draw engine to Rust

`ps3recomp/libs/video/rsx_draw_engine.c` (9,784 lines) turns the RSX's registers into backend calls. It is the last C between the FIFO walker and the backend proxy, both Rust. This is the plan for moving it, one part at a time, with the game playable after each. Line numbers are those of `af126dcd`.

## What the file does

| Job | Lines | State it owns |
|---|---|---|
| Guest memory access: resolve, detile, the draw's arena | 390-516 | `s_guest_reader`, `s_detiled`, `s_arena` |
| Hashes: FNV for keys, xxh64 for small runs, SSE2, NEON and AES for long ones | 517-720 | none |
| Render state from registers, and its part of the pipeline key | 722-878 | none |
| Topology: strips, fans, quads and polygons to triangle lists, cut at restart indices | 880-1031 | none |
| Colour targets: find by address and size, create, seed, retire to guest memory, victims, MRT sets | 1033-1510 | `g.surfaces`, the address index, `g.surf_serial` |
| Guest memory kept in step with targets around 2D transfers | 1512-1690, 9290-9440, 9470-9637 | `s_coherence_rows` |
| Depth buffers: find, grow, shadow-map room, snapshots, depth as colour | 1692-2175 | `g.zdepths`, `s_d2c_pipe` |
| Textures: spans, 3D slices, decode and upload, replacement and maps, dump | 2178-2805 | `g.tex_staging`, the MSDF list, `s_tex_hash_of` |
| Texture cache: lookup, change checks, eviction, pending replacements | 2807-3395, 3591-3650 | `g.textures`, `g.tex_index`, `s_tex_pending` |
| Parked-VRAM watch (a log) | 3416-3590 | `s_park` |
| Samplers, texture-derived masks | 3652-3780 | none |
| Guest programs: size, serials, vertex layout | 3781-3940 | `s_fpc`, `s_fpc_ways`, `s_fp_memo`, `s_gp_memo`, `g.vp_cache_*` |
| Pipelines: key, shader text, replacement hooks, table | 3942-4750 | `g.pipelines`, `g.pipe_index`, `s_vs_hlsl`, `s_ps_hlsl`, `s_tm_*` |
| Draw assembly: batches, references, cuts, immediate and inline vertices | 4752-4965, 6020-6112 | `dc` |
| Geometry caches: whole draws, vertex blocks, level-change reset | 4967-6016 | `s_geom*`, `s_grng*`, `s_vb*`, `s_seen`, `s_lvl_*` |
| Which image each texture unit reads, with own-target copies | 6225-6715 | `s_unit_memo`, `s_tex_sub`, `s_tex_reint`, `s_own_read` |
| Pass dump, stage stats, probes, traces | 6114-6224, 6717-7057, 7118-7222, 7992-8272 | `s_pd`, `s_tt`, `s_stage`, file statics |
| The draw itself, with reuse of the last draw's state | 7224-8310 | `s_last`, `g.vp_cb`, `g.fp_cb`, `s_ps_last` |
| Clear, present, memory budgets and sweeps | 8312-9100 | budgets, `s_frame_serial_hist` |
| Start, stop, public interface, capture reset, hitch line | 9104-9784 | `g.be`, `g.rsx`, `s_hf` |

### Shared between the jobs

- `g.frames` and `rsx_ww_epoch()`: the frame number and write-watch epoch every cache stamps entries with.
- `g.bind_epoch`: raised by targets, depth buffers and textures whenever a unit could resolve to something else. Read by the unit memo and the last-draw reuse.
- `g.surf_serial`: orders draws, clears and binds of colour and depth together. `g.write_serial` orders writes.
- `s_vp_cb_bound` and `s_ps_last_n`: what the backend last had bound. The depth-as-colour pass changes both.
- `s_tm_*`, `s_tex_*`, `s_dbz`, `s_pipe_*`: results of one stage of a draw, read by the next. In Rust they are values the stage returns.

### Shared with the Vulkan backend

Set by the backend: `g_rsx_res_scale`, `_x`, `_y`, `g_rsx_shadow_scale`, `g_rsx_vram_budget_mb`, `g_rsx_depth_bpp`, `g_rsx_gpu_wait_us` (once, or on its own thread), and `g_rsx_vram_pressure` and `g_rsx_vram_tight` (at any time, from the backend thread, as `volatile`: atomics in Rust). Asked of the engine: `rsx_depth_target_scale`, `rsx_draw_engine_gen_hlsl` (also from the shader-key workers, under `rsx_gen_lock`), and the thread-local `rsx_draw_engine_cur_prog`, `_vp`, `_fp` around `pipeline_create`. Everything else goes through the `rsx_draw_backend` table, whose Rust twin with checked offsets is `rsx/be_proxy/backend.rs`.

### Rust already

The register file and its getters (`rsx/dispatch`), scissor, texture masks and size limits (`texmask`), index scan and kept bounds (`index`), vertex layout, references and fetch (`vertex_fetch`), texture layout, decode and the sparse hash (`texture`), tiling, write watch, replacement book-keeping (`texreplace`), shadow-map sizes (`depth_maps`), MSAA grid, both decompilers, generated-text memo, fx parameters, wind, geometry heap, backend proxy.

## The steps

Each is one PR that deletes its C. The new code is `crates/runtime/src/rsx/draw/`.

| # | Part | C deleted, about | Risk |
|---|---|---|---|
| 1, done | What the registers say: render state and its hash, topology, samplers, surface format, the content hashes. Also the code nothing calls. The FNV hash stays with the pipeline key, its only user, until step 5 | 950 | low: functions of their input |
| 2, done | Diagnostics: the report, the hitch line, the pass dump, the frame log, the shader dump and what they count, in `rsx/draw/diag`. The probes, traces, image dumps and the park watch are gone | 1,730 | low: off in play |
| 3, done | Texture and target bytes: spans, slices (`texels`), the colour targets a draw names (`targets`), and colour rows to and from guest memory (`coherence`: four copies of the write-back loop became one) | 380 | low |
| 4 | Geometry: draw assembly and both caches | 1,500 | medium: hottest part |
| 5 | Programs and pipelines | 1,100 | medium: a key mistake is a wrong picture |
| 6 | Texture cache, replacement and dump hooks | 1,100 | medium |
| 7 | Colour and depth targets, coherence, blits, budgets and sweeps | 2,300 | high: most flicker fixes live here |
| 8 | Unit binding, the draw, clear, present, start and stop. The C file is gone | 1,000 | high |

Diagnostics come second because they are woven through the draw: later steps would otherwise carry or fake them. `RSX_ENG_STATS`, `RSX_HITCH`, `RSX_ENG_VERIFY`, the shader dump, the pass dump and the frame log (a game arms it) stay, in Rust. The one-off probes went: `rsx-gpu-replay --png`, `--draw-log` and `--geometry` answer the same questions. Two kinds of variable stay in C with the code they belong to: switches between two ways of drawing (`RSX_ENG_REUSE`, `RSX_ENG_SNAP_REUSE`, `RSX_ENG_VBLOCK`, `RSX_ENG_GEOM_CACHE`, `RSX_ENG_DEAD_SWEEP`, `RSX_ENG_DBIAS_HOST` and others) and sizes (`RSX_ENG_TEX_MB` and others, with `RSX_ENG_MEMLOG`). Each step keeps or drops its own.

### The interface at each step

C calls Rust until step 8, and never the other way except through the backend table and the guest-memory reader.

1. Plain functions under the names the header has (`rsx_draw_engine_decode_render_state`, `rsx_draw_engine_hash_render_state`, `rsx_draw_engine_topology_index_count`, `rsx_draw_engine_write_topology_indices`) and new ones for the hashes and samplers. `rsx_be_render_state` and `rsx_be_sampler_desc` get their offsets asserted on both sides.
2. A read-only view of the draw about to be made, of a clear and of a present, passed to one `diag` call each. All are skipped with one branch on `g_rsx_diag` when nothing is asked for. The counts are one struct in Rust that the C adds to (`COUNT`) while a report wants them; a step that moves code moves its counting with it.
3. Plain functions over slices for textures. For targets, `coherence::Image`: what the C knows of a target, handed over with the backend's table and the guest-memory reader, so that one call reads the GPU, converts and writes. Which target, and when, stays in C until step 7, which makes `Image` its own.
4. One opaque `Geometry`, made at init and dropped at shutdown and capture reset. The dispatcher's `begin`, `draw_arrays`, `draw_index_array`, `inline_array` and `immediate_vertex` sinks go straight to it. C asks `geom_get(rsx, layout, prim, frame, out)` and draws what `out` says.
5. One `Programs` (what the last draw's programs were) and one `Pipelines`. C passes registers, layout, render state and target format, and gets a handle, sampled units and texture modes back as one struct.
6. One `Textures`. A lookup returns a handle and whether bindings changed, and C adds that to `g.bind_epoch`.
7. One `Targets` for colour and depth together, since `surf_serial` orders both. It takes over `bind_epoch` and `surf_serial`. C keeps slot numbers only.
8. The dispatcher calls the engine directly and the `Sink` table goes. The public `rsx_draw_engine_*` names stay for the backend, the capture and the game. The table to the backend stays until the backend is ported, then becomes a trait.

One owner at every step: a value moves with the part that writes it, and the C reads it only through a return value. `g.frames` stays in C and is passed in until step 8.

## Android

What Aphelion's patch changes here, and the step where it moves behind `cfg(target_os = "android")`. The patch must drop each hunk at the pin that brings the step in.

| Hunk | What it does | Step |
|---|---|---|
| `eng_surface.mem_epoch`, `eng_surface_arm`, its call at the first colour write | Arms a target's pages at its first draw. Android's watch has no write history, so "written since" always said no | 7 (the call is in the draw: until 8, C calls `Targets`) |
| `eng_surface_retire` | A retired target is not written back if its memory was written since, or could not be watched. A 640x640 target once overwrote an SPU job's code and the game hung | 7 |
| `eng_tex_skip_levels` with `g_rsx_tex_quality_floor` | The lowest texture quality the device can afford. The floor is Rust already (`host_ui`), and can apply on every platform | 6 |
| `g_rsx_tex_expand` | GPU bytes for each guest byte, where the device decodes BC itself. Divides the texture budget | 7 |
| `eng_android_budget_mb` | Budgets for textures and for targets by installed memory, 160 to 768 MB. Without them the system kills the game on 4 GB | 7 |
| `RSX_HITCH` defaults to 50 ms | Every log says what its hitches were | 2, done: `diag::Config`. The patch must drop its hunk |
| Slot assertions (56 slots, `set_half_rate` at 28) | The table's layout for the mesh hook. `be_proxy/backend.rs` and `mesh/hook.rs` assert it already | 1 or later, with the header |
| `rsx_draw_engine.h`: `set_half_rate` | A slot for shading 2x2 pixels at once. **Nothing in the engine or in the patch calls it**, so the 4x surfaces it was meant for shade at full rate | 8: call it for a 4x surface, measured on a phone, or drop the slot |
| `rsx_shader_scalar.h` | Register arrays to variables. **Nothing in the patch or in this tree includes it.** `fp_regs.rs` does this for fragment programs | none: the patch can drop it now |

## Bugs found while reading

Read from the code, not reproduced. Each gets its fix and a failing-before test in the step named.

- **1.** A vertex texture's border colour is lost: `sink_bind_vertex_textures` writes the border's class (0 to 3) into `border`, which is an ARGB colour. No effect today: the Vulkan backend does not support vertex textures at all and only logs one.
- **2, fixed.** The pass dump asked for a depth buffer at a clear of colour alone, which could make one or change the area it counts as drawn: the diagnostic changed the frame. It wrote a black picture for a target it could not read, and another target's picture when the slot had been reused. Hitch times on ARM64 were off by up to 125 times until a frame of 1 ms to 1 s had set the clock's rate. `RSX_HITCH=off` printed every frame. Each failed pipeline overwrote the last one's dump.
- **3, fixed.** `rsx_draw_engine_guest_read` ignored a failed readback and copied stale rows of another target into guest memory. It also stored rows no copy had filled, rows the game had written since, and swizzled targets as if they were linear, and its write passed for the game's. Targets B, C and D of an MRT set never recorded their format or layout. Targets of 8 and 16 bits a pixel were stored as 32. Targets were stored past the end of an IO page and beside a tile. Signed volumes were stored as they were but decoded as offset binary. Texture spans past 4 GB wrapped, and a swizzled volume whose depth is no power of two was read past its span.
- **7.** A 2D transfer into a swizzled target does not reach the GPU's copy (`coherence::load_rect` leaves it alone; the C put the bytes in the wrong pixels). Without a write watch the target then shows its old pixels.
- **7.** `eng_surface_retire` asks the write watch about one run of host memory from the target's first byte, which main memory across an IO page need not be. The Android hunk of the same lines does too.
- **7.** A target made in a reused slot keeps the old one's sRGB flag, surface format, layout and edge record.
- **7.** `rsx_draw_engine_blit_pitched` marks the destination as written before the blit. If the blit fails, readers sample an image nothing filled.
- **7.** The budget pass and the shadow sweep drop a depth buffer without releasing its depth-bounds copy (made only with baked texture modes and a backend without the test). Shutdown leaks both depth-as-colour targets.
- **8.** A first clear of stencil alone marks the depth buffer as cleared, so its depth is never set to the far plane.
- **8.** A clear under a scissor clears the whole target. Upstream fixed this (`1c7c1d91`, a split-screen title's second view wiped the first); `eng_clear_rect` had no caller (step 1 deleted it), and the Vulkan backend has no `clear_color_rect`. The fix was lost in our merge. It needs both sides and a game run.
- **8.** A second init after a shutdown uses the old depth-as-colour pipeline, unit memo and last-draw state. The dispatcher's inline buffer and the vertex blocks leak.

Step 1 deleted what nothing called. Two parts of it did something once, and are in Git before it (`af126dcd`) if a title needs them:

- `eng_surface_to_guest` and `eng_zdepth_to_guest`: upstream stores a target into guest memory when a texture reads it in another format (`6b769542`), and our merge kept the functions without the reads. The title we test with is served by depth as colour and the 16-bit reinterpretation instead. If another needs such a read, step 7 is where it comes back.
- `eng_clear_rect`, for the scissored clear above. It has one rule worth keeping: only a scissor makes a clear partial. A clip smaller than the target alone is still a whole clear, as a partial one cost a pass of its own every frame.

## Fixes that must survive

From this file's history (65 commits here, about 60 upstream). A step's PR lists the ones it moves, with where they live now.

- **1, in `rsx/draw/` now.** A texture's content hash is its name in texture packs (Aphelion's `rsxhash.rs` computes the same), so its value may not change on any host. Alpha function 0 to 7 as well as 0x200 to 0x207. State of a disabled stage reads as its reset value (8,192 pipelines in five minutes otherwise). Alpha reference out of the key. Depth clamp from `SET_ZMIN_MAX_CONTROL` (`53650c7d`). NaN and disabled polygon offset are 0. Clip in pixels, not samples (`f752e40f` undone). No triangle across a restart cut. Quad strips and polygons (`7514348f`). Eight AES states on arm64 (`19015e08`).
- **2, in `rsx/draw/diag` now.** With only `RSX_HITCH` on, the times of a draw's stages are not taken. The hitch line names the backend's part of a new pipeline and the waits on the GPU.
- **3, in `rsx/draw/` now.** VTC slices by the spec's prose (`53d9ecdb`) and DXT volumes (`97ccca2a`): `texels::slice`. Rows a pixel at a time (`6da059d8`) and FP16 targets, only the bytes named (`45baa479`): `coherence`. Whole pages only, and the engine's own write is not the game's: `coherence::written`, `own_write`. Tiled main memory: every store and load.
- **4.** Vertex blocks first, 16-bit indices passed through (`470c11a9`), but not 0xFFFF, which Metal restarts on. Ranges in a pool (`ea4ef23b`). Kept index spans (`eee41cef`). An unwatched entry is hashed once a frame. A dead GPU block is rebuilt (`cb530a1c`). Unlimited ranges a group. Mixed immediate and inline groups rejected (`2cd1984d`, `9798486b`). Zero attributes kept.
- **5.** Fragment program kept by comparing its bytes where there is no watch, and 64 ways where there is. Program address of 31 bits (`dc22b14d`). sRGB output only on 8-bit targets without 32-bit exports. Salt taken once per key (`9db1b1b2`). A full table retires its oldest quarter. Generated text must not change: it is the pipeline cache's key.
- **6.** Sparse check without a watch (`704bad8d`). Failed creates retried, at most 4 a frame. One in 512 skips checked anyway. No eviction of a texture this frame used. Signed channels stored as offset binary. Stacked 3D up to 16,384 tall (`6b77c822`).
- **7.** Identity is address, size and format. The latest write wins between depth and colour at an address. A target never drawn is not sampled. A target the game has written over is not sampled, judged on whole pages only. Copy targets know which rows they hold, spread their edges, and grow in place. Sampling counts as use. Lists give up only what can be written back. Vacated slots are zeroed (a stale handle there lost the device). Shadow maps keep their own size, are capped, shrink back and are swept (`56c27ffb`, `dfc82ade`). Nothing is written back to main memory without a watch.
- **8.** The far plane is not 0 in depth as colour. A run of draws reading their own target shares one copy. DXT never reads a target. Biased reads of an sRGB-packed target are linear. Empty scissors and alpha NEVER drop the draw. Z16 clears by the 24-bit value. A depth clear counts as a write. The subtitle backdrop and bloom rules. Constants are sent only when they changed, as a range.

## Step 4, in progress

**4a, done:** draw assembly without the caches. `rsx/draw/geometry` has the group (`group`), guest memory as the RSX reads it (`guest`), the conversion (`build`) and the sinks (`ffi`). The dispatcher's BEGIN, batches, inline stream and immediate vertices go straight to Rust. The caches in C read the group through `rsx_geom_group` and call `rsx_geom_build` when they miss.

**4b, done:** `blocks` for `eng_vb_*` and `elements` for its index reads, called as `rsx_geom_block_draw`; the C is gone, and so are `rsx_index_scan` and `rsx_index_bounds16_kept`. Meant differences from the C: the set comes from the key's high bits (the C's lowest bit was always 1, so half its sets were never used), the budget is checked before the conversion and counts a replaced block once, a lone batch among empty ones keeps its 16-bit indices, and `RSX_ENG_VBLOCK=1` is gone with `s_seen`.

- *Against the C.* Random draws over 30 sets of arrays, with writes, remaps, unmapped pages, tiles, refused uploads and lost blocks between them. Every index's vertex is compared with a conversion of its own (4a's, compared with the C there). Each of the C's bugs can be switched on in the input. With none, both are right in all of 480,000 draws; with each alone, the C draws wrong and the Rust does not.
- *Replay.* 32 runs give no picture that the builds before did not give. In 100 frames: 285,940 hits (the C 285,695), 7,115 builds (7,360), 36.0 MB held (35.9). Instructions a draw 30,470 before and 30,050 after; the walker 4.62 ms and 4.55 ms a frame.
- *The bounds memo* answers 46% of its questions with 256 entries. Without it a draw costs 470 instructions more; with 2,048 entries 160 fewer, so it has 2,048. Leaving short runs out of it changes nothing measurable.
- *A new block is built twice* when the write watch first hears of its memory on the block's first check, as in the C. On the Mac that is 826 builds (12 MB) once in a session and none after. Asking the watch at the build removes them, but closes pages for blocks that are drawn once. Android watches page by page, so more blocks are built twice there: worth a measurement on a phone.
- *Remapped pages.* A title can unmap an IO page and map another megabyte there that was written earlier. The write watch sees no write, so the C drew the old block. `Host::arrangement` moves with every map, unmap and tile; a block then checks that its bytes lie where they did. Whole draws check the same (4c).

**4c, done.** `kept` has the whole draws (`eng_geom_*`), `levels` the rules for a new level (`eng_geom_level_check`), `table` and `heap` what both caches share. `Geometry` in `mod.rs` is all of it: the engine asks `rsx_geom_get` once a draw and is told which of the backend's draws to call. The C from the cache's heading to the sinks is gone, and `rsx_geom_group`, `rsx_geom_build`, `rsx_geom_block_draw` and `rsx_geom_blocks_*` with it. `rsx_geom_clear` comes before the backend's shutdown and before the heap's reset in a capture reset. The whole draws keep the C's 16,384 sets of 4, the blocks their 4,096.

Against the C (lines 3138 to 3677 of `rsx_draw_engine.c` at `cb8056b3`, over 4b's Rust conversion). A run is 480,000 random draws in 8 sessions, about a quarter of which cannot be drawn. Every corner is compared with a conversion made for that draw alone.

- *Input the C gets right.* No wrong draw in either, alone and over blocks. Once the C's key leaves out the registers a draw does not depend on, both find the same: 88,118 hits, and at every draw the same count of new, changed, kept and unreadable ones. Without that the C finds 79,423. Its key had the current values of attributes that have an array, the divider mask with nothing divided, the restart index while it is off, and empty batches. Its lowest bit was always 1 besides, so half the sets were never used.
- *All of the C's bugs reachable at once*, alone, over blocks, with room for 600 kB, and with 64 sets: the Rust draws every one of 1.9 million (a quarter cannot be drawn) as a fresh conversion does, also when a write lands in the middle of its own draw.
- *Level rules.* 8 million random presents with resets and shutdowns between them, 3,700 loads and 3,427 turnovers: with only the C's turnover streak mended, both reset at the same presents.
- *One fault found in the Rust, fixed.* Triangles without indices whose count is no multiple of three were uploaded with their one or two spare vertices. The picture was the same.
- *Planted faults.* 39 in the Rust and 9 in the C, all caught by the comparison. Eight were not at first, or only by luck; it got draws that differ in one batch only, the counts compared at each draw, writes that land just before and just after the conversion, and presents at the edges of the level rules.

The C's bugs, each switched on alone in the input, in one run each. All have a unit test on the Rust:

| Bug | In the old C |
|---|---|
| Another megabyte mapped to an IO page | 9,144 wrong draws |
| A colour never written shares its key with one written as zeros | 1,722 wrong draws |
| A tile bound over a kept draw's indices | 669 wrong draws |
| Indices read straight on across IO pages that lie apart | 22 wrong draws |
| Hashed after converting: a write in between that is then undone leaves the wrong draw kept | 187 wrong draws, of 4,589 with such a write |
| Bytes that change back while a kept draw is made again: it is kept twice | 116 GPU handles never given back; their bytes count against the budget until the next reset |
| Without `draw_cached` a draw is uploaded and never drawn from the GPU | 2,462 uploads for nothing in one session of 60,000 draws |
| The frame of the last sweep outlives a shutdown and a capture reset | full 21,130 times, and 18,256 of them it could not even look for idle draws |
| Whole draws given back after the backend's shutdown | 2,285 handles |
| The turnover streak is not ended by a look that finds little held | 514 resets that should not be, in 8 million presents |

Meant differences from the C, confirmed: a full set gives up draws only seen, and kept ones idle for 300 frames, before kept ones in use (with 64 sets 86,829 hits against 68,668, half of the C's sets being unused); sizes count as the heap rounds them.

Replay against `cb8056b3`: 3,200 pictures of a recorded fight, none shows anything the old build did not also draw. The whole-draw cache hits 1,427 times against 1,187; 4,096 sets gain nothing over 16,384. Instructions a draw 30,007 against about 30,070, the walker 4.58 ms a frame against 4.59, peak memory 970 MB against 969. `perihelion-ctests` pass; `spu_groups` timed out once on a busy machine and passed three times alone. Played on update 1.20 with 4b: Zolar Forest, Great Clock A and 12 places on Torren IV, no crash, the pictures right by eye. Not run: a phone, Windows, Linux.

Left for later: the C names of the vertex fetch, remap, index scan and topology that nothing calls any more, except `rsx_vertex_layout_plan_init` (step 5) and `rsx_index_swap16` (the Vulkan backend).

**Design of the caches**

- `Host` in `guest` gains the write watch (`epoch`, None without one, and `written_since`), so tests bring their own. `in_place` there is the only way a cache may look at guest memory: it says no to tiles and to IO pages that lie apart.
- `streams::Streams` (written, no caller yet) gives in one pass over the registers the arrays' key, whether any is instanced, and their ranges. The C read them three times and hashed 28 bytes an attribute. An attribute whose element has no size makes a block impossible, as in the C: `elements` must say None for it.
- Block tags lie apart from the blocks, four to a 32-byte line. The full-key table can be 4,096 sets of 4 (the C notes at most 4,600 keys held), with ranges and copies only for entries with data. Tables come zeroed from the system, so unused pages cost nothing.
- A block's bytes are checked as merged ranges, one pointer and one watch question a range, where the C asked for each attribute. The span checked in this epoch is kept, as in the C.
- `RSX_ENG_VBLOCK=1` (full key first) can go, and `s_seen` and the promotion beside blocks with it. `=0` and `RSX_ENG_GEOM_CACHE=0` stay.
- Without a watch the index bounds memo must not be used at all: an answer kept then would read as unwritten once the watch starts.
- A new block is uploaded before the old one is released, but the budget must count only the new one.
- Compare with the C by what is drawn (each index's vertex bytes), as well as by upload: merged ranges cover the gap between two attributes when a draw uses one element, so a block may be rebuilt where the C kept it.

**Bugs read in the C**

- *Fixed in 4a.* Immediate vertices were cached. `eng_geom_key` left out their number and values, and `eng_geom_ranges` described the draw before. Two groups with the same registers at their end drew the first one's vertices. Reproduced on the old engine with `test_immediate_not_cached`, and visible in the recorded fight: frames 19, 25 and 26 differ from the C's by about 860 faint pixels each, in every run. The old C with only that line fixed draws the new pictures. **Their reference is now the build of 4a.**
- *Fixed in 4a for the conversion and its indices, and in 4b for the blocks.* A range of main memory across IO pages was read straight on from the first page.
- *Fixed in 4a for the ranges the full-key cache watches, and in 4b for the blocks.* `base + offset` without the wrap to 2^28 that the fetch applies, so past it other memory was watched than was read.
- *Fixed in 4a for the full-key cache's vertices and in 4b for the blocks; in 4c for the full-key cache's indices.* Blocks read vertices and indices as they lie, where the full path goes through the tiling. In tiled main memory they draw wrong vertices.
- *Fixed in 4b.* An array with frequency 1 and its modulo bit set reads element 0 for every vertex. Blocks take it as an ordinary array, and their key leaves out the divider mask.
- *Fixed in 4b for the blocks and in 4c for whole draws.* A colour attribute never written is white, and one written as four zeros is (0, 0, 0, 1). Both have the same key.
- *Fixed in 4b.* Shutdown does not release the blocks. A block rebuilt near the budget is counted twice, so it can fail to fit.

None of Aphelion's Android hunks is in this step (see the table above).

## How each step is checked

- **Against the C.** The old functions, compiled on their own from Git, and the Rust get the same random input: registers biased to valid values, plus raw words. Every output byte is compared, and the backend is a recorder whose whole call list, arguments and copied buffers included, must match. For the caches the input is a random sequence of frames, guest writes, draws and failures of the backend, with and without a write watch. Each run also plants faults in the C and must catch them. The C and the harness are not committed; the PR gives counts.
- **Unit tests** in the crate for each fix in the list above and each bug fixed.
- **Replay.** `rsx-gpu-replay` over a recorded fight (100 frames, 3,003 draws a frame), Rust build against C build. The picture is not quite repeatable: the same C binary run twice at 1x matched on 98 of 100 frames, with frames 0 and 70 different. So a step's frames are compared with several C runs, and a frame outside their spread is a failure, judged by pixel count. Sixteen runs are too few for the rarer pictures: frames 24 and 49 looked new in step 3, but the build before it gives the same second pictures in 1 and 5 of 32 runs. Each such frame differs in one fixed spot of 6 to 13 pixels. Which draw it is, and why it varies, is not known. The capture's own hashes are for another size and version, and match nothing today.
- **Builds.** `cargo fmt`; clippy with warnings as errors on macOS, Linux, Windows and Android; runtime tests; `perihelion-ctests`; the C engine's own test, `test_rsx_draw_engine.c`, which `perihelion-ctests` ignores: without its include of `rsx_tiling.c` and linked with `libperihelion_ffi.a` it runs, and a step may not add to the lines that fail (61 since before step 4); the C library with the Vulkan backend on macOS.
- The replay covers one place in one game, on Metal, with the write watch on. Steps 4, 7 and 8 also need a game run on the Mac and on an Adreno and a Mali phone before release. So do scissored clears and half-rate shading.

## What a draw costs now

Measured on an M1 Pro at `af126dcd` with the replay above at 1x, compile loop excluded. Machine-wide load varied, so treat these as good to about 5%.

| | Instructions a draw |
|---|---|
| Whole process (four loops less one loop, over 900,843 draws) | 30,200 |
| Walker thread, from its thread counters over 5 s | about 14,700 |
| of that, the draw end (`sink_end` and what it calls) | about 9,500 |
| Backend thread | about 10,600 |

The walker takes 5.0 to 5.3 ms of CPU a frame. 18% of its samples were waits, nearly all for room in the proxy's ring, and are left out of the shares below.

| Part of the draw end | Share | Step |
|---|---|---|
| Vertex block lookup and checks (`eng_vb_get`) | 14% | 4 |
| Index bounds (`rsx_index_bounds16_kept`, Rust) | 13% | 4 |
| Pipeline key and lookup (`eng_pipeline_get`) | 11% | 5 |
| Texture units (`sink_bind_textures`) | 11% | 8, with 4% in the texture cache (6) |
| Reading fragment programs again (`eng_guest_programs`, `eng_fp_tex_mask`) | 11% | 5 |
| Surface registers (`rsx_dsp_get_surface`, up to four times a draw) | 3% | 1 and 8 |
| Render state decode and hash | 2% | 1 |

The rest is the draw function itself, copies into the ring and the proxy's own work. Shares are sample counts of 1,353; they overlap where one function calls another.

No step may raise the walker's count. Each PR gives it before and after from the same machine and session, by thread counters, not time. Steps 1 and 3 add calls across the language boundary, a few instructions each, and pay for them with less work inside. The openings seen so far: read the surface registers once a draw, keep the fragment program's facts instead of reading it again, and hash a texture's 32-byte identity without a general loop.
