# Ray and path tracing core

`crates/rt-core` (`perihelion-rt`) is a ray and path tracing core that knows nothing about any game: a scene built from captured draws, a two-level bounding volume hierarchy, one backend interface with software, Vulkan ray query and Metal implementations, and the effects on top (ray-traced global illumination first). `crates/rt-harness` (`rt-trace`) is its standalone GPU check. This document is the architecture, the ABI, what a game has to provide, the measured costs, and the steps that connect it to the Vulkan backend's existing shadow path.

Status words used below: **built** (code exists and its tests pass), **measured** (numbers from a run, with the command), **planned** (designed here, not written yet).

## Why a core

Ray tracing in Perihelion started as Aphelion's sun and light shadows: triangles captured from the game's scene pass, one Metal acceleration structure rebuilt or refitted per frame, rays traced by a Metal kernel through `VK_EXT_metal_objects` interop. That works on Macs whose Metal device ray traces. It doesn't run on Windows, Linux or Android, it needs interop, and every new effect would grow the same Metal-only code.

The core splits that into layers that don't depend on the platform or the game:

1. **Scene**: meshes and instances, fed by whatever sees the draws.
2. **Structures**: a bottom-level tree per mesh, a top-level tree per frame, refit or rebuild by policy.
3. **Backends**: whoever owns the structures on the GPU and answers ray queries.
4. **Queries**: `ph_trace_any` and `ph_trace_closest` in HLSL, the only thing effects call.
5. **Effects**: RTGI, AO, reflections, a path-traced reference; each a setting with a raster fallback.

A different Ratchet & Clank game on the same recompiler, or any other game, brings its own draw capture and material mapping and reuses everything else.

## Layer 1: the scene (built)

`perihelion_rt::scene::Scene`. A caller hands in meshes under its own 64-bit keys and, each frame, instances of them:

```rust
scene.begin_frame();
let id = scene.mesh(key, MeshKind::Static, MeshFlags::default(), || MeshData {
    positions: &pos,              // object space, [f32; 3]
    indices: Some(&idx),          // triangle list (None: every three positions)
    uvs: Some(&uv),               // optional, stored as halves
    materials: Materials::PerTriangle(&mat), // or Materials::One(m)
});
scene.add_instance(id, object_to_world, mask, user); // mask: 8 bits; user: comes back on hits
scene.update_positions(skinned_id, &new_positions);  // MeshKind::Deforming only
let stats = scene.end_frame();                        // builds the top level, evicts unused meshes
let dirty = scene.take_dirty();                       // what a backend must upload
```

- **Keys are the caller's.** A content hash, a vertex buffer's address and length, a game's own mesh id: whatever stays the same while the mesh does. The core never interprets them.
- **Static meshes** are built once (`scene::prepare` is thread-safe, so a loader builds many at once and inserts them with `Scene::insert`), and dropped after `Settings::evict_after` frames (default 300) with no instance.
- **Deforming meshes** (skinned, morphing, wind) take new positions each frame and are refitted: a reverse pass over the nodes, since children always come after parents. When the refitted tree's SAH cost passes `RefitPolicy::max_cost_ratio` (1.5) times its build's, or after `rebuild_every` (64) refits, the mesh is rebuilt.
- **Degenerate or non-finite triangles** (a capture's NaN sky vertices) are left out of the tree but keep their slot, so triangle and attribute indices stay the caller's.
- **The top level** is rebuilt every frame over the instances' world boxes. Instances are stored in the top level's leaf order, so a leaf indexes the instance buffer directly.
- **Packed buffers** (`Scene::gpu`) are the software backend's GPU data and the CPU reference's input: bottom-level nodes, triangles, attributes, top-level nodes, instances. Meshes get ranges from a first-fit allocator; `take_dirty` returns the ranges written since the last call and the buffers' lengths, so a backend uploads only what changed and reallocates when a buffer grows.

## Layer 2: the structures (built)

`perihelion_rt::bvh`. One builder for both levels:

- **Binned SAH** (16 bins per axis) builds a binary tree, with leaves of at most 4 triangles (bottom level) or 1 instance (top level). Ranges whose centroids all coincide split in half, so no input makes a deep tree.
- **Collapse to 4 wide**: each node takes up to four binary descendants, opening the largest interior one first. A 4-wide node is 112 bytes, seven `float4`s: the four children's min x, max x, min y, max y, min z, max z as structure-of-arrays (so a shader tests all four boxes with `float4` maths) and four child words.
- **Child words**: an index of another node; a leaf, `0x80000000 | (count - 1) << 28 | first` (first below 2^28, count 1 to 8); or `0xFFFFFFFF` for an unused slot.
- **Refit** recomputes boxes keeping the shape. `Bvh4::sah_cost` measures how much a refit has degraded the tree.

Hardware backends build their own structures from the same meshes (`VK_KHR_acceleration_structure`, `MTLAccelerationStructure`) and use only the scene layer's bookkeeping: which meshes are new, which moved, the instance list.

## Layer 3: backends and the ABI (built: software and the interface; planned: Vulkan ray query and Metal behind the trait)

`perihelion_rt::backend`. A backend implements:

```rust
pub trait Backend {
    fn kind(&self) -> BackendKind;
    fn sync(&mut self, scene: &GpuView<'_>, dirty: &Dirty) -> Result<(), Error>; // structures for this frame
    fn trace_batch(&mut self, rays: u32) -> Result<(), Error>;                   // batched mode only
    fn end_frame(&mut self) -> Option<Timings>;                                  // last frame's GPU times
}
```

| Backend | Runs on | Structures | Tracing | Status |
| --- | --- | --- | --- | --- |
| `Software` | any Vulkan or Metal GPU with compute: MoltenVK on every Mac, Windows, Linux, Android | the core's BVH, uploaded as five storage buffers | inline, `ph_rt_sw.hlsli` | built, measured |
| `VulkanRayQuery` | Vulkan drivers with `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` (NVIDIA RTX, AMD RDNA2+, Intel Arc, Adreno 7xx+, Mali-G715+) | one BLAS per core mesh, one TLAS per frame | inline, `ph_rt_rq.hlsli` | shader compiles and validates (Slang, below); not yet run on a ray tracing GPU |
| `Metal` | Macs whose Metal device ray traces, through `VK_EXT_metal_objects` while the game renders through MoltenVK | `MTLAccelerationStructure` | batched: rays filed by the effect, traced by a Metal kernel | built: `metal::MetalBackend` (feature `metal`), a bottom level per scene mesh and an instance level per frame, agreeing with the CPU reference on closest and any hits; the shadow path on `feat/rt-shadows` moves onto it at integration |

**Inline and batched.** An effect is HLSL compiled with one define. With `PH_RT_SW` or `PH_RT_RQ` it calls the queries directly in any compute or pixel shader. With `PH_RT_BATCH` it writes `PhRayRequest`s (48 bytes: origin, tmin, direction, tmax, slot, flags, mask) and reads `PhHitResult`s (32 bytes: t, barycentrics, triangle, instance, user, material) a pass later, and the backend traces the batch wherever its tracing lives. Batched mode is what the Metal path does today (request pass, trace, read pass); it is also how a future CPU or offline tracer would plug in.

**The queries** (`ph_rt.hlsli`), the whole surface effects use:

```hlsl
struct PhRay { float3 o; float tmin; float3 d; float tmax; };   // d need not be unit
struct PhHit { float t; float2 bary; uint prim; uint inst; uint user; uint material; uint geom; };
bool   ph_trace_any(PhRay r, uint mask);                 // shadows, AO
bool   ph_trace_closest(PhRay r, uint mask, out PhHit h); // GI, reflections, path tracing
float3 ph_hit_normal(PhHit h);                           // world geometric normal
float2 ph_hit_uv(PhHit h);                               // interpolated UV
```

**Software backend buffers** (descriptor set `PH_RT_SET`, default 0; `abi::binding`):

| Binding | Contents | Element |
| --- | --- | --- |
| 0 | bottom-level nodes, all meshes | `float4` x 7 per node |
| 1 | triangles in leaf order: v0 (w = triangle index bits), e1, e2 | `float4` x 3 |
| 2 | attributes in the caller's order: material, three half2 UVs | `uint4` |
| 3 | top-level nodes | `float4` x 7 |
| 4 | instances: world-to-object rows, then node base, triangle base, flags (mask in the low 8 bits, alpha-tested bit 8, double-sided bit 9), user | `float4` x 4 |

**The traversal** walks both levels in one loop with one stack (64 entries): entering an instance pushes a sentinel, moves the ray into the mesh's space (not renormalised, so `t` means the same in both) and pushes the mesh's root; popping the sentinel moves it back. Leaves are tested as soon as their box is hit; inner children are sorted by entry distance with a five-compare network and pushed far first (closest-hit only; any-hit skips the sort and returns at the first hit). Triangles are Möller-Trumbore, both sides.

**Shader compilers.** The software traversal and every effect compile with glslang's HLSL front end (`glslangValidator -V -D`), the compiler the Vulkan backend already links, so they also run on MoltenVK. glslang's HLSL front end has no `RayQuery` or `RaytracingAccelerationStructure` (checked with glslang 16.6.0), so `ph_rt_rq.hlsli` is compiled with Slang (`slangc -target spirv -profile spirv_1_4+spvRayQueryKHR`; neither Slang nor DXC has a Homebrew formula, so Slang comes from its GitHub release). The effects are fixed shaders, not generated per game, so the ray query variants are built offline: `rt-spirv OUT_DIR` (crates/rt-harness) builds every entry point in `effects::ENTRIES` for both backends (software with glslang, ray query with Slang) and checks each with `spirv-val`; its test runs the whole build. The SPIR-V is build output, not committed.

### Startup probe and vendor paths (built: the plan; planned: each vendor feature)

`backend::plan(&GpuInfo) -> Plan` picks, once at startup, the backends in order (a backend that fails to start falls to the next), the denoiser, the wave size, and extra defines. `GpuInfo` comes from the renderer's own queries: Vulkan `vendorID`, extensions and subgroup size range, or the Metal device. Rules:

- Dedicated ray tracing units (`rt_hardware`): hardware first (`VulkanRayQuery` on native Vulkan, `Metal` on a Mac), software second. Without them (Apple M1 and M2, older GPUs) the software path goes first: it needs no interop, and on the M1 Pro it is faster than Metal's shader-core ray tracing (measured below).
- Then `Off`, which means every effect's raster fallback.

Vendor paths change defines, flags and the denoiser choice; never the scene layer or an effect's source. A backend that doesn't know a define ignores it. Each is a hook today, to be filled in on hardware that has it:

| Vendor | Feature | Probe field | Hook | What it would do |
| --- | --- | --- | --- | --- |
| NVIDIA | Shader execution reordering (`VK_NV_ray_tracing_invocation_reorder`, EXT successor) | `invocation_reorder` | define `PH_RT_SER` | in closest-hit effects (GI, reflections, path tracing), reorder by material before shading the hit |
| NVIDIA, some AMD | Opacity micromaps (`VK_EXT_opacity_micromap`) | `opacity_micromap` | define `PH_RT_OMM`; `MeshFlags::alpha_tested` (instance flag bit 8) | build micromaps from the alpha texture for alpha-tested meshes (foliage, fences) instead of treating them as opaque |
| NVIDIA | DLSS Ray Reconstruction | `dlss_ray_reconstruction` | `Denoiser::DlssRayReconstruction` | replaces the a-trous denoiser (and the upscale) with NGX's; the effect passes write the same radiance, depth and normal inputs |
| AMD | RDNA wave32 and wave64 | `subgroup_min`/`subgroup_max` | `Plan::wave_size` (define `PH_RT_WAVE`) | compile traversal and denoiser for wave32 (divergent loops) where RDNA allows it, with `VK_EXT_subgroup_size_control` |
| AMD | FidelityFX denoisers | `fidelityfx_denoiser` | `Denoiser::FidelityFx` | FidelityFX shadow and reflection denoisers in place of a-trous for those effects (a build feature, MIT code, CREDITS.md when it comes in) |
| AMD | Brixelizer-style GI (sparse distance-field bricks) | planned as a separate effect | a GI effect variant behind the same RTGI switch | far-field GI from a brick cache, with the ray-traced near field, on GPUs without ray tracing units |
| any | `VK_KHR_ray_tracing_position_fetch` | `position_fetch` | define `PH_RT_POSITION_FETCH` | hit normals without the triangle buffer on the ray query path |

## Layer 4 and 5: effects (built and measured in rt-trace: RTGI, RT AO, RT reflections, the denoiser, the path-traced reference)

Every effect is a Remastered switch with a raster fallback; when the plan says `Off` or the switch is off, none of these passes are recorded.

**RTGI** (`ph_rtgi.hlsl`, one-bounce diffuse, at the full size over a whole divisor: 2 for half resolution, 4 for quarter). Entry points, each one compute dispatch:

1. `prepare`: full-res device depth (and world normals if the game has them, else from depth) to a half-res position buffer and a packed guide buffer (normal and linear depth in one `float4`, ping-ponged per frame for reprojection).
2. `trace`: a cosine-weighted ray per sampled pixel. The ray budget is `rays_x4` (4 = every half-res pixel, 2 = one of each horizontal pair alternating by row and frame, 1 = one of each 2x2 block cycling over four frames). The pass runs one thread per ray, not per pixel (`FrameParams::ray_grid` gives the dispatch size), so no SIMD lane idles on a skipped pixel. A hit is lit by the sun (one shadow ray toward a jittered point on the sun's disc) plus half the sky as a stand-in for further bounces, times the hit's albedo (the albedo table indexed by the instance's user value; a game maps it to its materials). A miss takes the sky. `sky_color.w` caps the ray length (near-field GI: past it counts as open sky), which bounds traversal cost in big open scenes.
3. `temporal`: reprojects last frame's history through last frame's view-projection, keeps it when last frame's linear depth there matches within 3% and the normals agree, and blends with up to 32 frames of history.
4. `atrous`: three iterations (steps 1, 2, 4) of a 3x3 kernel (1/4, 1/2, 1/4 per axis) with normal, depth and luminance edge stops, the luminance stop widened where few samples back a pixel. Radiance, history and the ping-pong buffers are four halves (8 bytes a pixel), so the whole denoiser reads about a quarter of what the first 5x5 float version did.

The result is the mean incoming radiance over the cosine lobe at half resolution; the game's composite upsamples it depth-aware and adds `albedo * gi * strength` to its lit colour (what the game's own ambient term did).

**RT AO** (`ao` in `ph_rtgi.hlsl`): the same `prepare`, `temporal` and `atrous` around one short cosine any-hit ray per sampled pixel (length `sky_color.w`, the AO radius), writing visibility; the composite multiplies the game's ambient by it.

**Path-traced reference** (`ph_pathtrace.hlsl`): multi-bounce (next-event estimation toward the sun, Russian roulette after two bounces), progressive accumulation with no denoiser, for screenshots and for checking RTGI against ground truth.

**Parameter blocks** (`effects::FrameParams`, 288 bytes): view-projection, its inverse, last frame's, camera, sun direction and angular radius, sun and sky radiance (sky `w` = ray length cap), full and effect sizes, frame index, ray budget, depth convention, flags. `effects::DenoiseParams` carries the denoiser's settings.

**RT reflections** (`reflect_pass` in `ph_rtgi.hlsl`): on pixels whose gloss (`gloss_in`, binding 21, full res, 0 rough to 1 mirror, filled from the game's material mapping) is above zero, one ray along the view reflection, jittered in a cone that widens with roughness, its hit lit like a GI hit and a miss taking the sky; same temporal and a-trous passes. The composite blends toward it by gloss and Schlick's Fresnel. Planned: reprojection by reflection depth for mirror-like surfaces (surface reprojection lags a little there) and a roughness-aware a-trous stop.

## What another game provides

To use the core, a game (through its project, never this repository) provides:

1. **A draw capture hook.** For each draw that should be in the scene (opaque, depth-writing, not the HUD, sky or post-processing), positions in a known space and the indices. Two ways, both already proven on Aphelion:
   - captured after the vertex program (positions in a linear image of view space, every draw a mesh with an identity transform, `MeshKind::Static` keyed by a content hash so unchanged draws aren't rebuilt);
   - object-space positions plus a per-draw transform (solved from the captured vertices, or from a native renderer's own mesh and instance data), so each mesh is built once and only instances change per frame.
2. **A material mapping.** A per-instance `user` value and per-triangle material ids that index the game's albedo table (`albedo_table` in RTGI). The simplest mapping, an average colour per bound texture captured once, needs no knowledge of the game's materials.
3. **A light list.** The sun direction and radiance and the sky radiance per frame (Aphelion reads the sun from its light pre-pass shader), and for local-light shadows the light positions.
4. **Frame inputs.** Depth (and normals if available), the view-projection and last frame's, so the effects can reconstruct positions and reproject.
5. **The composite.** Where the effect's output is added: the game's lighting or post shader (Aphelion's effect switches and defines in `crates/engine/src/shaders.rs`).

Nothing else changes per game: the scene, the structures, the backends, the traversal, the denoiser and the effects are shared.

## Measured costs

All on the 16 GB M1 Pro (no ray tracing hardware), MoltenVK, GPU timestamps, median of the runs after warm-up, `rt-trace` (commands in docs/raytracing-core.md's appendix below). The test scene is the grcap2 mesh dump: every captured mesh in its own space, laid out on a grid as one instance each on a ground plane, so it exercises two levels with thousands of instances. It is a stand-in for a game frame, not a game frame: the triangle density and overlap differ.

The GPU was shared with other jobs during these runs, so single passes vary by up to about 0.4 ms between runs; the comparisons below are within one run.

**Structures (CPU, all cores).** 11,463 meshes and 1,649,416 triangles: load, prepare and build every bottom level in 0.45 s (400,209 nodes). The top level over 11,464 instances: 5.68 ms (6,260 nodes). GPU bytes for the whole scene: 151.8 MB. A game frame (Aphelion's captures: about 330,000 triangles in about 2,200 draws) is about a fifth of this.

**Traversal (software, M1 Pro, MoltenVK).** Every primary ray agrees with the CPU reference on 2,000 sampled pixels.

| Scene | Rays | Time | Rate |
| --- | --- | --- | --- |
| 400 meshes, 60k triangles, 640x360 | primary 230k | 1.92 ms | 120 Mrays/s |
| same | sun shadow | 1.00 ms | 100 Mrays/s |
| all 11,463 meshes, 1.65M triangles, 2560x1440 | primary 3.69M | 18.0 ms | 205 Mrays/s |
| same | sun shadow 1.35M | 11.5 ms | 117 Mrays/s |

The CPU reference traces 0.7 Mrays/s on one thread. A traced frame of the mesh dump: `scene-1440.png` in the run's scratch.

**RTGI at 2560x1440** (the full mesh dump, half res 1280x720 unless noted; medians of 20 frames).

| Version | prepare | trace | temporal | a-trous x3 | total |
| --- | --- | --- | --- | --- | --- |
| first: 5x5 float denoiser, 0.5 rpp, unbounded rays | 0.50 | 11.78 | 0.94 | 4.71 | 17.93 ms |
| packed guide, half-float radiance, 3x3 a-trous | 0.27 | 10.76 | 0.28 | 1.01 | 12.31 ms |
| plus rays capped at 3 units (near-field GI) | 0.27 | 9.55 | 0.28 | 1.01 | 11.10 ms |
| plus one thread per ray (no idle lanes) | 0.52 | 7.65 | 0.65 | 1.36 | 10.18 ms |
| same at 0.25 rpp | 0.96 | 3.50 | 0.55 | 1.04 | 6.04 ms |
| RT AO, 0.25 rpp, radius 0.5 | 0.46 | 1.19 | 0.43 | 1.23 | 3.30 ms |
| 400 meshes (a game-sized scene), GI 0.5 rpp | 0.64 | 7.02 | 0.71 | 1.25 | 9.62 ms |

What the steps showed: the denoiser was bandwidth-bound (4.7 to 1.0 ms from packing alone); a shorter stack (`PH_RT_STACK=32`) was slower (11.1 to 13.9 ms; the smaller array didn't buy occupancy on MoltenVK and the fallback on overflow cost more), so it stays at 64; compacting rays to one thread each took a fifth off the trace at 0.5 rpp. Diffuse GI rays are incoherent, about 60 Mrays/s counting each hit's shadow ray once, a third of the primary rate.

**Quarter resolution** (640x360 at 2560x1440, rays capped at 3 units, `--gi-scale 4`): 1 rpp 0.13 + 3.59 + 0.10 + 0.47 = 4.30 ms; 0.5 rpp 0.38 + 1.90 + 0.13 + 0.33 = 2.73 ms (`giq-gi.png`: the GI reads the same as at half resolution after the depth-aware upsample, slightly softer contact shading); the 400-mesh scene at 0.5 rpp 3.00 ms (same within the shared GPU's noise). **RT reflections** at half resolution, 0.5 rpp, a quarter of the meshes and the floor glossy: 7.25 ms, the trace 5.27 ms (reflection rays are more coherent than diffuse ones, about 87 Mrays/s).

**On a quiet GPU** (an exclusive queue slot, nothing else on the GPU; every number above shared it with other jobs and reads 40 to 60% high). Quarter resolution at 2560x1440, rays capped at 3 units, full mesh dump, median of 36 frames, two runs agreeing within 0.01 ms:

| Setting | prepare | trace | temporal | a-trous x3 | total |
| --- | --- | --- | --- | --- | --- |
| 0.5 rpp | 0.12 | 1.24 | 0.05 | 0.28 | 1.69 ms |
| 0.25 rpp | 0.12 | 0.68 | 0.08 | 0.28 | 1.15 ms |
| 0.25 rpp, reuse | 0.12 | 0.68 | 0.08 | 0.28 | 1.15 ms |

Rays already spread over frames (`rays_x4`: 0.25 rpp traces one pixel of each 2x2 block a frame, cycling over four frames, so every pixel gets a ray every fourth frame). Reuse (`flags` bit 1, `--gi-reuse`) lets each untraced pixel take its block-mate's ray at half weight when they're the same surface, which doubles the samples a frame for no measurable cost; its benefit is faster convergence after disocclusion, which this static-camera timing doesn't measure.

**Against the 2 ms target.** Met on the M1 Pro (no ray tracing hardware) at quarter resolution: 1.69 ms at 0.5 rpp, 1.15 ms at 0.25 rpp, on a scene about five times a game frame's triangles. Half resolution doesn't fit (the trace alone needs about 400 Mrays/s of incoherent rays); that is for ray tracing hardware (Metal on M3 and later, NVIDIA, AMD, Intel through the ray-query backend), where the same passes trace several times faster and the denoiser becomes the larger share.

**Path-traced reference.** 64 samples a pixel, 4 bounces, 2560x1440: 11.3 s (177 ms a sample), converged and noise-free at that count.

## Appendix: commands

```sh
cargo test -p perihelion-rt --release
cargo build --release -p perihelion-rt-harness
# primary + shadow rays over the mesh dump, PNG and rays per second
target/release/rt-trace --mesh-dir MESHDUMP/dump --size 2560x1440 --iters 10 --png scene.png
# RTGI at 2560x1440 (half-res GI, 0.5 rays per half-res pixel), 24 frames
target/release/rt-trace --mesh-dir MESHDUMP/dump --size 1280x720 --rtgi --rtgi-size 2560x1440 --rays-x4 2 --frames 24 --rtgi-png rtgi.png
# the M1 setting: quarter-res GI, rays capped at 3 units
target/release/rt-trace --mesh-dir MESHDUMP/dump --size 64x64 --rtgi --rtgi-size 2560x1440 --gi-scale 4 --rays-x4 2 --gi-dist 3
# RT AO (radius 0.5), RT reflections, a shader define for A/B (e.g. the traversal stack)
target/release/rt-trace ... --ao --gi-dist 0.5
target/release/rt-trace ... --reflect
target/release/rt-trace ... --define PH_RT_STACK=32
# path-traced reference: 64 samples, 4 bounces
target/release/rt-trace ... --pt-spp 64 --pt-bounces 4 --rtgi-png pt.png
```
