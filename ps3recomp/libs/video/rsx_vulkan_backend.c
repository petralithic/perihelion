/*
 * ps3recomp - Vulkan RSX Backend. See rsx_vulkan_backend.h.
 *
 * The file, in order:
 *   loader and device      libvulkan by dlopen, Vulkan 1.0 entry points only;
 *                          device choice, BC textures when the device has them
 *   memory, images, submit helpers
 *   vtable fallback path   the null backend's fixed-function contract:
 *                          position = attribute 0, flat colour = attribute 3
 *                          of each triangle's first vertex, texcoord0 =
 *                          attribute 8, fetched and expanded through the
 *                          shared rsx_fetch_attrib(); unit 0 decoded through
 *                          rsx_texture_decode(); depth test, no blend/stencil
 *   vtable guest programs  the same path running the decompilers' HLSL, with
 *                          whole mip chains and per-unit samplers
 *   optional window        SDL2 + swapchain; a present blits the frame into it
 *   draw engine backend    rsx_draw_backend: targets, clears, present and
 *                          readback (E1), pipelines and draws (E2), textures,
 *                          surface views and samplers (E3), depth snapshots
 *                          (E4) -- the stage names in the commit history
 *   public entry points    init picks the path, shutdown undoes everything
 *
 * Deliberately synchronous: every clear, draw and present is one one-shot
 * command buffer, submitted and waited on. Slow and trivially correct; it is
 * what lets the engine's submit_and_wait and staging reuse cost nothing, and
 * batching is the first thing to change once correctness is settled.
 *
 * Images stay in VK_IMAGE_LAYOUT_GENERAL for their whole life: legal for
 * transfers, sampling and as attachments, so there is no layout bookkeeping.
 *
 * Shaders: libs/video/vulkan/rsx_vk_fallback.{vert,frag}, embedded as SPIR-V.
 * Regenerate after editing them with:
 *   glslangValidator -V --target-env vulkan1.0 --vn rsx_vk_fallback_vert_spv \
 *       -o rsx_vk_fallback_vert.spv.h rsx_vk_fallback.vert
 *   glslangValidator -V --target-env vulkan1.0 --vn rsx_vk_fallback_frag_spv \
 *       -o rsx_vk_fallback_frag.spv.h rsx_vk_fallback.frag
 * then `expand -t 4` both outputs: glslang indents with tabs, the project
 * with spaces.
 */

/* Builds on Linux, Android and Windows (vulkan-1.dll via the loader shim). */

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
static unsigned s_eobj_gen;       /* bumped whenever a backend object handle is (re)assigned */
static int s_vk_foreign_bind;   /* a bind outside vk_eng_draw_batched: its reuse state is stale */
static unsigned long long s_vkc[8];   /* RSX_ENG_STATS: creations per window (image, memory, framebuffer, sampler, view, pipeline, buffer) */

#include "rsx_vulkan_backend.h"
#include "ps3emu/thread_name.h"   /* compile helpers name themselves: UTILITY class (off with PS3_THREAD_QOS=0) */
#include "rsx_vertex_fetch.h"
#include "rsx_texture_layout.h"
#include "rsx_vp_decompiler.h"
#include "rsx_fp_decompiler.h"
#include "rsx_shader_spirv.h"
#include "rsx_draw_engine.h"
#include "rsx_capture.h"
#include "rsx_shader_keys.h"
#include "vulkan/rsx_vk_fallback_vert.spv.h"
#include "vulkan/rsx_vk_fallback_frag.spv.h"
#include "vulkan/rsx_vk_overlay_vert.spv.h"
#include "vulkan/rsx_vk_overlay_frag.spv.h"
#include "../input/touch_controls.h"
#include "rsx_host_ui.h"
#include <math.h>
#include <stdio.h>

/* register(t48) -> the cube-array binding (see rsx_fp_cube_array_style). */
#define VK_CUBE_BINDING (RSX_SPIRV_TEXTURE_BINDING + 48u)
/* Frame inputs for replacement pixel shaders (rsx_draw_engine.h, "frame inputs"):
 * register(t60) the pass's depth as an R32F copy, register(t61) a copy of the first
 * colour target as it was before the draw (read with Load: a 17th sampler is past Metal's
 * 16 a stage, which MoltenVK inherits),
 * register(t62) the texture a replacement kept (RSX_KEEP_UNIT_<n>) earlier in the frame, and
 * register(t59) the second unit it kept (a second RSX_KEEP_UNIT_<m> in the same program). */
#define VK_FX_KEPT2_BINDING (RSX_SPIRV_TEXTURE_BINDING + 59u)
#define VK_FX_DEPTH_BINDING (RSX_SPIRV_TEXTURE_BINDING + 60u)
#define VK_FX_COLOR_BINDING (RSX_SPIRV_TEXTURE_BINDING + 61u)
#define VK_FX_KEPT_BINDING  (RSX_SPIRV_TEXTURE_BINDING + 62u)
/* Material maps of a replacement that is unit 0 of the draw (rsx_draw_backend.texture_maps):
 * register(t20) its normal map, (t21) roughness and metal, (t22) emitted light; s_vk.mat_none,
 * transparent black, where there is none. Sampled with rsx_samp[0], unit 0's sampler. */
#define VK_MAT_BINDING      (RSX_SPIRV_TEXTURE_BINDING + 20u)
#define VK_FX_DEPTH 1u
#define VK_FX_COLOR 2u
/* Flash lights (rsx_draw_engine.h): `RWByteAddressBuffer rsx_fx_lights` at binding 79,
 * which bright particles add to and a later full-screen pass reads. Layout in bytes:
 * 0 the frame count, 4 the time in ms, 8 and 12 spare; 16 the open frame's 8 tiles of 8 words; then 8
 * earlier frames of 72 words each (its time in ms, 7 spare, its 8 tiles); then 256 bytes that
 * shaders use to hand values to later passes of the same frame (a pass's constants).
 * The size and the ring live in Rust (perihelion-runtime rsx/frame_fx.rs). */
#define VK_FX_LIGHTS 4u
#define VK_FX_LIGHT_BINDING (RSX_SPIRV_TEXTURE_BINDING + 63u)
/* register(t64) rsx_history: the program's first colour target as its own draw left it last
 * frame (a temporal pass's history, saved before a HUD draws over it). While a frame has such a
 * draw, the next frame's depth-tested colour draws are offset by a sub-pixel jitter. */
#define VK_FX_HISTORY 8u
#define VK_FX_HISTORY_BINDING (RSX_SPIRV_TEXTURE_BINDING + 64u)
/* `RWTexture2D<float4> rsx_history_out` at binding 74 (rgba8): a temporal pass stores the colour it
 * returns there, so next frame's history needs no copy of its target. Two images, swapped after
 * the draw (s_taa.tex read, s_taa.out written); a 1x1 dummy (s_vk.hout_dummy) while the target
 * can't be stored to (not R8G8B8A8_UNORM, or no fragment stores), where the copy saves it. */
#define VK_FX_HISTORY_OUT 16u
#define VK_FX_HISTORY_OUT_BINDING (RSX_SPIRV_TEXTURE_BINDING + 58u)
/* `RWTexture2D<float4> rsx_hdr_gain` at binding 81 (rgba8): with HDR output, the final pass stores
 * its picture from before the HUD (rgb) and how far each pixel's highlight goes past paper white
 * (a, 0..1 of the display's headroom). The presentation pass brightens a pixel by it where the
 * frame still shows that picture, so the HUD stays at paper white. The 1x1 dummy (s_vk.hout_dummy)
 * in SDR, where nothing reads it. */
#define VK_FX_HDR_GAIN 32u
#define VK_FX_HDR_GAIN_BINDING (RSX_SPIRV_TEXTURE_BINDING + 65u)
/* Per-object motion (perihelion-runtime rsx/velocity.rs): `RWByteAddressBuffer rsx_velocity` at
 * binding 73, where a scene pipeline's velocity twin writes how far each pixel moved since last
 * frame and a blur pass reads it. Layout and packing are in the Rust module. */
#define VK_VEL_BINDING (RSX_SPIRV_TEXTURE_BINDING + 57u)
static int vk_make_dummy_cube(void);

/* SDL2 is already required off Windows (cellPad, cellAudio); here it only
 * opens the optional window. Same include style as those two. */
#include <SDL2/SDL.h>
#include <SDL2/SDL_vulkan.h>
#include <stdio.h>

#ifdef _WIN32
/* The loader is vulkan-1.dll; a tiny dlopen shim keeps one loading path. */
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  define RTLD_NOW 0
#  define RTLD_LOCAL 0
static void* dlopen(const char* name, int flags) { (void)flags; return (void*)LoadLibraryA(name); }
static void* dlsym(void* lib, const char* sym) { return (void*)GetProcAddress((HMODULE)lib, sym); }
static int dlclose(void* lib) { return FreeLibrary((HMODULE)lib) ? 0 : -1; }
static const char* dlerror(void)
{
    static char buf[64];
    snprintf(buf, sizeof buf, "Win32 error %lu", (unsigned long)GetLastError());
    return buf;
}
#else
#  include <dlfcn.h>
#endif
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "rsx_vk_cache_file.h"

/* ---------------------------------------------------------------------------
 * Run-time loaded entry points (Vulkan 1.0 core only)
 * -------------------------------------------------------------------------*/
#define VK_GLOBAL_FNS(X) X(vkCreateInstance)
#define VK_INSTANCE_FNS(X) \
    X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) \
    X(vkGetPhysicalDeviceProperties) X(vkGetPhysicalDeviceQueueFamilyProperties) \
    X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceFormatProperties) \
    X(vkGetPhysicalDeviceFeatures) \
    X(vkCreateDevice) X(vkGetDeviceProcAddr) X(vkEnumerateDeviceExtensionProperties)
#define VK_DEVICE_FNS(X) \
    X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkDeviceWaitIdle) \
    X(vkCreateImage) X(vkDestroyImage) X(vkGetImageMemoryRequirements) X(vkBindImageMemory) \
    X(vkCreateImageView) X(vkDestroyImageView) \
    X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkBindBufferMemory) \
    X(vkAllocateMemory) X(vkFreeMemory) X(vkMapMemory) X(vkUnmapMemory) \
    X(vkInvalidateMappedMemoryRanges) \
    X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) \
    X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkResetCommandBuffer) \
    X(vkCreateFence) X(vkDestroyFence) X(vkWaitForFences) X(vkResetFences) X(vkQueueSubmit) \
    X(vkCreateRenderPass) X(vkDestroyRenderPass) X(vkCreateFramebuffer) X(vkDestroyFramebuffer) \
    X(vkCreateShaderModule) X(vkDestroyShaderModule) \
    X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) \
    X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) \
    X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) X(vkResetDescriptorPool) \
    X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) \
    X(vkCreateGraphicsPipelines) X(vkDestroyPipeline) \
    X(vkCreatePipelineCache) X(vkGetPipelineCacheData) X(vkDestroyPipelineCache) X(vkMergePipelineCaches) \
    X(vkCreateSampler) X(vkDestroySampler) \
    X(vkCmdPipelineBarrier) X(vkCmdClearColorImage) X(vkCmdClearDepthStencilImage) \
    X(vkCmdCopyImageToBuffer) X(vkCmdCopyBufferToImage) X(vkCmdCopyImage) \
    X(vkCmdFillBuffer) X(vkCmdCopyBuffer) X(vkCmdUpdateBuffer) \
    X(vkCmdBeginRenderPass) X(vkCmdEndRenderPass) X(vkCmdBindPipeline) \
    X(vkCmdBindVertexBuffers) X(vkCmdBindDescriptorSets) X(vkCmdPushConstants) \
    X(vkCmdSetViewport) X(vkCmdSetScissor) X(vkCmdDraw) \
    X(vkCmdSetStencilReference) X(vkCmdBindIndexBuffer) X(vkCmdDrawIndexed) \
    X(vkCreateSemaphore) X(vkDestroySemaphore) X(vkCmdBlitImage) X(vkCmdSetDepthBias) X(vkCmdSetBlendConstants) \
    X(vkCmdClearAttachments) \
    X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkCmdResetQueryPool) X(vkCmdWriteTimestamp) X(vkGetQueryPoolResults)
/* Window-system entry points, loaded only when a window was requested, so a
 * headless run never depends on a driver that can present. */
#define VK_WSI_INSTANCE_FNS(X) \
    X(vkDestroySurfaceKHR) X(vkGetPhysicalDeviceSurfaceSupportKHR) \
    X(vkGetPhysicalDeviceSurfaceCapabilitiesKHR) X(vkGetPhysicalDeviceSurfaceFormatsKHR) \
    X(vkGetPhysicalDeviceSurfacePresentModesKHR)
#define VK_WSI_DEVICE_FNS(X) \
    X(vkCreateSwapchainKHR) X(vkDestroySwapchainKHR) X(vkGetSwapchainImagesKHR) \
    X(vkAcquireNextImageKHR) X(vkQueuePresentKHR)

#define VK_DECLARE(name) static PFN_##name p##name;
static PFN_vkGetInstanceProcAddr pvkGetInstanceProcAddr;
VK_GLOBAL_FNS(VK_DECLARE)
VK_INSTANCE_FNS(VK_DECLARE)
VK_DEVICE_FNS(VK_DECLARE)
VK_WSI_INSTANCE_FNS(VK_DECLARE)
VK_WSI_DEVICE_FNS(VK_DECLARE)

/* ---------------------------------------------------------------------------
 * Backend state
 * -------------------------------------------------------------------------*/
typedef struct vk_vertex {
    float pos[4];
    float col[4];
    float uv[2];
} vk_vertex;

typedef struct vk_buffer {
    VkBuffer       buf;
    VkDeviceMemory mem;
    void*          ptr;
    VkDeviceSize   size;
    int            coherent;
} vk_buffer;

typedef struct vk_image {
    VkImage        img;
    VkDeviceMemory mem;           /* a pool block's memory when `sub` is set */
    VkImageView    view;
    u32            sub;           /* piece of the image memory pool, 0 = own allocation */
} vk_image;

typedef struct {
    vk_image image;
    u32 width, height;
} vk_transfer_image;

typedef struct {
    VkSemaphore semaphore;
    VkFence done;
    int pending;
} vk_acquire_sync;

#define VK_SAMPLER_CACHE 32
#define VK_PIPELINE_SLOTS (2 * 2 * 8)   /* ztest x zwrite x compare op */

typedef struct vk_state {
    void*            lib;
    VkInstance       instance;
    VkPhysicalDevice phys;
    VkDevice         device;
    VkQueue          queue;
    u32              queue_family;
    VkPhysicalDeviceMemoryProperties memprops;

    u32              width, height;   /* the display image: the guest's x res_scale */
    u32              guest_w, guest_h; /* the display size the guest renders for */
    float            aniso;           /* APH_ANISO, 0 = off              */
    float            max_aniso;       /* the device's limit, 0 = no anisotropy */
    int              trilinear;       /* APH_TRILINEAR=1                 */
    vk_image         color;           /* R8G8B8A8_UNORM                 */
    vk_image         depth;           /* D32_SFLOAT or fallback         */
    VkFormat         depth_format;
    /* The engine's depth targets: depth AND stencil (RSX zeta is Z24S8).
     * A Crack in Time masks its light volumes with two-sided stencil; on a
     * depth-only format Vulkan passes every stencil test, and each volume
     * lit or shadowed its whole screen rectangle -- the box around Ratchet. */
    int              depth_clamp_ok;
    VkFormat         eng_depth_format;
    VkImageAspectFlags eng_depth_aspect;
    int              depth_can_blit;  /* 0 = unknown, 1 = supported, -1 = unavailable */
    vk_buffer        depth_transfer;
    vk_transfer_image depth_src, depth_dst;

    VkRenderPass     render_pass;
    VkFramebuffer    framebuffer;
    VkShaderModule   vs, fs;
    VkDescriptorSetLayout set_layout;
    VkDescriptorPool desc_pool;
    VkDescriptorSet  desc_set;
    VkPipelineLayout pipe_layout;
    VkPipeline       pipelines[VK_PIPELINE_SLOTS];
    VkSampler        sampler;

    vk_image         dummy;           /* 1x1 magenta: "nothing bound"    */
    vk_image         mat_none;        /* 1x1 transparent black: no material map (VK_MAT_BINDING) */
    vk_image         hout_dummy;      /* 1x1 rgba8 storage image: no history store (VK_FX_HISTORY_OUT_BINDING) */
    vk_buffer        fx_lights;       /* the flash lights' buffer (VK_FX_LIGHTS), always bound */
    int              fx_lights_ok;    /* the device lets pixel shaders write buffers */
    vk_image         dummy_cube;      /* 1x1x6 cube: an engine draw's unbound cube unit */
    vk_image         eng_unbound;     /* 1x1: an engine draw's unbound 2D unit (ph_eng_unbound_texel) */
    vk_image         tex[RSX_MAX_TEXTURES];   /* decoded guest textures  */
    int              tex_ready[RSX_MAX_TEXTURES];
    /* Guest path only: each unit's sampler, built from its wrap, filter and
     * LOD registers (the fallback path keeps `sampler`, the null backend's
     * nearest + repeat). Cached by register value; VK_NULL_HANDLE = use
     * `sampler`. */
    VkSampler        tex_sampler[RSX_MAX_TEXTURES];
    struct { u64 key; VkSampler s; } samp_cache[VK_SAMPLER_CACHE];
    u32              samp_count;

    vk_buffer        vertices;        /* expanded triangle list          */
    vk_vertex*       cpu_verts;
    size_t           cpu_cap, cpu_count;

    vk_buffer        readback;
    VkCommandPool    pool;
    VkCommandBuffer  cmd;
    VkFence          fence;

    /* Optional window (PS3RECOMP_VK_WINDOW=1). Rendering stays offscreen
     * either way -- readback and the tests are unchanged -- and a present
     * additionally blits the frame into the window's swapchain. */
    int              eng_active;      /* the register-file engine drives us */
    int              bc_ok;           /* textureCompressionBC enabled       */
    int              astc_ok;         /* textureCompressionASTC_LDR enabled */
    u32              max_tex_h;       /* maxImageDimension2D (vk_eng_texture_create) */
    int              windowed;
    SDL_Window*      window;
    const char*      inst_exts[16];
    u32              inst_ext_count;
    VkSurfaceKHR     surface;
    VkSwapchainKHR   swapchain;
    VkExtent2D       sc_extent;
    VkSurfaceTransformFlagBitsKHR sc_transform;
    int              sc_out;        /* what the swapchain carries: rsx::hdr OUT_* (0 SDR) */
    VkFormat         sc_fmt;        /* the swapchain's format */
    int              sc_rt;         /* its images take colour attachment: the HDR pass draws into them */
    int              has_colorspace; /* VK_EXT_swapchain_colorspace enabled */
    u32              sc_count;
    VkImage*         sc_images;
    VkSemaphore*     sc_done;       /* per image: the present waits on it */
    vk_acquire_sync  acquire;
    double           hold_seconds;

    const rsx_state* state;           /* live RSX state, for draws       */
    u32              clear_argb;
    u32              last_center;
    u32              presented;
    const char*      dump_path;
} vk_state;

static vk_state s_vk;
static void vk_apply_filter_options(const rsx_host_options* o);

#define VK_LOG(...)  fprintf(stderr, "[RSX vulkan] " __VA_ARGS__)
static void vk_device_lost_report(VkResult r);
#define VK_CHECK(call, what)                                               \
    do { VkResult r_ = (call);                                             \
         if (r_ != VK_SUCCESS) {                                           \
             vk_device_lost_report(r_);                                    \
             VK_LOG("%s failed (VkResult %d)\n", (what), (int)r_);         \
             return -1; } } while (0)

/* ---------------------------------------------------------------------------
 * Loading
 * -------------------------------------------------------------------------*/
#ifdef __APPLE__
#ifndef PS3RECOMP_VULKAN_LOADER_PATH
#define PS3RECOMP_VULKAN_LOADER_PATH "libvulkan.1.dylib"
#endif
static const char* s_vk_apple_loaded_path;

static const char* vk_apple_loader(void)
{
    const char* configured = getenv("PS3RECOMP_VULKAN_LIBRARY");
    return configured && *configured ? configured : PS3RECOMP_VULKAN_LOADER_PATH;
}
#endif

static int vk_load_library(void)
{
#if defined(__APPLE__)
    const char* names[] = { vk_apple_loader(), "libvulkan.dylib" };
#elif defined(_WIN32)
    static const char* names[] = { "vulkan-1.dll" };
#else
    static const char* names[] = { "libvulkan.so.1", "libvulkan.so" };
#endif
    for (size_t i = 0; i < sizeof names / sizeof names[0] && !s_vk.lib; i++) {
        s_vk.lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
#ifdef __APPLE__
        if (s_vk.lib) s_vk_apple_loaded_path = names[i];
#endif
    }
    if (!s_vk.lib) {
        VK_LOG("no Vulkan loader found: %s\n", dlerror());
        return -1;
    }
    pvkGetInstanceProcAddr =
        (PFN_vkGetInstanceProcAddr)dlsym(s_vk.lib, "vkGetInstanceProcAddr");
    if (!pvkGetInstanceProcAddr) { VK_LOG("libvulkan has no vkGetInstanceProcAddr\n"); return -1; }
#define LOAD_G(name) \
    if (!(p##name = (PFN_##name)pvkGetInstanceProcAddr(VK_NULL_HANDLE, #name))) \
        { VK_LOG("missing global function " #name "\n"); return -1; }
    VK_GLOBAL_FNS(LOAD_G)
    return 0;
}

static int vk_load_instance_functions(void)
{
#define LOAD_I(name) \
    if (!(p##name = (PFN_##name)pvkGetInstanceProcAddr(s_vk.instance, #name))) \
        { VK_LOG("missing instance function " #name "\n"); return -1; }
    VK_INSTANCE_FNS(LOAD_I)
    return 0;
}

static int vk_has_instance_extension(const char* name)
{
    PFN_vkEnumerateInstanceExtensionProperties enumerate =
        (PFN_vkEnumerateInstanceExtensionProperties)pvkGetInstanceProcAddr(
            VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties");
    u32 n = 0;
    if (!enumerate || enumerate(NULL, &n, NULL) != VK_SUCCESS || n == 0) return 0;
    VkExtensionProperties* ext = malloc(n * sizeof *ext);
    if (!ext) return 0;
    int found = 0;
    VkResult result = enumerate(NULL, &n, ext);
    if (result == VK_SUCCESS || result == VK_INCOMPLETE)
        for (u32 i = 0; i < n && !found; i++) found = strcmp(ext[i].extensionName, name) == 0;
    free(ext);
    return found;
}

static int vk_load_wsi_instance_functions(void)
{
    VK_WSI_INSTANCE_FNS(LOAD_I)
    return 0;
}

static int vk_load_device_functions(void)
{
#define LOAD_D(name) \
    if (!(p##name = (PFN_##name)pvkGetDeviceProcAddr(s_vk.device, #name))) \
        { VK_LOG("missing device function " #name "\n"); return -1; }
    VK_DEVICE_FNS(LOAD_D)
    return 0;
}

static int vk_load_wsi_device_functions(void)
{
    VK_WSI_DEVICE_FNS(LOAD_D)
    return 0;
}

/* VK_EXT_device_fault, when the driver has it: what the GPU tripped on when
 * the device is lost (page fault and its address, watchdog timeout, the
 * vendor's own codes), logged once. Without it a lost device says nothing
 * beyond VK_ERROR_DEVICE_LOST. */
static PFN_vkGetDeviceFaultInfoEXT pvkGetDeviceFaultInfoEXT;
static int s_vk_pcc;   /* VK_EXT_pipeline_creation_cache_control on: vk_eng_variant compiles new pipelines in the background */
/* macOS: the thread that owns the window (the process main thread) pumps
 * events from inside long work too -- renderer init, pipeline builds -- so
 * the window server never sees it stop answering (the beach ball). */
static void vk_keep_responsive(void);
static void vk_device_lost_report(VkResult r)
{
    static int done;
    if (r != VK_ERROR_DEVICE_LOST || done) return;
    done = 1;
    VK_LOG("DEVICE LOST -- the GPU stopped this process's work (driver reset)\n");
    if (!pvkGetDeviceFaultInfoEXT || !s_vk.device) { VK_LOG("device fault: no VK_EXT_device_fault, no details\n"); return; }
    VkDeviceFaultCountsEXT c = { .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT };
    if (pvkGetDeviceFaultInfoEXT(s_vk.device, &c, NULL) != VK_SUCCESS && !c.addressInfoCount && !c.vendorInfoCount) {
        VK_LOG("device fault: no report\n"); return;
    }
    if (c.addressInfoCount > 64) c.addressInfoCount = 64;
    if (c.vendorInfoCount > 64) c.vendorInfoCount = 64;
    c.vendorBinarySize = 0;
    VkDeviceFaultAddressInfoEXT ai[64]; VkDeviceFaultVendorInfoEXT vi[64];
    memset(ai, 0, sizeof ai); memset(vi, 0, sizeof vi);
    VkDeviceFaultInfoEXT fi = { .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT,
                                .pAddressInfos = c.addressInfoCount ? ai : NULL,
                                .pVendorInfos = c.vendorInfoCount ? vi : NULL };
    const VkResult fr = pvkGetDeviceFaultInfoEXT(s_vk.device, &c, &fi);
    /* Refused: nothing in fi/ai/vi is meaningful (the reporter must not be
     * what crashes during a device loss). */
    if (fr != VK_SUCCESS && fr != VK_INCOMPLETE) { VK_LOG("device fault: query failed (VkResult %d)\n", (int)fr); return; }
    fi.description[VK_MAX_DESCRIPTION_SIZE - 1] = 0;
    for (u32 i = 0; i < c.vendorInfoCount; i++) vi[i].description[VK_MAX_DESCRIPTION_SIZE - 1] = 0;
    VK_LOG("device fault (VkResult %d): \"%s\", %u address(es), %u vendor record(s)\n",
           (int)fr, fi.description, c.addressInfoCount, c.vendorInfoCount);
    static const char* kind[] = { "none", "read (invalid)", "write (invalid)", "execute (invalid)",
                                  "instruction pointer unknown", "instruction pointer invalid",
                                  "instruction pointer fault" };
    for (u32 i = 0; i < c.addressInfoCount; i++)
        VK_LOG("device fault: %s at 0x%llX (+/- 0x%llX)\n",
               (u32)ai[i].addressType < 7u ? kind[ai[i].addressType] : "?",
               (unsigned long long)ai[i].reportedAddress, (unsigned long long)ai[i].addressPrecision);
    for (u32 i = 0; i < c.vendorInfoCount; i++)
        VK_LOG("device fault: vendor \"%s\" code 0x%llX data 0x%llX\n", vi[i].description,
               (unsigned long long)vi[i].vendorFaultCode, (unsigned long long)vi[i].vendorFaultData);
}

/* ---------------------------------------------------------------------------
 * Device selection: PS3RECOMP_VK_DEVICE if set, else the first discrete GPU,
 * else integrated, else anything that is not a CPU rasteriser, else whatever
 * is there (llvmpipe/lavapipe on a GPU-less CI runner).
 * -------------------------------------------------------------------------*/
static int vk_device_rank(VkPhysicalDeviceType t)
{
    switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return 4;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU:            return 0;
    default:                                     return 1;
    }
}

static int vk_find_graphics_queue(VkPhysicalDevice pd, u32* family)
{
    u32 n = 0;
    pvkGetPhysicalDeviceQueueFamilyProperties(pd, &n, NULL);
    if (n == 0 || n > 64) return -1;
    VkQueueFamilyProperties props[64];
    pvkGetPhysicalDeviceQueueFamilyProperties(pd, &n, props);
    for (u32 i = 0; i < n; i++) {
        if (!(props[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
        if (s_vk.windowed) {           /* the same queue must also present */
            VkBool32 ok = VK_FALSE;
            if (pvkGetPhysicalDeviceSurfaceSupportKHR(pd, i, s_vk.surface, &ok) != VK_SUCCESS || !ok)
                continue;
        }
        *family = i; return 0;
    }
    return -1;
}

static int vk_has_device_extension(VkPhysicalDevice pd, const char* name)
{
    u32 n = 0;
    if (pvkEnumerateDeviceExtensionProperties(pd, NULL, &n, NULL) != VK_SUCCESS || n == 0) return 0;
    VkExtensionProperties* e = (VkExtensionProperties*)malloc(n * sizeof *e);
    if (!e) return 0;
    int found = 0;
    if (pvkEnumerateDeviceExtensionProperties(pd, NULL, &n, e) == VK_SUCCESS)
        for (u32 i = 0; i < n && !found; i++) found = strcmp(e[i].extensionName, name) == 0;
    free(e);
    return found;
}

static int vk_pick_device(void)
{
    u32 n = 0;
    VK_CHECK(pvkEnumeratePhysicalDevices(s_vk.instance, &n, NULL), "vkEnumeratePhysicalDevices");
    if (n == 0) { VK_LOG("no Vulkan physical devices\n"); return -1; }
    if (n > 16) n = 16;
    VkPhysicalDevice devs[16];
    VK_CHECK(pvkEnumeratePhysicalDevices(s_vk.instance, &n, devs), "vkEnumeratePhysicalDevices");

    int best = -1, best_rank = -1;
    u32 best_family = 0;
    const char* forced = getenv("PS3RECOMP_VK_DEVICE");
    for (u32 i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p;
        pvkGetPhysicalDeviceProperties(devs[i], &p);
        u32 fam;
        int usable = vk_find_graphics_queue(devs[i], &fam) == 0;
        if (usable && s_vk.windowed) {
            VkSurfaceCapabilitiesKHR caps;
            /* The present path blits the rendered frame into the swapchain. */
            usable = vk_has_device_extension(devs[i], VK_KHR_SWAPCHAIN_EXTENSION_NAME) &&
                     pvkGetPhysicalDeviceSurfaceCapabilitiesKHR(devs[i], s_vk.surface, &caps) == VK_SUCCESS &&
                     (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        }
        VK_LOG("device %u: %s (type %d, api %u.%u.%u)%s\n", i, p.deviceName,
               (int)p.deviceType, VK_API_VERSION_MAJOR(p.apiVersion),
               VK_API_VERSION_MINOR(p.apiVersion), VK_API_VERSION_PATCH(p.apiVersion),
               usable ? "" : (s_vk.windowed ? " -- cannot present to the window"
                                            : " -- no graphics queue"));
        if (!usable) continue;
        if (forced) {
            if ((u32)atoi(forced) == i) { best = (int)i; best_family = fam; break; }
            continue;
        }
        int rank = vk_device_rank(p.deviceType);
        if (rank > best_rank) { best = (int)i; best_family = fam; best_rank = rank; }
    }
    if (best < 0) {
        if (forced) VK_LOG("PS3RECOMP_VK_DEVICE=%s is not a usable device\n", forced);
        else if (s_vk.windowed) VK_LOG("no Vulkan device can copy frames to the window\n");
        else                   VK_LOG("no usable Vulkan device with a graphics queue\n");
        return -1;
    }
    s_vk.phys = devs[best];
    s_vk.queue_family = best_family;
    pvkGetPhysicalDeviceMemoryProperties(s_vk.phys, &s_vk.memprops);
    VkPhysicalDeviceProperties p;
    pvkGetPhysicalDeviceProperties(s_vk.phys, &p);
    s_vk.max_tex_h = p.limits.maxImageDimension2D;
    VK_LOG("using device %d: %s\n", best, p.deviceName);
    return 0;
}

/* ---------------------------------------------------------------------------
 * Memory, images, buffers
 * -------------------------------------------------------------------------*/
static int vk_find_memory_type(u32 type_bits, VkMemoryPropertyFlags want, u32* out)
{
    for (u32 i = 0; i < s_vk.memprops.memoryTypeCount; i++)
        if ((type_bits & (1u << i)) &&
            (s_vk.memprops.memoryTypes[i].propertyFlags & want) == want) {
            *out = i; return 0;
        }
    return -1;
}

/* Device memory allocations alive (Windows drivers allow 4096 at once):
 * every vkAllocateMemory / vkFreeMemory goes through these two. */
static volatile long s_live_allocs;
static VkResult vk_alloc_mem(const VkMemoryAllocateInfo* mai, VkDeviceMemory* m)
{
    const VkResult r = pvkAllocateMemory(s_vk.device, mai, NULL, m);
    if (r == VK_SUCCESS) __atomic_add_fetch(&s_live_allocs, 1, __ATOMIC_RELAXED);
    return r;
}
static void vk_free_mem(VkDeviceMemory m)
{
    if (!m) return;
    pvkFreeMemory(s_vk.device, m, NULL);
    __atomic_sub_fetch(&s_live_allocs, 1, __ATOMIC_RELAXED);
}

/* ---------------------------------------------------------------------------
 * Image memory pool.
 *
 * Every image used to get a vkAllocateMemory of its own. The texture cache
 * alone holds thousands of images (a level streams new ones all the time),
 * Windows drivers allow 4096 allocations in all (maxMemoryAllocationCount),
 * so the texture count had to stay low and evict constantly, and each
 * allocation costs the driver far more than carving a piece out of a block.
 * Images of up to RSX_VK_POOL_KB (4096) now take a piece of a 16 MB block,
 * from rsx::block_heap (Rust): best fit in 4 KB units at the alignment the
 * image asks for, a freed piece merging with the free space beside it. Only
 * optimal-tiling images live in the blocks, so bufferImageGranularity never
 * applies. A block left empty goes back to the driver when another empty
 * block of its memory type is kept already. RSX_VK_POOL=0: an allocation per
 * image, as before.
 *
 * The blocks were 64 MB, split buddy-style into power-of-two pieces: a
 * mipmapped texture is a third over a power of two, so most pieces were half
 * empty. At 2x in A Crack in Time, 93 MB of images took 138 MB of pieces and
 * 192 MB of blocks.
 * -------------------------------------------------------------------------*/
typedef struct BlockHeap BlockHeap;                                       /* rsx::block_heap */
BlockHeap* rsx_block_heap_new(uint64_t chunk_bytes, uint64_t unit);
void       rsx_block_heap_add_chunk(BlockHeap* heap, uint64_t index);
int        rsx_block_heap_remove_chunk(BlockHeap* heap, uint64_t index);
int64_t    rsx_block_heap_alloc(BlockHeap* heap, uint64_t bytes, uint64_t align);
uint64_t   rsx_block_heap_free(BlockHeap* heap, uint64_t off);
uint64_t   rsx_block_heap_block_bytes(const BlockHeap* heap, uint64_t bytes);
void       rsx_block_heap_drop(BlockHeap* heap);

#define VK_POOL_UNIT_LOG2  12u
#define VK_POOL_BLOCK_LOG2 24u
#define VK_POOL_MAX_BLOCKS 255u
typedef struct {
    VkDeviceMemory mem;
    u32  type;
    u64  used;                                 /* bytes of pieces in use */
} vk_pool_blk;
static vk_pool_blk* s_pool[VK_POOL_MAX_BLOCKS];
static BlockHeap*   s_pool_heap[VK_MAX_MEMORY_TYPES];   /* one offset space per memory type, block j at j << VK_POOL_BLOCK_LOG2 */
static u32 s_pool_n, s_pool_blocks, s_pool_pieces;
static long s_pool_max = -1;                   /* largest pooled image, bytes; 0 = off */
static SDL_SpinLock s_pool_lock;

/* Give back a piece (vk_image.sub: its offset in 4 KB units, plus one). */
static void vk_pool_free(u32 sub)
{
    const u64 off = (u64)(sub - 1u) << VK_POOL_UNIT_LOG2;
    const u32 bi = (u32)(off >> VK_POOL_BLOCK_LOG2);
    SDL_AtomicLock(&s_pool_lock);
    vk_pool_blk* b = bi < VK_POOL_MAX_BLOCKS ? s_pool[bi] : NULL;
    const u64 n = b ? rsx_block_heap_free(s_pool_heap[b->type], off) : 0;
    if (n) {
        b->used -= n;
        s_pool_pieces--;
        if (!b->used)
            for (u32 j = 0; j < s_pool_n; j++)
                if (j != bi && s_pool[j] && s_pool[j]->type == b->type && !s_pool[j]->used) {
                    rsx_block_heap_remove_chunk(s_pool_heap[b->type], bi);
                    vk_free_mem(b->mem);
                    free(b); s_pool[bi] = NULL; s_pool_blocks--;
                    break;
                }
    }
    SDL_AtomicUnlock(&s_pool_lock);
}

/* A piece of `bytes` aligned to `align` from memory type `type`: its block's
 * memory and offset; 0 when the pool cannot serve it. */
static u32 vk_pool_alloc(u32 type, VkDeviceSize bytes, VkDeviceSize align, VkDeviceMemory* mem, VkDeviceSize* off)
{
    if (type >= VK_MAX_MEMORY_TYPES || bytes > ((VkDeviceSize)1u << VK_POOL_BLOCK_LOG2) ||
        (align & (align - 1u)) || align > ((VkDeviceSize)1u << VK_POOL_BLOCK_LOG2)) return 0;
    u32 sub = 0;
    SDL_AtomicLock(&s_pool_lock);
    if (!s_pool_heap[type]) s_pool_heap[type] = rsx_block_heap_new(1ull << VK_POOL_BLOCK_LOG2, 1ull << VK_POOL_UNIT_LOG2);
    BlockHeap* const hp = s_pool_heap[type];
    long long at = hp ? (long long)rsx_block_heap_alloc(hp, bytes, align) : -1;
    if (at < 0 && hp) {
        u32 j = 0;
        while (j < VK_POOL_MAX_BLOCKS && s_pool[j]) j++;
        vk_pool_blk* b = j < VK_POOL_MAX_BLOCKS ? (vk_pool_blk*)calloc(1, sizeof *b) : NULL;
        if (b) {
            VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                         .allocationSize = (VkDeviceSize)1u << VK_POOL_BLOCK_LOG2, .memoryTypeIndex = type };
            if ((s_vkc[1]++, vk_alloc_mem(&mai, &b->mem)) == VK_SUCCESS) {
                b->type = type;
                s_pool[j] = b;
                if (j >= s_pool_n) s_pool_n = j + 1u;
                s_pool_blocks++;
                rsx_block_heap_add_chunk(hp, j);
                at = (long long)rsx_block_heap_alloc(hp, bytes, align);
                static u32 logs;
                if (logs < 64u) { logs++;
                    VK_LOG("image pool: %u blocks of %u MB (memory type %u), %u images in them\n",
                           s_pool_blocks, 1u << (VK_POOL_BLOCK_LOG2 - 20u), type, s_pool_pieces + (at >= 0 ? 1u : 0u)); }
            } else {
                free(b);
            }
        }
    }
    if (at >= 0) {
        vk_pool_blk* b = s_pool[(u64)at >> VK_POOL_BLOCK_LOG2];
        b->used += rsx_block_heap_block_bytes(hp, bytes);
        *mem = b->mem;
        *off = (VkDeviceSize)at & (((VkDeviceSize)1u << VK_POOL_BLOCK_LOG2) - 1u);
        sub = (u32)((u64)at >> VK_POOL_UNIT_LOG2) + 1u;
        s_pool_pieces++;
    }
    SDL_AtomicUnlock(&s_pool_lock);
    return sub;
}

static void vk_pool_shutdown(void)
{
    for (u32 j = 0; j < s_pool_n; j++)
        if (s_pool[j]) { vk_free_mem(s_pool[j]->mem); free(s_pool[j]); s_pool[j] = NULL; }
    for (u32 t = 0; t < VK_MAX_MEMORY_TYPES; t++) { rsx_block_heap_drop(s_pool_heap[t]); s_pool_heap[t] = NULL; }
    s_pool_n = s_pool_blocks = s_pool_pieces = 0;
}

/* For the [mem] log line (game/main.cpp): the image pool's bytes in use, its
 * blocks' total and their count. A block goes back to the driver only when
 * nothing in it is live, so blocks that keep being added while `live` stays
 * well below the total means pieces scattered over them (fragmentation). */
void rsx_vk_pool_stats(unsigned long long* live, unsigned long long* cap, unsigned* blocks)
{
    unsigned long long l = 0; unsigned n = 0;
    SDL_AtomicLock(&s_pool_lock);
    for (u32 j = 0; j < s_pool_n; j++)
        if (s_pool[j]) { l += s_pool[j]->used; n++; }
    SDL_AtomicUnlock(&s_pool_lock);
    if (live) *live = l;
    if (cap) *cap = (unsigned long long)n << VK_POOL_BLOCK_LOG2;
    if (blocks) *blocks = n;
}

#ifdef _WIN32
#define COBJMACROS
#include <dxgi1_4.h>
/* This process's use of the GPU's own memory and the budget Windows gives it
 * (DXGI 1.4, on the adapter with the most dedicated memory), in MB; -1 when
 * unknown. The owner's v60 Axiom fight ran out (50 failed image allocations
 * at 2.0x), with no way to tell from the log how full it was. */
static int vk_vram_mb(unsigned* used, unsigned* budget)
{
    static IDXGIAdapter3* ad; static int tried;
    if (!tried) {
        tried = 1;
        static const GUID iid_f1 = { 0x770aae78, 0xf26f, 0x4dba, { 0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87 } };
        static const GUID iid_a3 = { 0x645967a4, 0x1392, 0x4310, { 0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd } };
        typedef HRESULT (WINAPI *cf_t)(REFIID, void**);
        HMODULE m = LoadLibraryA("dxgi.dll");
        cf_t cf = m ? (cf_t)(void*)GetProcAddress(m, "CreateDXGIFactory1") : NULL;
        IDXGIFactory1* f = NULL;
        if (cf && SUCCEEDED(cf(&iid_f1, (void**)&f))) {
            IDXGIAdapter1* a; SIZE_T best = 0;
            for (UINT i = 0; IDXGIFactory1_EnumAdapters1(f, i, &a) == S_OK; i++) {
                DXGI_ADAPTER_DESC1 d; IDXGIAdapter3* a3 = NULL;
                if (SUCCEEDED(IDXGIAdapter1_GetDesc1(a, &d)) && d.DedicatedVideoMemory > best &&
                    SUCCEEDED(IDXGIAdapter1_QueryInterface(a, &iid_a3, (void**)&a3))) {
                    if (ad) IDXGIAdapter3_Release(ad);
                    ad = a3; best = d.DedicatedVideoMemory;
                }
                IDXGIAdapter1_Release(a);
            }
            IDXGIFactory1_Release(f);
        }
    }
    DXGI_QUERY_VIDEO_MEMORY_INFO mi;
    if (!ad || FAILED(IDXGIAdapter3_QueryVideoMemoryInfo(ad, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mi))) return -1;
    *used = (unsigned)(mi.CurrentUsage >> 20); *budget = (unsigned)(mi.Budget >> 20);
    return 0;
}
#else
static int vk_vram_mb(unsigned* used, unsigned* budget) { (void)used; (void)budget; return -1; }
#endif
static void vk_bt_reclaim(void);
static int s_img_transient;   /* vk_image_memory: the image is a transient attachment */

/* Memory for a created image: a pool piece, else an allocation of its own;
 * bound, with im->mem and im->sub filled in. */
extern volatile int g_rsx_vram_pressure;   /* rsx_draw_engine.c: evict at the next budget pass */
static int s_img_lazy_logged;
static int vk_image_memory(vk_image* im)
{
    VkMemoryRequirements req;
    pvkGetImageMemoryRequirements(s_vk.device, im->img, &req);
    u32 type;
    /* A transient attachment (vk_create_transient_image): memory that exists
     * only while a pass runs, where the driver has it (tile memory on Apple
     * GPUs: memoryless). */
    if (s_img_transient &&
        vk_find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT, &type) == 0) {
        VkMemoryAllocateInfo lai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                     .allocationSize = req.size, .memoryTypeIndex = type };
        if ((s_vkc[1]++, vk_alloc_mem(&lai, &im->mem)) == VK_SUCCESS) {
            if (pvkBindImageMemory(s_vk.device, im->img, im->mem, 0) == VK_SUCCESS) {
                if (!s_img_lazy_logged++) VK_LOG("engine: transient attachments in lazily allocated memory (type %u)%c", type, 10);
                return 0;
            }
            vk_free_mem(im->mem); im->mem = VK_NULL_HANDLE;
        }
    }
    if (vk_find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &type) &&
        vk_find_memory_type(req.memoryTypeBits, 0, &type)) {
        VK_LOG("no memory type for an image\n"); return -1;
    }
    if (s_pool_max < 0) {
        const char* e = getenv("RSX_VK_POOL"); const char* kb = getenv("RSX_VK_POOL_KB");
        const long v = kb ? atol(kb) : 0;
        s_pool_max = e && *e == '0' ? 0 : (v > 0 ? v : 4096) << 10;
        if (s_pool_max > (1l << VK_POOL_BLOCK_LOG2)) s_pool_max = 1l << VK_POOL_BLOCK_LOG2;
    }
    im->sub = 0;
    if (s_pool_max && req.size <= (VkDeviceSize)s_pool_max) {
        VkDeviceMemory mem; VkDeviceSize off;
        const u32 sub = vk_pool_alloc(type, req.size, req.alignment, &mem, &off);
        if (sub) {
            if (pvkBindImageMemory(s_vk.device, im->img, mem, off) == VK_SUCCESS) { im->mem = mem; im->sub = sub; return 0; }
            vk_pool_free(sub);
        }
    }
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                 .allocationSize = req.size, .memoryTypeIndex = type };
    VkResult ar = (s_vkc[1]++, vk_alloc_mem(&mai, &im->mem));
    if (ar != VK_SUCCESS) {
        /* Out of memory: let the GPU finish the submitted batches, which frees
         * the images released meanwhile (deferred until then), and try once
         * more before the target or texture goes missing. */
        const VkResult first = ar;
        { extern volatile int g_rsx_vram_tight; g_rsx_vram_tight = 1; }
        { extern void vk_rbin_flush(void); vk_rbin_flush(); }   /* parked render targets first */
        vk_bt_reclaim();
        ar = (s_vkc[1]++, vk_alloc_mem(&mai, &im->mem));
        static unsigned logs;
        if (logs < 64u || ar != VK_SUCCESS) {
            logs++;
            unsigned u = 0, b = 0;
            if (vk_vram_mb(&u, &b)) u = b = 0;
            VK_LOG("vkAllocateMemory(image, %llu KB) failed (VkResult %d)%s; VRAM %u MB used of %u MB budget, %u pool blocks, %ld allocations alive\n",
                   (unsigned long long)(req.size >> 10), (int)first,
                   ar == VK_SUCCESS ? ", fine once the GPU caught up" : ", again after the GPU caught up", u, b, s_pool_blocks, (long)s_live_allocs);
        }
        if (ar != VK_SUCCESS) { im->mem = VK_NULL_HANDLE; g_rsx_vram_pressure = 1; return -1; }
    }
    if (pvkBindImageMemory(s_vk.device, im->img, im->mem, 0) != VK_SUCCESS) {
        VK_LOG("vkBindImageMemory failed\n"); return -1;
    }
    return 0;
}

static int vk_create_image_levels(vk_image* im, VkFormat fmt, u32 w, u32 h, u32 levels,
                                  VkImageUsageFlags usage, VkImageAspectFlags aspect)
{
    if (!levels) levels = 1;
    im->sub = 0; im->mem = VK_NULL_HANDLE;
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt, .extent = { w, h, 1 }, .mipLevels = levels, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VK_CHECK((s_vkc[0]++, pvkCreateImage(s_vk.device, &ici, NULL, &im->img)), "vkCreateImage");
    if (vk_image_memory(im)) return -1;
    /* Transfers use the image directly. Vulkan forbids a view when these
     * are the image's only usage flags. */
    const VkImageUsageFlags transfer = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!(usage & ~transfer)) return 0;
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = im->img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
        .subresourceRange = { aspect, 0, levels, 0, 1 },
    };
    VK_CHECK((s_vkc[4]++, pvkCreateImageView(s_vk.device, &vci, NULL, &im->view)), "vkCreateImageView");
    return 0;
}

/* RSX_ENG_STATS: images created, by purpose (colour target, depth target,
 * texture, colour snapshot, depth snapshot). */
static unsigned long long s_img_why[5];
static int vk_create_image(vk_image* im, VkFormat fmt, u32 w, u32 h,
                           VkImageUsageFlags usage, VkImageAspectFlags aspect)
{
    return vk_create_image_levels(im, fmt, w, h, 1, usage, aspect);
}

/* ---- Render-target recycle bin ---------------------------------------------
 * A Crack in Time re-packs its shadow-map pool as casters come and go, and
 * every new (address, size) is a new depth target: the owner's 9 minutes of
 * Great Clock D created and dropped 4,250 of them, each a vkCreateImage, a
 * pool allocation, a view and a framebuffer, at the moment the pass needs it.
 * A released colour or depth target's image is parked here instead, and a
 * new target of the same format and size takes it back: no allocation, its
 * view and memory intact. The create path clears it as it would a new one,
 * after a full barrier, so whatever the GPU still had queued on it runs
 * first. FIFO, 64 images / 256 MB, each for at most 16 presents and two
 * seconds (vk_rbin_age); emptied before any failed allocation retries.
 * RSX_VK_RECYCLE=0 turns it off. */
static void vk_destroy_image(vk_image* im);
enum { VK_RBIN_MAX = 64 };
static struct { vk_image im; VkFormat fmt; u32 w, h, kind; u64 bytes; unsigned long long t; u32 present; } s_rbin[VK_RBIN_MAX];
static u32 s_rbin_n, s_rbin_present;
static u64 s_rbin_bytes;
static unsigned long long s_rbin_hits, s_rbin_parked;
static int vk_rbin_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("RSX_VK_RECYCLE"); on = !(e && *e == '0'); }
    return on;
}
void vk_rbin_flush(void)
{
    while (s_rbin_n) vk_destroy_image(&s_rbin[--s_rbin_n].im);
    s_rbin_bytes = 0;
}
/* Takes a parked image of this kind, format and size into *im: 1 if found. */
static int vk_rbin_take(u32 kind, VkFormat fmt, u32 w, u32 h, vk_image* im)
{
    for (u32 i = s_rbin_n; i-- > 0;)
        if (s_rbin[i].kind == kind && s_rbin[i].fmt == fmt && s_rbin[i].w == w && s_rbin[i].h == h) {
            *im = s_rbin[i].im;
            s_rbin_bytes -= s_rbin[i].bytes;
            memmove(&s_rbin[i], &s_rbin[i + 1], (size_t)(s_rbin_n - i - 1u) * sizeof s_rbin[0]);
            s_rbin_n--;
            s_rbin_hits++;
            return 1;
        }
    return 0;
}
/* Parked images not taken back within VK_RBIN_AGE_PRESENTS presents or
 * VK_RBIN_AGE_US go (oldest first), at a present. The churn the bin is for
 * takes an image back within frames; one that waits longer is a target the
 * game is done with. Kept until the bin filled, they held up to 222 MB in a
 * replay of A Crack in Time, none of them ever taken back.
 * Two seconds alone still held targets for 120 frames at 60 fps and longer
 * while frames are slow (loads, first draws): in the grcap2 replay at 2x
 * (2026-12-10) 92% of the bin's hits came within 16 presents of the park
 * (half in the same frame) and the rest within 64, while the bin held 65 MB
 * between them. At 16 presents it holds 43 MB for 82% of the hits; peak
 * footprint -26 MB (1323 to 1297 MB), walker unchanged. */
#define VK_RBIN_AGE_US 2000000ull
#define VK_RBIN_AGE_PRESENTS 16u
static void vk_rbin_age(unsigned long long now)
{
    u32 k = 0;
    s_rbin_present++;
    for (; k < s_rbin_n && (now - s_rbin[k].t > VK_RBIN_AGE_US ||
                            s_rbin_present - s_rbin[k].present > VK_RBIN_AGE_PRESENTS); k++) { s_rbin_bytes -= s_rbin[k].bytes; vk_destroy_image(&s_rbin[k].im); }
    if (k) { memmove(&s_rbin[0], &s_rbin[k], (size_t)(s_rbin_n - k) * sizeof s_rbin[0]); s_rbin_n -= k; }
}
/* Parks *im (left empty): 1 if parked, 0 if the caller destroys it. */
static int vk_rbin_park(u32 kind, VkFormat fmt, u32 w, u32 h, u32 bpp, vk_image* im)
{
    const u64 bytes = (u64)w * h * (bpp ? bpp : 4u);
    if (!vk_rbin_on() || !im->img || bytes > (256ull << 20)) return 0;
    while (s_rbin_n && (s_rbin_n == VK_RBIN_MAX || s_rbin_bytes + bytes > (256ull << 20))) {
        s_rbin_bytes -= s_rbin[0].bytes;
        vk_destroy_image(&s_rbin[0].im);
        memmove(&s_rbin[0], &s_rbin[1], (size_t)(s_rbin_n - 1u) * sizeof s_rbin[0]);
        s_rbin_n--;
    }
    s_rbin[s_rbin_n].im = *im; s_rbin[s_rbin_n].fmt = fmt;
    s_rbin[s_rbin_n].w = w; s_rbin[s_rbin_n].h = h; s_rbin[s_rbin_n].kind = kind; s_rbin[s_rbin_n].bytes = bytes;
    { extern unsigned long long ps3_qpc_us(void); s_rbin[s_rbin_n].t = ps3_qpc_us(); }
    s_rbin[s_rbin_n].present = s_rbin_present;
    s_rbin_n++; s_rbin_bytes += bytes; s_rbin_parked++;
    memset(im, 0, sizeof *im);
    return 1;
}

static int vk_bt_defer_image(const vk_image* im);
static int vk_bt_defer_buffer(const void* b);
static void vk_destroy_image(vk_image* im)
{
    if (vk_bt_defer_image(im)) { memset(im, 0, sizeof *im); return; }
    if (im->view) pvkDestroyImageView(s_vk.device, im->view, NULL);
    if (im->img)  pvkDestroyImage(s_vk.device, im->img, NULL);
    if (im->sub) vk_pool_free(im->sub);
    else if (im->mem) vk_free_mem(im->mem);
    memset(im, 0, sizeof *im);
}

/* Failure-only context: static heap capacity is not the available budget.
 * __func__/__LINE__ identify the direct allocator caller without changing
 * allocation policy, successful-path logging, or partial-object ownership. */
static void vk_buffer_alloc_failure(const char* kind, const char* caller, u32 line,
                                    VkDeviceSize requested, VkBufferUsageFlags usage,
                                    const VkMemoryRequirements* req, u32 type,
                                    VkResult result);

/* Try the preferred type first. Exhaustion of one heap does not imply that
 * another compatible heap is full, and several types can share one heap. */
static VkResult vk_alloc_host_buffer_memory(VkMemoryAllocateInfo* mai, u32 type_bits,
                                            VkMemoryPropertyFlags required, VkDeviceMemory* out)
{
    const VkPhysicalDeviceMemoryProperties* props = &s_vk.memprops;
    const u32 preferred = mai->memoryTypeIndex;
    u32 tried_heaps = 0;
    for (u32 i = 0; i <= props->memoryTypeCount; ++i) {
        const u32 type = i ? i - 1 : preferred;
        const VkMemoryType* memory = &props->memoryTypes[type];
        if (!(type_bits & (1u << type)) || (memory->propertyFlags & required) != required ||
            (memory->propertyFlags & VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD))
            continue;
        const u32 heap = memory->heapIndex;
        if (tried_heaps & (1u << heap)) continue;
        tried_heaps |= 1u << heap;
        if (mai->allocationSize > props->memoryHeaps[heap].size) continue;

        mai->memoryTypeIndex = type;
        VkDeviceMemory allocation = VK_NULL_HANDLE;
        ++s_vkc[1];
        const VkResult result = vk_alloc_mem(mai, &allocation);
        if (result == VK_SUCCESS) *out = allocation;
        if (result != VK_ERROR_OUT_OF_DEVICE_MEMORY) return result;
    }
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

static int vk_create_host_buffer_impl(vk_buffer* b, VkDeviceSize size, VkBufferUsageFlags usage,
                                      const char* caller, u32 line)
{
    VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                               .size = size, .usage = usage,
                               .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VK_CHECK((s_vkc[6]++, pvkCreateBuffer(s_vk.device, &bci, NULL, &b->buf)), "vkCreateBuffer");
    VkMemoryRequirements req;
    pvkGetBufferMemoryRequirements(s_vk.device, b->buf, &req);
    u32 type;
    const VkMemoryPropertyFlags vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    const VkMemoryPropertyFlags coh = vis | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags cached = vis | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    /* A readback (the GPU writes, the CPU reads): CPU-cached memory. Read
     * through an uncached mapping a 1280x720 frame dump took ~200 ms. */
    if (usage == VK_BUFFER_USAGE_TRANSFER_DST_BIT &&
        vk_find_memory_type(req.memoryTypeBits, cached | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &type) == 0) b->coherent = 1;
    else if (usage == VK_BUFFER_USAGE_TRANSFER_DST_BIT &&
        vk_find_memory_type(req.memoryTypeBits, cached, &type) == 0) b->coherent = 0;
    else if (vk_find_memory_type(req.memoryTypeBits, coh, &type) == 0) b->coherent = 1;
    else if (vk_find_memory_type(req.memoryTypeBits, vis, &type) == 0) b->coherent = 0;
    else { VK_LOG("no host-visible memory for a buffer\n"); return -1; }
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                 .allocationSize = req.size, .memoryTypeIndex = type };
    { const VkResult r_ = vk_alloc_host_buffer_memory(&mai, req.memoryTypeBits,
                                                      b->coherent ? coh : vis, &b->mem);
      type = mai.memoryTypeIndex;
      if (r_ != VK_SUCCESS) {
          vk_buffer_alloc_failure("host", caller, line, size, usage, &req, type, r_);
          vk_device_lost_report(r_);
          VK_LOG("vkAllocateMemory(buffer) failed (VkResult %d): %llu bytes, usage 0x%X, memory type %u\n",
                 (int)r_, (unsigned long long)req.size, (unsigned)usage, type);
          b->mem = VK_NULL_HANDLE; return -1; } }
    b->coherent = !!(s_vk.memprops.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VK_CHECK(pvkBindBufferMemory(s_vk.device, b->buf, b->mem, 0), "vkBindBufferMemory");
    VK_CHECK(pvkMapMemory(s_vk.device, b->mem, 0, VK_WHOLE_SIZE, 0, &b->ptr), "vkMapMemory");
    b->size = size;
    return 0;
}

/* A GPU-only buffer (no mapping): scratch space for copies between images. */
static int vk_create_device_buffer_impl(vk_buffer* b, VkDeviceSize size, VkBufferUsageFlags usage,
                                      const char* caller, u32 line)
{
    VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                               .size = size, .usage = usage,
                               .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VK_CHECK((s_vkc[6]++, pvkCreateBuffer(s_vk.device, &bci, NULL, &b->buf)), "vkCreateBuffer");
    VkMemoryRequirements req;
    pvkGetBufferMemoryRequirements(s_vk.device, b->buf, &req);
    u32 type;
    if (vk_find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &type) &&
        vk_find_memory_type(req.memoryTypeBits, 0, &type)) { VK_LOG("no memory for a device buffer%c", 10); return -1; }
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                 .allocationSize = req.size, .memoryTypeIndex = type };
    const VkResult alloc_result = (s_vkc[1]++, vk_alloc_mem(&mai, &b->mem));
    if (alloc_result != VK_SUCCESS)
        vk_buffer_alloc_failure("device", caller, line, size, usage, &req, type, alloc_result);
    VK_CHECK(alloc_result, "vkAllocateMemory(device buffer)");
    VK_CHECK(pvkBindBufferMemory(s_vk.device, b->buf, b->mem, 0), "vkBindBufferMemory");
    b->size = size;
    return 0;
}

/* Evaluate each argument once; record the allocating caller, not this helper. */
#define vk_create_host_buffer(b, size, usage) \
    vk_create_host_buffer_impl((b), (size), (usage), __func__, __LINE__)
#define vk_create_device_buffer(b, size, usage) \
    vk_create_device_buffer_impl((b), (size), (usage), __func__, __LINE__)

static void vk_destroy_buffer(vk_buffer* b)
{
    if (vk_bt_defer_buffer(b)) { memset(b, 0, sizeof *b); return; }
    if (b->ptr) pvkUnmapMemory(s_vk.device, b->mem);
    if (b->buf) pvkDestroyBuffer(s_vk.device, b->buf, NULL);
    if (b->mem) vk_free_mem(b->mem);
    memset(b, 0, sizeof *b);
}

/* Host writes to non-coherent memory need a flush; there is no
 * vkFlushMappedMemoryRanges loaded, so writes only ever go to coherent
 * buffers (every desktop/L4T driver exposes one). Reads invalidate. */
static int vk_invalidate(vk_buffer* b)
{
    if (b->coherent) return 0;
    VkMappedMemoryRange r = { .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
                              .memory = b->mem, .offset = 0, .size = VK_WHOLE_SIZE };
    return pvkInvalidateMappedMemoryRanges(s_vk.device, 1, &r) == VK_SUCCESS ? 0 : -1;
}

/* ---------------------------------------------------------------------------
 * One-shot command submission
 * -------------------------------------------------------------------------*/
/* ---------------------------------------------------------------------------
 * Batched submission
 *
 * Every operation used to be its own one-shot command buffer, submitted and
 * waited on: trivially correct, and fatal on a phone, where thousands of
 * submit+wait round trips a frame (and a render pass begun and ended around
 * every draw, i.e. a full attachment load/store per draw on a tiler) cost
 * seconds per frame. Operations now record into one command buffer per batch
 * from a ring of three; a batch is submitted at present, when its arena or
 * descriptor pool fills, or when the CPU needs a result (vk_submit_and_wait,
 * which keeps its old wait-for-everything meaning). Consecutive draws into the
 * same framebuffer share one render pass. Per-draw data (vertices, indices,
 * constants) comes from the batch's host-visible arena and each draw gets its
 * own descriptor set, so nothing a recorded draw reads is overwritten before
 * it runs. Objects destroyed while a batch may still use them are parked on
 * that batch's garbage list until its fence signals.
 * -------------------------------------------------------------------------*/
#define VK_BT_SLOTS     3
/* A frame at 2x took 24-28 MB of arena, ~80% of it vertex constants; with
 * only the constants a program reads (vk_vp_xf_first) 16-20 MB. A batch that
 * fills its arena is submitted early, nothing else. 48 MB arenas were ~170 MB
 * more peak footprint for the same frame time; 16 MB ones cost the backend
 * thread ~0.4 ms a frame in submits. */
#define VK_BT_ARENA     (24u << 20)
#define VK_BT_SETS      4096u
typedef struct { int kind; uint64_t a, b, c; } vk_garbage;   /* 1 buffer 2 image 3 framebuffer 5 geometry block 8 pooled image */
static void vk_geo_free_now(u32 h);
static void vk_geo_shutdown(void);
static u64  s_geo_frame = 1;               /* incremented on each vk_eng_present */
typedef struct {
    VkCommandBuffer cmd;
    VkFence         fence;
    vk_acquire_sync acquire;
    int             submitted;
    u64             batch_seq; /* monotonic batch id while recording or submitted, else 0 */
    vk_buffer       arena;
    VkDeviceSize    used;
    VkDescriptorPool pool;
    vk_garbage*     gb;
    u32             ngb, capgb;
    VkQueryPool     qp;        /* RSX_GPU_TIME=1: the batch's begin/end timestamps */
    int             timed;     /* both timestamps recorded in the submitted batch */
    VkQueryPool     pqp;       /* RSX_GPU_PASSES=1: two timestamps around each render pass (vk_pt_*) */
    u32             npass;
    void*           pt;        /* vk_pt_pass[VK_PT_MAX]: each timed pass, in order */
    VkCommandBuffer pre;       /* texture uploads and layouts hoisted ahead of the batch (vk_bt_pre) */
    int             pre_open;
} vk_bt_slot;
/* RSX_GPU_TIME=1: GPU time a frame, from timestamps around every command batch
 * (crates/runtime src/rsx/gpu_time.rs prints the [gpu-time] lines). */
extern int  rsx_gpu_time_on(void);
extern void rsx_gpu_time_batch(uint64_t ns);
extern void rsx_gpu_time_frame(void);
static double s_ts_ns = 0.0;   /* timestampPeriod; 0 = timing off */
/* With timing on, where the passes come from (crates/runtime src/rsx/pass_stats.rs prints
 * the [gpu-pass] lines): each pass opened and closed, with the source line that closed it,
 * each target clear and each store nothing read. */
extern void rsx_gpu_pass_begin(uint64_t fb, uint64_t pixels, uint32_t flags);
extern void rsx_gpu_pass_end(uint64_t fb, uint32_t why, uint64_t pixels);
extern void rsx_gpu_clear(uint32_t mode, uint64_t pixels);
extern void rsx_gpu_dead_store(uint32_t depth, uint64_t pixels);
/* RSX_PASS_TRACE=1 (with RSX_GPU_TIME=1): one frame's passes, clears and transfers as
 * [pass-trace] lines, every 1800th frame, 8 frames at most. */
static int s_ptrace;
static unsigned long long s_ptrace_frame;
static void vk_ptrace_frame(void);
/* With timing on, render passes, clears, blits and copies are counted (and
 * the pixels they cover where the call says) through these wrappers around
 * the loaded entry points, for the [gpu-time] line's per-frame counts. */
extern void rsx_gpu_op(uint32_t kind, uint64_t pixels);   /* 0 pass, 1 clear, 2 blit, 3 copy */
static PFN_vkCmdBeginRenderPass      o_vkCmdBeginRenderPass;
static PFN_vkCmdClearColorImage      o_vkCmdClearColorImage;
static PFN_vkCmdClearDepthStencilImage o_vkCmdClearDepthStencilImage;
static PFN_vkCmdBlitImage            o_vkCmdBlitImage;
static PFN_vkCmdCopyImage            o_vkCmdCopyImage;
/* Each render pass's attachment ops, from its creation: kinds 4 (loaded),
 * 5 (cleared on load) and 6 (stored), counted per attachment a pass begins. */
static PFN_vkCreateRenderPass        o_vkCreateRenderPass;
/* RSX_GPU_PASSES=1: GPU time per render pass (vk_pt_*, after s_bt). */
static void vk_pt_begin(VkCommandBuffer c, const VkRenderPassBeginInfo* b);
static void vk_pt_end(VkCommandBuffer c);
static void vk_pt_draw(VkCommandBuffer c);
static PFN_vkCmdEndRenderPass        o_vkCmdEndRenderPass;
static PFN_vkCmdDraw                 o_vkCmdDraw;
static PFN_vkCmdDrawIndexed          o_vkCmdDrawIndexed;
static VKAPI_ATTR void VKAPI_CALL w_vkCmdEndRenderPass(VkCommandBuffer c) { o_vkCmdEndRenderPass(c); vk_pt_end(c); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdDraw(VkCommandBuffer c, uint32_t v, uint32_t i, uint32_t fv, uint32_t fi)
{ vk_pt_draw(c); o_vkCmdDraw(c, v, i, fv, fi); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdDrawIndexed(VkCommandBuffer c, uint32_t n, uint32_t i, uint32_t fi, int32_t vo, uint32_t fin)
{ vk_pt_draw(c); o_vkCmdDrawIndexed(c, n, i, fi, vo, fin); }
static struct { VkRenderPass rp; uint8_t load, clear, store; } s_gt_rp[1024];
static VKAPI_ATTR VkResult VKAPI_CALL w_vkCreateRenderPass(VkDevice d, const VkRenderPassCreateInfo* ci, const VkAllocationCallbacks* a, VkRenderPass* rp)
{
    const VkResult r = o_vkCreateRenderPass(d, ci, a, rp);
    if (r != VK_SUCCESS || !rp || !ci) return r;
    uint8_t ld = 0, cl = 0, st = 0;
    for (uint32_t k = 0; k < ci->attachmentCount; k++) {
        const VkAttachmentDescription* at = &ci->pAttachments[k];
        ld += at->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || at->stencilLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD;
        cl += at->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR || at->stencilLoadOp == VK_ATTACHMENT_LOAD_OP_CLEAR;
        st += at->storeOp == VK_ATTACHMENT_STORE_OP_STORE || at->stencilStoreOp == VK_ATTACHMENT_STORE_OP_STORE;
    }
    const uint32_t h = (uint32_t)(((uint64_t)(uintptr_t)*rp * 0x9E3779B97F4A7C15ull) >> 54);
    for (uint32_t k = 0; k < 1024u; k++) {
        const uint32_t i = (h + k) & 1023u;
        if (!s_gt_rp[i].rp || s_gt_rp[i].rp == *rp) { s_gt_rp[i].rp = *rp; s_gt_rp[i].load = ld; s_gt_rp[i].clear = cl; s_gt_rp[i].store = st; break; }
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL w_vkCmdBeginRenderPass(VkCommandBuffer c, const VkRenderPassBeginInfo* b, VkSubpassContents s)
{
    const uint64_t px = (uint64_t)b->renderArea.extent.width * b->renderArea.extent.height;
    rsx_gpu_op(0, px);
    const uint32_t h = (uint32_t)(((uint64_t)(uintptr_t)b->renderPass * 0x9E3779B97F4A7C15ull) >> 54);
    for (uint32_t k = 0; k < 1024u; k++) {
        const uint32_t i = (h + k) & 1023u;
        if (!s_gt_rp[i].rp) break;
        if (s_gt_rp[i].rp != b->renderPass) continue;
        for (uint8_t n = 0; n < s_gt_rp[i].load; n++) rsx_gpu_op(4, px);
        for (uint8_t n = 0; n < s_gt_rp[i].clear; n++) rsx_gpu_op(5, px);
        for (uint8_t n = 0; n < s_gt_rp[i].store; n++) rsx_gpu_op(6, px);
        break;
    }
    vk_pt_begin(c, b);
    o_vkCmdBeginRenderPass(c, b, s);
}
static VKAPI_ATTR void VKAPI_CALL w_vkCmdClearColorImage(VkCommandBuffer c, VkImage i, VkImageLayout l, const VkClearColorValue* v, uint32_t n, const VkImageSubresourceRange* r)
{ rsx_gpu_op(1, 0); o_vkCmdClearColorImage(c, i, l, v, n, r); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdClearDepthStencilImage(VkCommandBuffer c, VkImage i, VkImageLayout l, const VkClearDepthStencilValue* v, uint32_t n, const VkImageSubresourceRange* r)
{ rsx_gpu_op(1, 0); o_vkCmdClearDepthStencilImage(c, i, l, v, n, r); }
static VKAPI_ATTR void VKAPI_CALL w_vkCmdBlitImage(VkCommandBuffer c, VkImage si, VkImageLayout sl, VkImage di, VkImageLayout dl, uint32_t n, const VkImageBlit* r, VkFilter f)
{
    uint64_t px = 0;
    for (uint32_t k = 0; k < n; k++)
        px += (uint64_t)abs(r[k].dstOffsets[1].x - r[k].dstOffsets[0].x) * (uint64_t)abs(r[k].dstOffsets[1].y - r[k].dstOffsets[0].y);
    rsx_gpu_op(2, px); o_vkCmdBlitImage(c, si, sl, di, dl, n, r, f);
}
static VKAPI_ATTR void VKAPI_CALL w_vkCmdCopyImage(VkCommandBuffer c, VkImage si, VkImageLayout sl, VkImage di, VkImageLayout dl, uint32_t n, const VkImageCopy* r)
{
    uint64_t px = 0;
    for (uint32_t k = 0; k < n; k++) px += (uint64_t)r[k].extent.width * r[k].extent.height;
    rsx_gpu_op(3, px); o_vkCmdCopyImage(c, si, sl, di, dl, n, r);
}
static void vk_gpu_time_wrap(void)
{
#define VK_GT_WRAP(name) do { if (!o_##name) { o_##name = p##name; p##name = w_##name; } } while (0)
    VK_GT_WRAP(vkCmdBeginRenderPass); VK_GT_WRAP(vkCmdClearColorImage); VK_GT_WRAP(vkCmdClearDepthStencilImage);
    VK_GT_WRAP(vkCmdBlitImage); VK_GT_WRAP(vkCmdCopyImage); VK_GT_WRAP(vkCreateRenderPass);
    VK_GT_WRAP(vkCmdEndRenderPass); VK_GT_WRAP(vkCmdDraw); VK_GT_WRAP(vkCmdDrawIndexed);
#undef VK_GT_WRAP
}
static struct {
    vk_bt_slot      s[VK_BT_SLOTS];
    u32             cur;
    int             ready, recording, in_pass, shutting_down;
    VkRenderPass    rp;
    VkFramebuffer   fb;
    u32             w, h;
    VkCommandBuffer sync_cmd;
    VkDeviceSize    ubo_align;
    u32             epoch;       /* bumped per command buffer: what it binds is its own */
    u64             batch_seq;   /* monotonic 64-bit batch id for geometry eviction safety */
    u32             att[RSX_BE_MAX_COLOR_TARGETS + 1]; /* the open engine pass: its colour targets, */
    u32             natt;        /* then its depth target (0: the scratch depth), for the pass stats */
} s_bt;
static u32 s_bt_draws;           /* draws in the open batch (vk_eng_draw_batched's early submit) */
/* Rust: perihelion-runtime rsx::ffi (rsx::vk_submit). */
int rsx_vk_early_submit(u32 draws, int recording, int pass_switch);
u32 rsx_tex_height_limit(u32 device_max);   /* Rust, rsx::texmask */

/* RSX_GPU_PASSES=1 (with RSX_GPU_TIME=1): GPU time per render pass, from a timestamp
 * before each vkCmdBeginRenderPass and one after its vkCmdEndRenderPass in the batch,
 * with the pass's target size, draws, and the programs those draws used (the engine
 * pipeline's vertex and fragment SPIR-V hashes, which pipelinelist.bin also names).
 * Each retired batch hands its passes to the Rust runtime (rsx::gpu_time), which
 * crates/gpu-replay reports. */
extern int  rsx_gpu_passes_on(void);
extern void rsx_gpu_pass_time(uint64_t ns, uint32_t w, uint32_t h, uint32_t draws,
                              const uint64_t* progs, uint32_t nprogs);   /* (vs, fs, draws) */
#define VK_PT_MAX   512u
#define VK_PT_PROGS 24u
typedef struct { u32 w, h, draws, nprog, open; u64 prog[VK_PT_PROGS][3]; } vk_pt_pass;
static u64 s_pt_vs, s_pt_fs;     /* the engine draw about to be recorded (vk_eng_draw) */
static vk_bt_slot* vk_pt_slot(VkCommandBuffer c)
{
    vk_bt_slot* sl = &s_bt.s[s_bt.cur];
    return s_bt.recording && sl->pqp && sl->cmd == c ? sl : NULL;
}
static void vk_pt_begin(VkCommandBuffer c, const VkRenderPassBeginInfo* b)
{
    vk_bt_slot* sl = vk_pt_slot(c);
    if (!sl || sl->npass >= VK_PT_MAX) return;
    vk_pt_pass* p = &((vk_pt_pass*)sl->pt)[sl->npass];
    memset(p, 0, sizeof *p);
    p->w = b->renderArea.extent.width; p->h = b->renderArea.extent.height; p->open = 1;
    pvkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, sl->pqp, 2u * sl->npass);
}
static void vk_pt_end(VkCommandBuffer c)
{
    vk_bt_slot* sl = vk_pt_slot(c);
    if (!sl || sl->npass >= VK_PT_MAX || !((vk_pt_pass*)sl->pt)[sl->npass].open) return;
    pvkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, sl->pqp, 2u * sl->npass + 1u);
    sl->npass++;
}
static void vk_pt_draw(VkCommandBuffer c)
{
    const u64 vs = s_pt_vs, fs = s_pt_fs;
    s_pt_vs = s_pt_fs = 0;
    vk_bt_slot* sl = vk_pt_slot(c);
    if (!sl || sl->npass >= VK_PT_MAX) return;
    vk_pt_pass* p = &((vk_pt_pass*)sl->pt)[sl->npass];
    if (!p->open) return;
    p->draws++;
    for (u32 i = 0; i < p->nprog; i++)
        if (p->prog[i][0] == vs && p->prog[i][1] == fs) { p->prog[i][2]++; return; }
    if (p->nprog < VK_PT_PROGS) { p->prog[p->nprog][0] = vs; p->prog[p->nprog][1] = fs; p->prog[p->nprog++][2] = 1; }
}
/* A retired batch: its passes' times to the runtime. */
static void vk_pt_retire(vk_bt_slot* sl)
{
    if (!sl->pqp || !sl->npass) return;
    static uint64_t ts[2u * VK_PT_MAX];
    if (pvkGetQueryPoolResults(s_vk.device, sl->pqp, 0, 2u * sl->npass, sizeof ts, ts, sizeof ts[0],
                               VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        const vk_pt_pass* p = (const vk_pt_pass*)sl->pt;
        for (u32 i = 0; i < sl->npass; i++)
            rsx_gpu_pass_time(ts[2 * i + 1] >= ts[2 * i] ? (uint64_t)((double)(ts[2 * i + 1] - ts[2 * i]) * s_ts_ns) : 0,
                              p[i].w, p[i].h, p[i].draws, &p[i].prog[0][0], p[i].nprog);
    }
    sl->npass = 0;
}

/* No Vulkan query or allocation here: report cached selection/arena state only. */
static void vk_buffer_alloc_failure(const char* kind, const char* caller, u32 line,
                                    VkDeviceSize requested, VkBufferUsageFlags usage,
                                    const VkMemoryRequirements* req, u32 type,
                                    VkResult result)
{
    const int type_known = type < s_vk.memprops.memoryTypeCount;
    const u32 heap = type_known ? s_vk.memprops.memoryTypes[type].heapIndex : UINT32_MAX;
    const int heap_known = heap < s_vk.memprops.memoryHeapCount;
    const VkMemoryPropertyFlags props = type_known ? s_vk.memprops.memoryTypes[type].propertyFlags : 0;
    const VkDeviceSize capacity = heap_known ? s_vk.memprops.memoryHeaps[heap].size : 0;
    const vk_bt_slot* slot = s_bt.cur < VK_BT_SLOTS ? &s_bt.s[s_bt.cur] : NULL;
    VK_LOG("buffer_alloc_fail kind=%s caller=%s line=%u result=%d requested=%llu allocation=%llu alignment=%llu "
           "type_bits=0x%08X usage=0x%08X type=%u props=0x%08X heap=%u heap_known=%d heap_capacity=%llu "
           "presented=%u batch_ready=%d recording=%d slot=%u slot_submitted=%d arena_used=%llu arena_capacity=%llu\n",
           kind, caller, line, (int)result, (unsigned long long)requested,
           (unsigned long long)req->size, (unsigned long long)req->alignment,
           req->memoryTypeBits, usage, type, props, heap, heap_known, (unsigned long long)capacity,
           s_vk.presented, s_bt.ready, s_bt.recording, s_bt.cur, slot ? slot->submitted : 0,
           (unsigned long long)(slot ? slot->used : 0),
           (unsigned long long)(slot ? slot->arena.size : 0));
}

static void vk_bt_free_garbage(vk_bt_slot* sl)
{
    for (u32 i = 0; i < sl->ngb; i++) {
        vk_garbage* g = &sl->gb[i];
        if (g->kind == 1) {
            if (g->c) pvkUnmapMemory(s_vk.device, (VkDeviceMemory)(uintptr_t)g->b);
            if (g->a) pvkDestroyBuffer(s_vk.device, (VkBuffer)(uintptr_t)g->a, NULL);
            if (g->b) vk_free_mem((VkDeviceMemory)(uintptr_t)g->b);
        } else if (g->kind == 2) {
            if (g->c) pvkDestroyImageView(s_vk.device, (VkImageView)(uintptr_t)g->c, NULL);
            if (g->a) pvkDestroyImage(s_vk.device, (VkImage)(uintptr_t)g->a, NULL);
            if (g->b) vk_free_mem((VkDeviceMemory)(uintptr_t)g->b);
        } else if (g->kind == 3) {
            pvkDestroyFramebuffer(s_vk.device, (VkFramebuffer)(uintptr_t)g->a, NULL);
        } else if (g->kind == 4) {
            pvkDestroyImageView(s_vk.device, (VkImageView)(uintptr_t)g->a, NULL);
        } else if (g->kind == 5) {
            vk_geo_free_now((u32)g->a);
        } else if (g->kind == 6) {
            pvkDestroySampler(s_vk.device, (VkSampler)(uintptr_t)g->a, NULL);
        } else if (g->kind == 7) {
            pvkDestroyPipeline(s_vk.device, (VkPipeline)(uintptr_t)g->a, NULL);
        } else if (g->kind == 8) {
            if (g->c) pvkDestroyImageView(s_vk.device, (VkImageView)(uintptr_t)g->c, NULL);
            if (g->a) pvkDestroyImage(s_vk.device, (VkImage)(uintptr_t)g->a, NULL);
            vk_pool_free((u32)g->b);
        }
    }
    sl->ngb = 0;
}

/* The slot whose completion a just-destroyed object must wait for: the one
 * recording, else the most recently submitted; none -> destroy now. */
static vk_bt_slot* vk_bt_owner(void)
{
    if (!s_bt.ready || s_bt.shutting_down) return NULL;
    if (s_bt.recording) return &s_bt.s[s_bt.cur];
    vk_bt_slot* prev = &s_bt.s[(s_bt.cur + VK_BT_SLOTS - 1) % VK_BT_SLOTS];
    return prev->submitted ? prev : NULL;
}
static int vk_bt_push(int kind, uint64_t a, uint64_t b, uint64_t c)
{
    vk_bt_slot* sl = vk_bt_owner();
    if (!sl) return 0;
    if (sl->ngb == sl->capgb) {
        u32 n = sl->capgb ? sl->capgb * 2 : 256;
        vk_garbage* g = (vk_garbage*)realloc(sl->gb, n * sizeof *g);
        if (!g) {
            /* No room to defer it: leak the object rather than let the caller
             * free one the GPU may still use (its pool piece would be handed
             * out again at once). */
            static int said;
            if (!said) { said = 1; VK_LOG("deferred-free list full (out of memory): objects leak from here%c", 10); }
            return 1;
        }
        sl->gb = g; sl->capgb = n;
    }
    sl->gb[sl->ngb++] = (vk_garbage){ kind, a, b, c };
    return 1;
}
static int vk_bt_defer_image(const vk_image* im)
{
    if (!im->img && !im->view && !im->mem) return 0;
    if (!im->img && im->view && !im->mem)               /* a bare view */
        return vk_bt_push(4, (uint64_t)(uintptr_t)im->view, 0, 0);
    if (im->sub)
        return vk_bt_push(8, (uint64_t)(uintptr_t)im->img, im->sub, (uint64_t)(uintptr_t)im->view);
    return vk_bt_push(2, (uint64_t)(uintptr_t)im->img, (uint64_t)(uintptr_t)im->mem,
                      (uint64_t)(uintptr_t)im->view);
}
static int vk_bt_defer_buffer(const void* pb)
{
    const vk_buffer* b = (const vk_buffer*)pb;
    if (!b->buf && !b->mem) return 0;
    return vk_bt_push(1, (uint64_t)(uintptr_t)b->buf, (uint64_t)(uintptr_t)b->mem, b->ptr ? 1 : 0);
}
static int vk_bt_defer_framebuffer(VkFramebuffer fb)
{
    return fb ? vk_bt_push(3, (uint64_t)(uintptr_t)fb, 0, 0) : 0;
}

/* `why`: the source line that ends the pass, for the pass stats. */
static void vk_pass_ended(u32 why);
static void vk_pclr_flush(u32 only, u32 why);   /* with the engine's targets, below */
/* Frame inputs and flash lights (rsx_draw_engine.h): which copies a draw takes or binds
 * again, and when the flash lights turn, are decided in Rust (perihelion-runtime's
 * rsx/frame_fx.rs); this file records the Vulkan commands. `s_fx` mirrors the engine handles
 * bound now (the depth copy, the colour copy, the kept texture; 0 none). */
typedef struct { u32 done, copy_depth, reuse_depth, copy_color; } rsx_fx_plan_t;
typedef struct { u32 zero, slot, frame; } rsx_fx_turn_t;
extern u32  rsx_fx_program_inputs(const char* hlsl, int lights_ok, u32 max_units, u32* keep);
extern void rsx_fx_pass_ended(void);
extern void rsx_fx_presented(void);
extern void rsx_fx_depth_written(u32 depth);
extern void rsx_fx_released(u32 handle);
extern void rsx_fx_plan(u32 need, u32 depth, u32 surface, int in_pass, uint64_t fb, rsx_fx_plan_t* out);
extern int  rsx_fx_taken(const rsx_fx_plan_t* plan, u32 need, u32 depth, u32 d, u32 c, uint64_t fb, u32 bound[2]);
extern int  rsx_fx_keep(u32 tex);
extern void rsx_fx_jitter(u32 frame, float out[2]);
/* Half-resolution passes before a draw that reads rsx_fx_half (perihelion-runtime's
 * rsx/fx_half.rs decides; vk_fh_* records). */
extern int  rsx_fx_half_reads(const char* hlsl);
extern u32  rsx_fx_half_plan(void);
extern const char* rsx_fx_half_program(u32 which);
extern void rsx_fx_counts(unsigned long long out[2]);
extern u32  rsx_fx_light_bytes(void);
extern int  rsx_fx_lights_pending(void);
extern u32  rsx_fx_contacts(u8* out, u32 cap, u32* at);
extern int  rsx_fx_lights_turn(rsx_fx_turn_t* out);
extern u32  rsx_fx_now_ms(u32 live);
static struct { u32 depth, color, kept, hist, kept2, hout, hgain; } s_fx;
/* The HDR highlight image (VK_FX_HDR_GAIN): img, and fresh once a draw stored it this frame (the
 * presentation pass reads it then and clears it). */
static struct { u32 img, fresh; VkImageView view; } s_hdrg;
/* rsx/velocity.rs (rsx::ffi). */
extern int  rsx_velocity_wanted(void);
extern char* rsx_velocity_patch_vs(const char* hlsl);
extern char* rsx_velocity_patch_ps(const char* hlsl);
extern void rsx_velocity_free(char* text);
extern u32  rsx_velocity_constants_read(const char* vs);
extern int  rsx_velocity_draw(u64 key, const u8* block, u32 bytes, u32 top, u32 w, u32 h,
                              const u8** prev, u32* prev_bytes);
extern int  rsx_velocity_write_needs(void);
extern void rsx_velocity_wrote(void);
extern void rsx_velocity_cleared_early(void);
extern u32  rsx_velocity_read_needs(void);
extern void rsx_velocity_did_read(void);
extern u32  rsx_velocity_frame(void);
extern int  rsx_velocity_presented(u32* w, u32* h);
extern void rsx_velocity_sized(u32 w, u32 h);
extern int  rsx_msaa_is_wide(u32 w, u32 h);   /* rsx::msaa */
/* The velocity buffer (VK_VEL_BINDING), always bound; its pixel size; whether the device can
 * draw twins (pixel stores, and a uniform range for both constant blocks); buffers replaced at
 * a size change, kept until shutdown since recorded batches may still name them (one a resize). */
static struct { vk_buffer buf; u32 w, h; int ok; vk_buffer old[8]; u32 n_old; } s_vel;
static void vk_vel_presented(void);
/* The history image (an engine texture, ours), the frames presented, the last frame a draw read
 * the history in, and this frame's jitter in pixels of the image drawn (0 when off).
 * The scene depth for a history program that names rsx_scene_depth (vk_taa_zkeep): zkey the
 * frame's largest depth target drawn into (zarea its pixels, zframe the frame), zdraws the draws
 * into it since its last clear and zvw x zvh the part their viewports covered (the game may draw
 * the scene into a corner and upscale it), ztex our copy of that part, kept from the moment with
 * the most draws (zbest), in frame zkept. */
/* out: the image the pass stores next frame's history in (VK_FX_HISTORY_OUT), swapped with tex
 * after the draw; stor: bit 0 tex, bit 1 out can be stored to; wrote: a frame stored one. */
static struct { u32 tex, rt, frame, read_frame, on, zkey, zarea, zframe, zdraws, zbest, ztex, zkept, zvw, zvh, out, stor, wrote; float jx, jy; } s_taa;   /* rt: the target it was read for */
static void vk_taa_zkeep(void);
static void vk_bt_end_pass_at(u32 why)
{
    if (!s_bt.in_pass) return;
    pvkCmdEndRenderPass(s_vk.cmd);
    s_bt.in_pass = 0;
    rsx_fx_pass_ended();
    if (s_ts_ns > 0.0) vk_pass_ended(why);
}
#define vk_bt_end_pass() vk_bt_end_pass_at(__LINE__)

/* Everything recorded before is ordered before everything after: the
 * guarantee the old submit-and-wait gave between any two operations. */
static void vk_full_barrier(void)
{
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                           .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                           .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT };
    pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                          VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}

/* Between two render passes: the next pass's fragment work (sampling,
 * blending, depth testing, copies) waits for everything the previous ones
 * wrote, and its vertex input and shading wait for transfers and host writes
 * (uploaded geometry) -- but not for the previous pass's fragment output, so
 * on a tile-based GPU the next pass's vertex work can overlap it. Vertex
 * textures would need the full barrier, but draws whose vertex program samples
 * one do not reach this path (vk_eng_pipeline drops them). Measured on an M1
 * Pro in Zolar Forest: 74 full barriers a frame, 46 of them here; with this,
 * 49.0 -> 52.3 FPS. On by default on Apple, where it was measured, and on
 * Android, whose tiling GPUs pay more for a full barrier than Apple's;
 * elsewhere RSX_PASS_BARRIER=narrow turns it on, and RSX_PASS_BARRIER=full
 * restores the full barrier. */
static void vk_pass_barrier(void)
{
    static int full = -1;
    if (full < 0) {
        const char* e = getenv("RSX_PASS_BARRIER");
#if defined(__APPLE__) || defined(__ANDROID__)
        full = e && !strcmp(e, "full");
#else
        full = !(e && !strcmp(e, "narrow"));
#endif
    }
    if (full) { vk_full_barrier(); return; }
    VkMemoryBarrier mb[2] = {
        { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT },
        { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT } };
    const VkPipelineStageFlags frag = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                      VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                      VK_PIPELINE_STAGE_TRANSFER_BIT;
    pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, frag, 0, 1, &mb[0], 0, NULL, 0, NULL);
    pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                          VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0, 1, &mb[1], 0, NULL, 0, NULL);
}

/* RSX_ENG_STATS: where the render thread waits on the GPU or the driver. */
extern unsigned long long ps3_qpc_us(void);
static unsigned long long s_vkt_wait_us, s_vkt_submit_us, s_vkt_waits, s_vkt_submits;
/* 0 = the slot's work is done (its garbage freed); -1 = the wait failed (a
 * lost device): nothing of the slot is reset, freed or reused. */
static int vk_bt_wait_slot(vk_bt_slot* sl)
{
    if (!sl->submitted) return 0;
    const unsigned long long _t0 = ps3_qpc_us();
    for (int tries = 0; ; tries++) {
        VkResult r = pvkWaitForFences(s_vk.device, 1, &sl->fence, VK_TRUE, 2000000000ull);
        if (r == VK_SUCCESS) break;
        if (r != VK_TIMEOUT) {
            vk_device_lost_report(r);
            static int said;
            if (!said) { said = 1; VK_LOG("batch slot %d: fence wait failed (VkResult %d); the slot is not reused\n", (int)(sl - s_bt.s), (int)r); }
            return -1;
        }
        VK_LOG("batch slot %d: GPU has not finished after %d s (arena %llu bytes used)\n",
               (int)(sl - s_bt.s), 2 * (tries + 1), (unsigned long long)sl->used);
    }
    { extern unsigned long long g_rsx_gpu_wait_us; const unsigned long long d_ = ps3_qpc_us() - _t0;
      s_vkt_wait_us += d_; s_vkt_waits++; g_rsx_gpu_wait_us += d_; }
    if (sl->timed) {
        uint64_t ts[2];
        if (pvkGetQueryPoolResults(s_vk.device, sl->qp, 0, 2, sizeof ts, ts, sizeof ts[0],
                                   VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && ts[1] >= ts[0])
            rsx_gpu_time_batch((uint64_t)((double)(ts[1] - ts[0]) * s_ts_ns));
        vk_pt_retire(sl);
        sl->timed = 0;
    }
    pvkResetFences(s_vk.device, 1, &sl->fence);
    sl->submitted = 0;
    sl->batch_seq = 0;
    vk_bt_free_garbage(sl);
    return 0;
}

/* Minimum batch_seq of any currently recording or submitted batch slot, or
 * batch_seq + 1 when the GPU is idle. Geometry blocks with last_epoch strictly
 * less than this are guaranteed not referenced by any in-flight command buffer. */
static u64 vk_bt_min_active_epoch(void)
{
    u64 min_seq = s_bt.batch_seq + 1u;
    if (!s_bt.ready) return min_seq;
    for (u32 i = 0; i < VK_BT_SLOTS; i++) {
        const vk_bt_slot* sl = &s_bt.s[i];
        if ((sl->submitted || (s_bt.recording && i == s_bt.cur)) && sl->batch_seq && sl->batch_seq < min_seq)
            min_seq = sl->batch_seq;
    }
    return min_seq;
}

/* Every submitted slot done: the garbage they held (released images and
 * buffers) is freed. For an allocation that failed. */
static void vk_bt_reclaim(void)
{
    for (int i = 0; i < VK_BT_SLOTS; i++)
        if (!(s_bt.recording && i == (int)s_bt.cur)) vk_bt_wait_slot(&s_bt.s[i]);
}

/* Open the current slot for recording (waiting out its previous use). */
static int vk_bt_open(void)
{
    if (s_bt.recording) return 0;
    vk_bt_slot* sl = &s_bt.s[s_bt.cur];
    if (vk_bt_wait_slot(sl)) return -1;
    sl->used = 0;
    if (sl->pool) pvkResetDescriptorPool(s_vk.device, sl->pool, 0);
    VK_CHECK(pvkResetCommandBuffer(sl->cmd, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    VK_CHECK(pvkBeginCommandBuffer(sl->cmd, &bi), "vkBeginCommandBuffer");
    if (sl->qp) {
        pvkCmdResetQueryPool(sl->cmd, sl->qp, 0, 2);
        pvkCmdWriteTimestamp(sl->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, sl->qp, 0);
    }
    if (sl->pqp) { pvkCmdResetQueryPool(sl->cmd, sl->pqp, 0, 2u * VK_PT_MAX); sl->npass = 0; }
    s_vk.cmd = sl->cmd;
    s_bt.recording = 1;
    s_bt.epoch++;
    sl->batch_seq = ++s_bt.batch_seq;
    return 0;
}

/* Texture uploads hoisted ahead of the batch (RSX_UPLOAD_HOIST=0: off). A copy may
 * not be recorded inside a render pass, so an upload in the middle of the frame ended
 * the open pass, and the next draw reopened it on the same targets: their pixels
 * stored and loaded again for nothing (4 times a frame in Zolar Forest at 2x, ~11
 * MPix). An upload into a texture nothing in the open batch has used yet (and a new
 * texture's layout change) goes instead into a second command buffer submitted just
 * before the batch's, ordered after earlier batches and before this one by full
 * barriers. Returns the open batch's pre command buffer, or NULL (record as before). */
static int vk_upload_hoist_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("RSX_UPLOAD_HOIST"); on = !(e && e[0] == '0'); }
    return on && s_bt.ready;
}
static VkCommandBuffer vk_bt_pre(void)
{
    if (vk_bt_open()) return VK_NULL_HANDLE;
    vk_bt_slot* sl = &s_bt.s[s_bt.cur];
    if (!sl->pre_open) {
        if (pvkResetCommandBuffer(sl->pre, 0) != VK_SUCCESS) return VK_NULL_HANDLE;
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        if (pvkBeginCommandBuffer(sl->pre, &bi) != VK_SUCCESS) return VK_NULL_HANDLE;
        sl->pre_open = 1;
        s_vk.cmd = sl->pre;
        vk_full_barrier();
        s_vk.cmd = sl->cmd;
    }
    return sl->pre;
}

/* Ray-traced shadows' timeline semaphore (vk_rt_*; NULL elsewhere): the next
 * submit signals s_rt_tl_sig and/or waits for s_rt_tl_wait (0: neither), each
 * cleared once submitted, so the Metal trace between them is ordered on the GPU. */
static VkSemaphore s_rt_tl_sem;
static uint64_t s_rt_tl_sig, s_rt_tl_wait;

/* Submit the open batch. `wait`: block until the GPU finished it (and
 * everything before). Optional semaphores for the window present. */
static int vk_bt_submit(int wait, VkSemaphore wait_sem, VkSemaphore signal_sem)
{
    if (!s_bt.recording) {
        if (wait) for (u32 i = 0; i < VK_BT_SLOTS; i++) vk_bt_wait_slot(&s_bt.s[i]);
        return 0;
    }
    vk_bt_slot* sl = &s_bt.s[s_bt.cur];
    vk_pclr_flush(0, __LINE__);         /* clears never wait across a batch */
    vk_bt_end_pass();
    if (sl->qp) {
        pvkCmdWriteTimestamp(sl->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, sl->qp, 1);
        sl->timed = 1;
    }
    VK_CHECK(pvkEndCommandBuffer(sl->cmd), "vkEndCommandBuffer");
    VkCommandBuffer cbs[2] = { sl->pre, sl->cmd };
    if (sl->pre_open) {      /* the hoisted uploads, then everything after sees them */
        s_vk.cmd = sl->pre;
        vk_full_barrier();
        s_vk.cmd = sl->cmd;
        VK_CHECK(pvkEndCommandBuffer(sl->pre), "vkEndCommandBuffer(pre)");
        sl->pre_open = 0;
    } else cbs[0] = sl->cmd;
    VkPipelineStageFlags ws = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        .waitSemaphoreCount = wait_sem ? 1u : 0u, .pWaitSemaphores = &wait_sem,
                        .pWaitDstStageMask = &ws,
                        .commandBufferCount = cbs[0] == sl->cmd ? 1u : 2u, .pCommandBuffers = cbs,
                        .signalSemaphoreCount = signal_sem ? 1u : 0u, .pSignalSemaphores = &signal_sem };
    /* The timeline semaphore beside the present's (whose values are ignored). */
    VkSemaphore tws[2], tss[2];
    uint64_t twv[2] = { 0, 0 }, tsv[2] = { 0, 0 };
    VkPipelineStageFlags tst[2] = { ws, ws };
    VkTimelineSemaphoreSubmitInfoKHR tsi = { .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO_KHR };
    if (s_rt_tl_sem && (s_rt_tl_sig || s_rt_tl_wait)) {
        u32 nw = 0, ns = 0;
        if (wait_sem) tws[nw++] = wait_sem;
        if (s_rt_tl_wait) { twv[nw] = s_rt_tl_wait; tws[nw++] = s_rt_tl_sem; }
        if (signal_sem) tss[ns++] = signal_sem;
        if (s_rt_tl_sig) { tsv[ns] = s_rt_tl_sig; tss[ns++] = s_rt_tl_sem; }
        tsi.waitSemaphoreValueCount = nw; tsi.pWaitSemaphoreValues = twv;
        tsi.signalSemaphoreValueCount = ns; tsi.pSignalSemaphoreValues = tsv;
        si.pNext = &tsi;
        si.waitSemaphoreCount = nw; si.pWaitSemaphores = tws; si.pWaitDstStageMask = tst;
        si.signalSemaphoreCount = ns; si.pSignalSemaphores = tss;
        s_rt_tl_sig = s_rt_tl_wait = 0;
    }
    s_bt.recording = 0;
    s_bt_draws = 0;
    { const unsigned long long _t0 = ps3_qpc_us();
      VK_CHECK(pvkQueueSubmit(s_vk.queue, 1, &si, sl->fence), "vkQueueSubmit");
      s_vkt_submit_us += ps3_qpc_us() - _t0; s_vkt_submits++; }
    sl->submitted = 1;
    s_bt.cur = (s_bt.cur + 1) % VK_BT_SLOTS;
    if (wait) for (u32 i = 0; i < VK_BT_SLOTS; i++) vk_bt_wait_slot(&s_bt.s[i]);
    return 0;
}

/* Bump-allocate `bytes` from the open batch's arena; NULL when full. */
static void* vk_bt_alloc(VkDeviceSize bytes, VkDeviceSize align, VkDeviceSize* off)
{
    vk_bt_slot* sl = &s_bt.s[s_bt.cur];
    if (!sl->arena.ptr) return NULL;
    VkDeviceSize o = (sl->used + align - 1) / align * align;
    if (o + bytes > sl->arena.size) return NULL;
    sl->used = o + bytes;
    *off = o;
    return (u8*)sl->arena.ptr + o;
}
/* The same, for a block a descriptor spans `span` bytes of: `bytes` of them
 * are taken, but all of them lie inside the arena. */
static void* vk_bt_alloc_span(VkDeviceSize bytes, VkDeviceSize span, VkDeviceSize align, VkDeviceSize* off)
{
    vk_bt_slot* sl = &s_bt.s[s_bt.cur];
    if (!sl->arena.ptr) return NULL;
    const VkDeviceSize o = (sl->used + align - 1) / align * align;
    if (o + (span > bytes ? span : bytes) > sl->arena.size) return NULL;
    return vk_bt_alloc(bytes, align, off);
}

static int vk_bt_init(void)
{
    VkPhysicalDeviceProperties p;
    pvkGetPhysicalDeviceProperties(s_vk.phys, &p);
    s_bt.ubo_align = p.limits.minUniformBufferOffsetAlignment ? p.limits.minUniformBufferOffsetAlignment : 256;
    s_bt.sync_cmd = s_vk.cmd;
    if (rsx_gpu_time_on() && p.limits.timestampComputeAndGraphics && p.limits.timestampPeriod > 0.0f)
        s_ts_ns = p.limits.timestampPeriod;
    if (s_ts_ns > 0.0) vk_gpu_time_wrap();
    VK_LOG("GPU frame time %s%c", s_ts_ns > 0.0 ? "on ([gpu-time] lines)" : rsx_gpu_time_on() ? "unavailable: no graphics timestamps" : "off", 10);
    for (u32 i = 0; i < VK_BT_SLOTS; i++) {
        vk_bt_slot* sl = &s_bt.s[i];
        if (s_ts_ns > 0.0) {
            VkQueryPoolCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                          .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
            if (pvkCreateQueryPool(s_vk.device, &qci, NULL, &sl->qp) != VK_SUCCESS) sl->qp = VK_NULL_HANDLE;
            if (sl->qp && rsx_gpu_passes_on() && (sl->pt = calloc(VK_PT_MAX, sizeof(vk_pt_pass))) != NULL) {
                qci.queryCount = 2u * VK_PT_MAX;
                if (pvkCreateQueryPool(s_vk.device, &qci, NULL, &sl->pqp) != VK_SUCCESS) sl->pqp = VK_NULL_HANDLE;
            }
        }
        VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                            .commandPool = s_vk.pool,
                                            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                            .commandBufferCount = 1 };
        VK_CHECK(pvkAllocateCommandBuffers(s_vk.device, &cai, &sl->cmd), "vkAllocateCommandBuffers(batch)");
        VK_CHECK(pvkAllocateCommandBuffers(s_vk.device, &cai, &sl->pre), "vkAllocateCommandBuffers(batch pre)");
        VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        VK_CHECK(pvkCreateFence(s_vk.device, &fci, NULL, &sl->fence), "vkCreateFence(batch)");
        if (vk_create_host_buffer(&sl->arena, VK_BT_ARENA,
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                  VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT) ||
            !sl->arena.coherent) {
            VK_LOG("batch arena: no host-coherent memory\n"); return -1;
        }
        VkDescriptorPoolSize ps[5] = {
            { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2u * VK_BT_SETS },
            { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, (2u * RSX_MAX_TEXTURES + 8u) * VK_BT_SETS },
            { VK_DESCRIPTOR_TYPE_SAMPLER, RSX_MAX_TEXTURES * VK_BT_SETS },
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2u * VK_BT_SETS },   /* flash lights, velocity */
            { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2u * VK_BT_SETS },    /* the history store, HDR highlights */
        };
        VkDescriptorPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                           .maxSets = VK_BT_SETS, .poolSizeCount = 5, .pPoolSizes = ps };
        VK_CHECK(pvkCreateDescriptorPool(s_vk.device, &pci, NULL, &sl->pool), "vkCreateDescriptorPool(batch)");
    }
    s_bt.ready = 1;
    return 0;
}

static void vk_bt_shutdown(void)
{
    if (!s_bt.ready) return;
    if (s_bt.recording) vk_bt_submit(1, VK_NULL_HANDLE, VK_NULL_HANDLE);
    for (u32 i = 0; i < VK_BT_SLOTS; i++) vk_bt_wait_slot(&s_bt.s[i]);
    s_bt.shutting_down = 1;
    for (u32 i = 0; i < VK_BT_SLOTS; i++) {
        vk_bt_slot* sl = &s_bt.s[i];
        vk_bt_free_garbage(sl);
        free(sl->gb); sl->gb = NULL; sl->capgb = 0;
        vk_destroy_buffer(&sl->arena);
        if (sl->pool) pvkDestroyDescriptorPool(s_vk.device, sl->pool, NULL);
        if (sl->fence) pvkDestroyFence(s_vk.device, sl->fence, NULL);
        if (sl->qp) { pvkDestroyQueryPool(s_vk.device, sl->qp, NULL); sl->qp = VK_NULL_HANDLE; }
        if (sl->pqp) { pvkDestroyQueryPool(s_vk.device, sl->pqp, NULL); sl->pqp = VK_NULL_HANDLE; }
        free(sl->pt); sl->pt = NULL;
    }
    s_vk.cmd = s_bt.sync_cmd;
    s_bt.ready = 0;
}

/* Start recording an operation: open the batch, leave any render pass (the
 * callers record transfers and clears), and order it after everything so far.
 * Clears still waiting for a pass (vk_pclr_flush) go first, as the operation
 * may read or write their targets -- except for an upload into a texture
 * (s_pclr_keep), which no clear names. `why`: the caller's line. */
static int s_pclr_keep;
static u32 s_pclr_only;   /* vk_begin_only: the one target the operation touches with a clear waiting */
static int vk_begin_at(u32 why)
{
    const u32 only = s_pclr_only;
    s_pclr_only = 0;
    if (!s_bt.ready) {
        VK_CHECK(pvkResetCommandBuffer(s_vk.cmd, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        VK_CHECK(pvkBeginCommandBuffer(s_vk.cmd, &bi), "vkBeginCommandBuffer");
        return 0;
    }
    if (vk_bt_open()) return -1;
    if (!s_pclr_keep) vk_pclr_flush(only, why);
    vk_bt_end_pass_at(why);
    vk_full_barrier();
    if (s_ptrace) VK_LOG("[pass-trace] op L%u%c", why, 10);
    return 0;
}
#define vk_begin() vk_begin_at(__LINE__)
/* For an operation that reads or writes engine target `h` and no other target: only
 * h's waiting clear goes first; the others keep waiting for their passes. */
#define vk_begin_only(h) (s_pclr_only = (h), vk_begin_at(__LINE__))

/* The old contract: everything recorded so far has executed when this returns. */
static int vk_submit_and_wait(void)
{
    if (!s_bt.ready) {
        VK_CHECK(pvkEndCommandBuffer(s_vk.cmd), "vkEndCommandBuffer");
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                            .commandBufferCount = 1, .pCommandBuffers = &s_vk.cmd };
        VK_CHECK(pvkResetFences(s_vk.device, 1, &s_vk.fence), "vkResetFences");
        VK_CHECK(pvkQueueSubmit(s_vk.queue, 1, &si, s_vk.fence), "vkQueueSubmit");
        VK_CHECK(pvkWaitForFences(s_vk.device, 1, &s_vk.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
        return 0;
    }
    return vk_bt_submit(1, VK_NULL_HANDLE, VK_NULL_HANDLE);
}

/* End of an operation whose result only the GPU needs: stays in the batch. */
static int vk_defer(void) { return 0; }

/* Order this command buffer's use of an image after everything submitted
 * before it; from UNDEFINED it is also the one-time move to GENERAL. */
static void vk_barrier_image(VkImage img, VkImageAspectFlags aspect, VkImageLayout old_layout)
{
    VkImageMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        .oldLayout = old_layout, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img, .subresourceRange = { aspect, 0, VK_REMAINING_MIP_LEVELS, 0,
                                            VK_REMAINING_ARRAY_LAYERS },
    };
    pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                          VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &b);
}

/* ---------------------------------------------------------------------------
 * Texture unit 0
 * -------------------------------------------------------------------------*/
static void vk_write_texture_descriptor(void)
{
    VkDescriptorImageInfo ii = { .sampler = s_vk.sampler,
                                 .imageView = s_vk.tex_ready[0] ? s_vk.tex[0].view
                                                                : s_vk.dummy.view,
                                 .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkWriteDescriptorSet w = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                               .dstSet = s_vk.desc_set, .dstBinding = 0,
                               .descriptorCount = 1,
                               .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                               .pImageInfo = &ii };
    pvkUpdateDescriptorSets(s_vk.device, 1, &w, 0, NULL);
}

/* Replace *dst with an RGBA8 image of `nlv` levels: level m is lw[m] x lh[m]
 * texels, tightly packed, the levels one after another in `rgba`. */
static int vk_upload_texture_levels(vk_image* dst, const u8* rgba,
                                    const u32* lw, const u32* lh, u32 nlv)
{
    VkBufferImageCopy regions[RSX_MAX_TEXTURE_LEVELS];
    if (!nlv || nlv > RSX_MAX_TEXTURE_LEVELS) return -1;
    VkDeviceSize total = 0;
    for (u32 m = 0; m < nlv; m++) {
        regions[m] = (VkBufferImageCopy){
            .bufferOffset = total,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1 },
            .imageExtent = { lw[m], lh[m], 1 },
        };
        total += (VkDeviceSize)lw[m] * lh[m] * 4u;
    }
    vk_buffer staging = {0};
    if (vk_create_host_buffer(&staging, total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT) ||
        !staging.coherent) {
        vk_destroy_buffer(&staging); return -1;
    }
    memcpy(staging.ptr, rgba, (size_t)total);

    vk_image fresh = {0};
    if (vk_create_image_levels(&fresh, VK_FORMAT_R8G8B8A8_UNORM, lw[0], lh[0], nlv,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               VK_IMAGE_ASPECT_COLOR_BIT)) {
        vk_destroy_image(&fresh); vk_destroy_buffer(&staging); return -1;
    }
    int rc = vk_begin();
    if (!rc) {
        vk_barrier_image(fresh.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
        pvkCmdCopyBufferToImage(s_vk.cmd, staging.buf, fresh.img, VK_IMAGE_LAYOUT_GENERAL,
                                nlv, regions);
        rc = vk_submit_and_wait();
    }
    vk_destroy_buffer(&staging);
    if (rc) { vk_destroy_image(&fresh); return -1; }

    vk_destroy_image(dst);          /* idle: every submission is waited on */
    *dst = fresh;
    return 0;
}

static int vk_upload_texture(vk_image* dst, const u8* rgba, u32 w, u32 h)
{
    return vk_upload_texture_levels(dst, rgba, &w, &h, 1);
}

/* NV4097_SET_TEXTURE_ADDRESS wrap field, one per axis -- the table the Metal
 * backend and the live draw engine use: 1 WRAP, 2 MIRROR, 3 CLAMP_TO_EDGE,
 * 4 BORDER, 5 CLAMP, 6..8 MIRROR_ONCE. Vulkan 1.0 has MIRROR_CLAMP_TO_EDGE
 * only behind an extension, so the MIRROR_ONCE family clamps to edge here --
 * exact for texcoords in [0,1], the mirrored half is what is lost. */
static VkSamplerAddressMode vk_gcm_wrap(u32 w)
{
    switch (w & 0xFu) {
    case 1:  return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case 2:  return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case 4:  return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;      /* 3, 5..8, unset */
    }
}

/* vk_gcm_wrap, with BORDER as clamp-to-edge when the border colour is one
 * core Vulkan cannot express (vk_eng_sampler bc 3). */
static VkSamplerAddressMode vk_gcm_wrap_bc(u32 w, u32 bc)
{
    const VkSamplerAddressMode m = vk_gcm_wrap(w);
    return m == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER && bc == 3u ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : m;
}

/* A unit's sampler from its registers, decoded as the Metal backend's
 * samp_slot_for does: SET_TEXTURE_FILTER min at [18:16] (1 NEAREST,
 * 2 LINEAR, 3..6 the four nearest/linear x nearest/linear-mip pairs), mag at
 * [26:24]; SET_TEXTURE_CONTROL0 max LOD at [18:7], min LOD at [30:19], 4.8
 * fixed point. The LOD bias (FILTER [12:0]) is not applied, as in Metal.
 * VK_NULL_HANDLE on failure: the caller falls back to `sampler`. */
static VkSampler vk_unit_sampler(const rsx_texture_state* t)
{
    const u32 minf = (t->filter >> 16) & 7u, magf = (t->filter >> 24) & 7u;
    const u32 lod  = (t->control0 >> 7) & 0xFFFFFFu;       /* max then min LOD */
    const u64 key  = (u64)minf | ((u64)magf << 3)
                   | ((u64)(t->address & 0x000F0F0Fu) << 6) | ((u64)lod << 26);
    for (u32 i = 0; i < s_vk.samp_count; i++)
        if (s_vk.samp_cache[i].key == key) return s_vk.samp_cache[i].s;
    if (s_vk.samp_count >= VK_SAMPLER_CACHE) return VK_NULL_HANDLE;

    const int mip_present = (minf >= 3);
    const int mip_linear  = (minf == 5 || minf == 6);
    /* A min filter with no mip term samples level 0 only: pin the range. */
    const float min_lod = (float)((t->control0 >> 19) & 0xFFFu) / 256.0f;
    float max_lod = mip_present ? (float)((t->control0 >> 7) & 0xFFFu) / 256.0f : 0.0f;
    if (max_lod < min_lod) max_lod = min_lod;
    VkSamplerCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = (magf == 2) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
        .minFilter = (minf == 2 || minf == 4 || minf == 6) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
        .mipmapMode = mip_linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = vk_gcm_wrap(t->address),
        .addressModeV = vk_gcm_wrap(t->address >> 8),
        .addressModeW = vk_gcm_wrap(t->address >> 16),
        .minLod = min_lod, .maxLod = max_lod,
        .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
    };
    VkSampler smp = VK_NULL_HANDLE;
    if ((s_vkc[3]++, pvkCreateSampler(s_vk.device, &sci, NULL, &smp)) != VK_SUCCESS) return VK_NULL_HANDLE;
    s_vk.samp_cache[s_vk.samp_count].key = key;
    s_vk.samp_cache[s_vk.samp_count].s   = smp;
    s_vk.samp_count++;
    return smp;
}

/* One level of a guest texture into tightly packed RGBA8, with the null
 * backend's decode (rsx_null_backend.c, nullsw_bind_texture): formats that
 * decode to fewer than four bytes are splayed, alpha forced opaque. */
static int vk_decode_level_rgba8(u8* dst, const u8* src, u32 w, u32 h,
                                 const rsx_tex_layout* tl)
{
    const u32 pitch = w * 4u;
    if (tl->fmt == RSX_TEXFMT_R8G8B8A8) {
        rsx_texture_decode(dst, pitch, src, w, h, tl, rsx_texture_argb_is_rgba());
        return 0;
    }
    const u32 srcp = tl->row_bytes;
    u8* tmp = (u8*)malloc((size_t)srcp * h);
    if (!tmp) return -1;
    rsx_texture_decode(tmp, srcp, src, w, h, tl, 0);
    for (u32 y = 0; y < h; y++)
        for (u32 x = 0; x < w; x++) {
            const u8* sp = tmp + (size_t)y * srcp + (size_t)x * tl->bytes_per_texel;
            u8* dp = dst + (size_t)y * pitch + (size_t)x * 4u;
            dp[0] = sp[0];
            dp[1] = tl->bytes_per_texel > 1 ? sp[1] : sp[0];
            dp[2] = tl->bytes_per_texel > 2 ? sp[2] : sp[0];
            dp[3] = 255;
        }
    free(tmp);
    return 0;
}

/* Unit `unit` has nothing usable bound. The fallback path's descriptor only
 * ever shows unit 0, so only that one needs rewriting. */
static void vk_tex_off(u32 unit)
{
    s_vk.tex_ready[unit] = 0;
    s_vk.tex_sampler[unit] = VK_NULL_HANDLE;
    if (unit == 0) vk_write_texture_descriptor();
}

/* Same decode as the headless null backend (rsx_null_backend.c,
 * nullsw_bind_texture), so both backends sample identical texels. */
static void vk_cb_bind_texture(void* ud, u32 unit, const rsx_texture_state* t)
{
    (void)ud;
    if (unit >= RSX_MAX_TEXTURES || !t || !s_vk.device) return;
    if (!(t->control0 & 0x80000000u) || !t->offset) { vk_tex_off(unit); return; }

    u32 w = (t->image_rect >> 16) & 0xFFFFu;
    u32 h =  t->image_rect        & 0xFFFFu;
    if (!w || !h || w > 4096u || h > 4096u) { vk_tex_off(unit); return; }

    u32 ea = cellGcmResolveLocated((t->format & 3u) == 1u, t->offset);
    if (!vm_base || ea == 0xFFFFFFFFu) { vk_tex_off(unit); return; }
    const u32 fmt = (t->format >> 8) & 0xFFu;

    /* The whole mip chain, as the Metal backend reads it: SET_TEXTURE_FORMAT's
     * level count above bit 15 and SET_TEXTURE_CONTROL3's row pitch, laid out
     * by the shared rsx_texture_mip_chain() (which clamps the count to what
     * the dimensions allow). Cube maps are not handled yet: face 0 only. */
    const u32 levels    = (t->format >> 16) & 0xFFFFu;
    const u32 row_pitch = t->control3 & 0xFFFFFu;
    rsx_tex_level lv[RSX_MAX_TEXTURE_LEVELS];
    const u32 nlv = rsx_texture_mip_chain(fmt, w, h, levels, row_pitch, lv);
    if (!nlv || lv[0].tl.compressed) { vk_tex_off(unit); return; }   /* no BC path yet */

    size_t total = 0, off[RSX_MAX_TEXTURE_LEVELS];
    u32 lw[RSX_MAX_TEXTURE_LEVELS], lh[RSX_MAX_TEXTURE_LEVELS];
    for (u32 m = 0; m < nlv; m++) {
        off[m] = total;
        lw[m] = lv[m].w; lh[m] = lv[m].h;
        total += (size_t)lv[m].w * lv[m].h * 4u;
    }
    u8* buf = (u8*)malloc(total);
    if (!buf) { vk_tex_off(unit); return; }
    for (u32 m = 0; m < nlv; m++)
        if (vk_decode_level_rgba8(buf + off[m], vm_base + ea + lv[m].offset,
                                  lv[m].w, lv[m].h, &lv[m].tl)) {
            free(buf); vk_tex_off(unit); return;
        }
    s_vk.tex_ready[unit] = vk_upload_texture_levels(&s_vk.tex[unit], buf, lw, lh, nlv) == 0;
    free(buf);
    s_vk.tex_sampler[unit] = s_vk.tex_ready[unit] ? vk_unit_sampler(t) : VK_NULL_HANDLE;
    if (unit == 0) vk_write_texture_descriptor();
}

/* ---------------------------------------------------------------------------
 * Render pass, framebuffer, pipelines
 * -------------------------------------------------------------------------*/
static void vk_pick_eng_depth_format(void)
{
    /* D32_SFLOAT_S8_UINT keeps depth snapshots a plain float copy of the
     * depth aspect; D24_UNORM_S8_UINT has the stencil but no snapshots. */
    static const VkFormat candidates[] = { VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT };
    const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
    for (size_t i = 0; i < sizeof candidates / sizeof candidates[0]; i++) {
        VkFormatProperties fp;
        pvkGetPhysicalDeviceFormatProperties(s_vk.phys, candidates[i], &fp);
        if ((fp.optimalTilingFeatures & need) == need) {
            s_vk.eng_depth_format = candidates[i];
            s_vk.eng_depth_aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
            { extern unsigned g_rsx_depth_bpp; g_rsx_depth_bpp = candidates[i] == VK_FORMAT_D32_SFLOAT_S8_UINT ? 8u : 4u; }
            return;
        }
    }
    VK_LOG("engine: no depth+stencil format; stencil tests will always pass%c", 10);
    s_vk.eng_depth_format = s_vk.depth_format;
    s_vk.eng_depth_aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
}

static int vk_pick_depth_format(void)
{
    static const VkFormat candidates[] = {
        VK_FORMAT_D32_SFLOAT, VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_D16_UNORM
    };
    const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                      VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    for (size_t i = 0; i < sizeof candidates / sizeof candidates[0]; i++) {
        VkFormatProperties fp;
        pvkGetPhysicalDeviceFormatProperties(s_vk.phys, candidates[i], &fp);
        if ((fp.optimalTilingFeatures & need) == need) {
            s_vk.depth_format = candidates[i]; return 0;
        }
    }
    /* TRANSFER_DST is a 1.1 format feature bit; 1.0 drivers may not report
     * it although clears work. Retry on the attachment bit alone. */
    for (size_t i = 0; i < sizeof candidates / sizeof candidates[0]; i++) {
        VkFormatProperties fp;
        pvkGetPhysicalDeviceFormatProperties(s_vk.phys, candidates[i], &fp);
        if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
            s_vk.depth_format = candidates[i]; return 0;
        }
    }
    VK_LOG("no usable depth format\n");
    return -1;
}

static int vk_create_render_pass(void)
{
    VkAttachmentDescription att[2] = {
        { .format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT,
          .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
          .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
          .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
          .initialLayout = VK_IMAGE_LAYOUT_GENERAL, .finalLayout = VK_IMAGE_LAYOUT_GENERAL },
        { .format = s_vk.depth_format, .samples = VK_SAMPLE_COUNT_1_BIT,
          .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
          .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
          .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
          .initialLayout = VK_IMAGE_LAYOUT_GENERAL, .finalLayout = VK_IMAGE_LAYOUT_GENERAL },
    };
    VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_GENERAL };
    VkAttachmentReference dref = { 1, VK_IMAGE_LAYOUT_GENERAL };
    VkSubpassDescription sub = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                                 .colorAttachmentCount = 1, .pColorAttachments = &cref,
                                 .pDepthStencilAttachment = &dref };
    VkRenderPassCreateInfo rci = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                                   .attachmentCount = 2, .pAttachments = att,
                                   .subpassCount = 1, .pSubpasses = &sub };
    VK_CHECK(pvkCreateRenderPass(s_vk.device, &rci, NULL, &s_vk.render_pass), "vkCreateRenderPass");
    return 0;
}

/* The fixed-function path's depth buffer and the framebuffer of s_vk.color
 * with it, made by the first pass that draws into s_vk.color (that path, or
 * the touch overlay): recorded into the operation the caller has begun
 * (vk_begin), the depth starting at the far plane. Made at start-up, they were
 * 15 MB of depth at 2x (30 at 4x) that a game on the draw engine never uses. */
static int vk_main_fb(void)
{
    if (s_vk.framebuffer) return 0;
    if (!s_vk.depth.img &&
        vk_create_image(&s_vk.depth, s_vk.depth_format, s_vk.width, s_vk.height,
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT)) {
        vk_destroy_image(&s_vk.depth); return -1;
    }
    VkImageView views[2] = { s_vk.color.view, s_vk.depth.view };
    VkFramebufferCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                                    .renderPass = s_vk.render_pass, .attachmentCount = 2,
                                    .pAttachments = views, .width = s_vk.width,
                                    .height = s_vk.height, .layers = 1 };
    VK_CHECK((s_vkc[2]++, pvkCreateFramebuffer(s_vk.device, &fci, NULL, &s_vk.framebuffer)), "vkCreateFramebuffer");
    /* Far, not zero -- zero is the near plane, and a guest that enables LESS
     * before its first depth clear would draw nothing (the null backend
     * makes the same choice). */
    vk_barrier_image(s_vk.depth.img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
    const VkClearDepthStencilValue far_plane = { 1.0f, 0 };
    const VkImageSubresourceRange dr = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
    pvkCmdClearDepthStencilImage(s_vk.cmd, s_vk.depth.img, VK_IMAGE_LAYOUT_GENERAL, &far_plane, 1, &dr);
    return 0;
}

static int vk_create_shader(const uint32_t* code, size_t bytes, VkShaderModule* out)
{
    VkShaderModuleCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize = bytes, .pCode = code };
    VK_CHECK(pvkCreateShaderModule(s_vk.device, &ci, NULL, out), "vkCreateShaderModule");
    return 0;
}

static int vk_create_pipeline_objects(void)
{
    if (vk_create_shader(rsx_vk_fallback_vert_spv, sizeof rsx_vk_fallback_vert_spv, &s_vk.vs) ||
        vk_create_shader(rsx_vk_fallback_frag_spv, sizeof rsx_vk_fallback_frag_spv, &s_vk.fs))
        return -1;

    VkDescriptorSetLayoutBinding bind = {
        .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT };
    VkDescriptorSetLayoutCreateInfo lci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1, .pBindings = &bind };
    VK_CHECK(pvkCreateDescriptorSetLayout(s_vk.device, &lci, NULL, &s_vk.set_layout),
             "vkCreateDescriptorSetLayout");

    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 };
    VkDescriptorPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                       .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps };
    VK_CHECK(pvkCreateDescriptorPool(s_vk.device, &pci, NULL, &s_vk.desc_pool), "vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                        .descriptorPool = s_vk.desc_pool,
                                        .descriptorSetCount = 1, .pSetLayouts = &s_vk.set_layout };
    VK_CHECK(pvkAllocateDescriptorSets(s_vk.device, &dai, &s_vk.desc_set), "vkAllocateDescriptorSets");

    VkPushConstantRange pcr = { VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(int32_t) };
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                        .setLayoutCount = 1, .pSetLayouts = &s_vk.set_layout,
                                        .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    VK_CHECK(pvkCreatePipelineLayout(s_vk.device, &plci, NULL, &s_vk.pipe_layout),
             "vkCreatePipelineLayout");

    /* Nearest + repeat: the null backend's point sample with wrapping. */
    VkSamplerCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                                .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
                                .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                .maxLod = 0.0f };
    VK_CHECK((s_vkc[3]++, pvkCreateSampler(s_vk.device, &sci, NULL, &s_vk.sampler)), "vkCreateSampler");

    /* A 1x1 magenta dummy keeps the descriptor valid before any bind --
     * the same "not bound" colour the null backend's sampler returns. */
    static const u8 magenta[4] = { 0xFF, 0x00, 0xFF, 0xFF };
    if (vk_upload_texture(&s_vk.dummy, magenta, 1, 1)) return -1;
    static const u8 none[4] = { 0, 0, 0, 0 };
    if (vk_upload_texture(&s_vk.mat_none, none, 1, 1)) return -1;
    /* What an engine draw samples on a 2D unit with nothing bound: transparent
     * black (upstream #754), so a material reading a unit the title never
     * binds adds nothing; RSX_ENG_UNBOUND_MAGENTA=1 shows such units. The
     * fixed-function path keeps the magenta dummy above. */
    extern void ph_eng_unbound_texel(u8 out[4]);
    u8 unbound[4]; ph_eng_unbound_texel(unbound);
    if (vk_upload_texture(&s_vk.eng_unbound, unbound, 1, 1)) return -1;
    if (!s_vk.hout_dummy.img) {
        if (vk_create_image(&s_vk.hout_dummy, VK_FORMAT_R8G8B8A8_UNORM, 1, 1,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT)) {
            vk_destroy_image(&s_vk.hout_dummy); return -1;
        }
        if (vk_begin()) return -1;
        vk_barrier_image(s_vk.hout_dummy.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
        if (vk_submit_and_wait()) return -1;
    }
    if (!s_vk.fx_lights.buf &&
        vk_create_device_buffer(&s_vk.fx_lights, rsx_fx_light_bytes(),
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) return -1;
    /* The velocity buffer before its first size (vk_vel_presented): a header, no pixels. */
    if (!s_vel.buf.buf &&
        vk_create_device_buffer(&s_vel.buf, 32u,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) return -1;
    vk_write_texture_descriptor();
    return 0;
}

/* NV4097 depth function is the GL enum 0x200 NEVER .. 0x207 ALWAYS, which is
 * VkCompareOp 0..7 in the same order. Anything else passes, as in the null
 * and D3D12 backends (including the 1 rsx_state_init seeds). */
static u32 vk_compare_slot(u32 gl_func)
{
    return (gl_func >= 0x200u && gl_func <= 0x207u) ? gl_func - 0x200u
                                                    : (u32)VK_COMPARE_OP_ALWAYS;
}

static VkPipeline vk_get_pipeline(int ztest, int zwrite, u32 cmp)
{
    u32 slot = ((u32)ztest * 2u + (u32)zwrite) * 8u + cmp;
    if (s_vk.pipelines[slot]) return s_vk.pipelines[slot];

    VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = s_vk.vs, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = s_vk.fs, .pName = "main" },
    };
    VkVertexInputBindingDescription vb = { 0, sizeof(vk_vertex), VK_VERTEX_INPUT_RATE_VERTEX };
    VkVertexInputAttributeDescription va[3] = {
        { 0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(vk_vertex, pos) },
        { 1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(vk_vertex, col) },
        { 2, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(vk_vertex, uv)  },
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vb,
        .vertexAttributeDescriptionCount = 3, .pVertexAttributeDescriptions = va };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
    VkPipelineViewportStateCreateInfo vp = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .scissorCount = 1 };
    /* No culling: the null backend fills both windings. */
    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
    VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = ztest ? VK_TRUE : VK_FALSE,
        .depthWriteEnable = zwrite ? VK_TRUE : VK_FALSE,
        .depthCompareOp = (VkCompareOp)cmp };
    VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xF };
    VkPipelineColorBlendStateCreateInfo cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &cba };
    VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dy = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2, .pDynamicStates = dyn };
    VkGraphicsPipelineCreateInfo gci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = stages, .pVertexInputState = &vi,
        .pInputAssemblyState = &ia, .pViewportState = &vp, .pRasterizationState = &rs,
        .pMultisampleState = &ms, .pDepthStencilState = &ds, .pColorBlendState = &cb,
        .pDynamicState = &dy, .layout = s_vk.pipe_layout, .renderPass = s_vk.render_pass,
        .subpass = 0 };
    VkPipeline p = VK_NULL_HANDLE;
    VkResult r = (s_vkc[5]++, pvkCreateGraphicsPipelines(s_vk.device, VK_NULL_HANDLE, 1, &gci, NULL, &p));
    if (r != VK_SUCCESS) { VK_LOG("vkCreateGraphicsPipelines failed (%d)\n", (int)r); return VK_NULL_HANDLE; }
    s_vk.pipelines[slot] = p;
    return p;
}

/* ---------------------------------------------------------------------------
 * Draw path
 * -------------------------------------------------------------------------*/
static void vk_cb_track_state(void* ud, const rsx_state* state)
{
    (void)ud; s_vk.state = state;
}

static int vk_push_vertex(const float pos[4], const float col[4], const float uv[4])
{
    if (s_vk.cpu_count == s_vk.cpu_cap) {
        size_t cap = s_vk.cpu_cap ? s_vk.cpu_cap * 2 : 1024;
        vk_vertex* n = (vk_vertex*)realloc(s_vk.cpu_verts, cap * sizeof *n);
        if (!n) return -1;
        s_vk.cpu_verts = n; s_vk.cpu_cap = cap;
    }
    vk_vertex* v = &s_vk.cpu_verts[s_vk.cpu_count++];
    memcpy(v->pos, pos, sizeof v->pos);
    memcpy(v->col, col, sizeof v->col);
    v->uv[0] = uv[0]; v->uv[1] = uv[1];
    return 0;
}

/* One triangle, colour from its first vertex (the null backend's flat shade). */
static void vk_emit_tri(const rsx_state* st, u32 i0, u32 i1, u32 i2)
{
    float p[3][4], uv[3][4], col[4];
    rsx_fetch_attrib(st, 0, i0, p[0]);
    rsx_fetch_attrib(st, 0, i1, p[1]);
    rsx_fetch_attrib(st, 0, i2, p[2]);
    rsx_fetch_attrib(st, 3, i0, col);
    rsx_fetch_attrib(st, 8, i0, uv[0]);
    rsx_fetch_attrib(st, 8, i1, uv[1]);
    rsx_fetch_attrib(st, 8, i2, uv[2]);
    for (int k = 0; k < 3; k++) vk_push_vertex(p[k], col, uv[k]);
}

/* Called once per expanded triangle: the fixed-function path records the
 * null backend's flat-shaded vertex, the guest path all sixteen attributes. */
typedef void (*vk_tri_fn)(const rsx_state* st, u32 i0, u32 i1, u32 i2);

/* Primitive expansion, identical to the null backend's draw_prim(). */
static void vk_expand(const rsx_state* st, u32 prim, u32 first, u32 count, vk_tri_fn emit)
{
    switch (prim) {
    case RSX_PRIMITIVE_TRIANGLES:
        for (u32 i = 0; i + 2 < count; i += 3) emit(st, first + i, first + i + 1, first + i + 2);
        break;
    case RSX_PRIMITIVE_TRIANGLE_STRIP:
        for (u32 i = 0; i + 2 < count; i++)
            emit(st, first + i, first + i + 1 + (i & 1), first + i + 2 - (i & 1));
        break;
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_POLYGON:
        for (u32 i = 1; i + 1 < count; i++) emit(st, first, first + i, first + i + 1);
        break;
    case RSX_PRIMITIVE_QUADS:
        for (u32 i = 0; i + 3 < count; i += 4) {
            emit(st, first + i, first + i + 1, first + i + 2);
            emit(st, first + i, first + i + 2, first + i + 3);
        }
        break;
    case RSX_PRIMITIVE_QUAD_STRIP:
        for (u32 i = 0; i + 3 < count; i += 2) {
            emit(st, first + i, first + i + 1, first + i + 3);
            emit(st, first + i, first + i + 3, first + i + 2);
        }
        break;
    default:
        break;   /* points and lines: no coverage, as in the null backend */
    }
}

static int vk_ensure_vertex_buffer(VkDeviceSize bytes)
{
    if (s_vk.vertices.buf && s_vk.vertices.size >= bytes) return 0;
    VkDeviceSize size = s_vk.vertices.size ? s_vk.vertices.size : 64 * 1024;
    while (size < bytes) size *= 2;
    vk_destroy_buffer(&s_vk.vertices);   /* idle: every submission is waited on */
    if (vk_create_host_buffer(&s_vk.vertices, size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) return -1;
    if (!s_vk.vertices.coherent) { VK_LOG("vertex memory is not host-coherent\n"); return -1; }
    return 0;
}

/* ---------------------------------------------------------------------------
 * Guest programs (stage V3)
 *
 * With the HLSL -> SPIR-V translator built and PS3RECOMP_VK_GUEST_PROGRAMS=1,
 * a draw runs the guest's own vertex and fragment programs, as the Metal
 * backend's guest path does and keyed the same way: decompiled to HLSL by the
 * shared decompilers, translated by rsx_shader_spirv.cpp, cached per program.
 * Constants use the Metal/D3D12 layout: VPConst is the 512 transform
 * constants plus the viewport epilogue, PSConstants the fragment program's
 * inline constants plus fp_alpha.
 *
 * Vertices are still fetched and expanded on the CPU through the shared
 * rsx_fetch_attrib(), now all sixteen attributes (a disabled one reads its
 * constant register, as on the hardware). Every RSX vertex format therefore
 * arrives as float4, and the pipeline has one fixed input layout: location n
 * is attribute n, which is what the vertex decompiler declares.
 *
 * A program that needs a cube map or a vertex texture falls back to the
 * fixed-function path, with a message. Not honoured on this path yet: the RSX
 * viewport and scissor (the whole target is used, as on the fallback path),
 * blending, stencil, culling, per-unit sampler state.
 * -------------------------------------------------------------------------*/
#define VK_VP_CACHE      256
#define VK_FP_CACHE      512
#define VK_GPIPE_CACHE   512
#define VK_FP_MAX_BYTES  4096u              /* bound on a fragment program, as Metal/D3D12 */
#define VK_HLSL_BYTES    (256u * 1024u)
#define VK_SPV_WORDS     (256u * 1024u)
#define VK_VPCONST_BYTES ((RSX_MAX_VERTEX_CONSTANTS + 2u) * 16u)
#define VK_GUEST_ATTRS   16u
#define VK_GUEST_FLOATS  (VK_GUEST_ATTRS * 4u)   /* per vertex */

typedef struct { u32 hash; VkShaderModule mod; } vk_vp_entry;
typedef struct { u64 key; VkShaderModule mod; u32 nconst; } vk_fp_entry;
typedef struct { int vs, fs; u32 depth_key; VkPipeline pipe; } vk_gpipe_entry;

static struct {
    int                   on;
    char*                 hlsl;
    u32*                  spv;
    char                  log[4096];
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout      pipe_layout;
    VkPipelineCache       pcache;           /* RSX_PIPELINE_CACHE: kept on disk */
    unsigned              pcache_dirty;     /* pipelines built since the last save */
    u32                   pcache_salt;      /* RSX_PIPELINE_SALT (tests): vk_vdesc_build */
    uint64_t              pcache_key;       /* this build and descriptor layout (rsx_pcache_key) */
    VkDescriptorPool      pool;
    VkDescriptorSet       set;
    vk_buffer             ubo;              /* VPConst at 0, PSConstants at ps_off */
    VkDeviceSize          ps_off;
    VkDeviceSize          max_ubo_range;
    vk_buffer             vertices;
    float*                cpu;
    size_t                cpu_cap, cpu_count;   /* in vertices */
    vk_vp_entry           vp[VK_VP_CACHE];     u32 vp_count;
    vk_fp_entry           fp[VK_FP_CACHE];     u32 fp_count;
    vk_gpipe_entry        pipes[VK_GPIPE_CACHE]; u32 pipe_count;
    rsx_fp_constant_block consts;
    u32                   draws, last_draws;
    u32                   warned;
} s_g;

int rsx_vulkan_backend_guest_programs(void)
{
    const char* v = getenv("PS3RECOMP_VK_GUEST_PROGRAMS");
    return rsx_hlsl_to_spirv_available() && v && v[0] && v[0] != '0';
}

static u32 vk_fnv1a32(const u8* p, u32 n)
{
    u32 h = 2166136261u;
    for (u32 i = 0; i < n; i++) { h ^= p[i]; h *= 16777619u; }
    return h;
}

static u64 vk_fnv1a64(const void* d, size_t n, u64 h)
{
    const u8* p = (const u8*)d;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

/* Built from the registers, as the Metal and D3D12 backends do. */
static u32 vk_cube_mask(const rsx_state* st)
{
    u32 m = 0;
    for (u32 u = 0; u < RSX_MAX_TEXTURES; u++) {
        const rsx_texture_state* t = &st->textures[u];
        const u32 w = (t->image_rect >> 16) & 0xFFFFu, h = t->image_rect & 0xFFFFu;
        if ((t->control0 & 0x80000000u) && (t->format & 4u) && w && w == h) m |= 1u << u;
    }
    return m;
}

static u32 vk_vtex_mask(const rsx_state* st)
{
    u32 m = 0;
    for (u32 u = 0; u < RSX_MAX_VERTEX_TEXTURES; u++)
        if (st->vertex_textures[u].control0 & 0x80000000u) m |= 1u << u;
    return m;
}

static VkShaderModule vk_guest_module(const char* what, int stage)
{
    u32 n = 0;
    if (rsx_hlsl_to_spirv(s_g.hlsl, stage, s_g.spv, VK_SPV_WORDS, &n,
                          s_g.log, sizeof s_g.log) != 0) {
        VK_LOG("%s: %s\n", what, s_g.log);
        return VK_NULL_HANDLE;
    }
    VkShaderModuleCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize = (size_t)n * 4u, .pCode = s_g.spv };
    VkShaderModule m = VK_NULL_HANDLE;
    if (pvkCreateShaderModule(s_vk.device, &ci, NULL, &m) != VK_SUCCESS) {
        VK_LOG("%s: vkCreateShaderModule failed\n", what);
        return VK_NULL_HANDLE;
    }
    return m;
}

/* The vertex program, keyed on its own bytes to its end bit (as Metal). */
static int vk_vp_slot(const rsx_state* st)
{
    if (st->vp_ucode_bytes < 16) return -1;
    u32 vstart = st->transform_program_start * 16u;
    if (vstart >= st->vp_ucode_bytes) vstart = 0;
    const u8* uc = st->vp_ucode + vstart;
    const u32 avail = st->vp_ucode_bytes - vstart;
    const u32 instrs = rsx_vp_program_size_instrs(uc, avail);
    const u32 len = instrs ? instrs * 16u : avail;
    const u32 hash = vk_fnv1a32(uc, len);
    for (u32 i = 0; i < s_g.vp_count; i++)
        if (s_g.vp[i].hash == hash) return s_g.vp[i].mod ? (int)i : -1;
    if (s_g.vp_count >= VK_VP_CACHE) return -1;

    char what[64];
    snprintf(what, sizeof what, "vertex program %08X", hash);
    VkShaderModule m = VK_NULL_HANDLE;
    const int ni = rsx_vp_decompile_ex(uc, len, 0, s_g.hlsl, VK_HLSL_BYTES);
    if (ni <= 0) VK_LOG("%s: decompile failed (%d)\n", what, ni);
    else         m = vk_guest_module(what, RSX_SHADER_STAGE_VERTEX);
    if (s_g.vp_count < 32)
        VK_LOG("%s: %d instrs -> %s\n", what, ni, m ? "ok" : "FAILED (fixed-function instead)");
    const int slot = (int)s_g.vp_count++;
    s_g.vp[slot].hash = hash;
    s_g.vp[slot].mod  = m;
    return m ? slot : -1;
}

/* The fragment program, resolved and keyed as the Metal backend's
 * fp_slot_for: structure (inline constants live in PSConstants), export
 * width, and the alpha test patched into the source. No cube units here --
 * the caller has already sent those to the fixed-function path. */
static int vk_fp_slot(const rsx_state* st, const u8** uc)
{
    if (!vm_base || st->shader_program == 0) return -1;
    const u32 off = cellGcmResolveLocated((st->shader_program & 3u) == 1u,
                                          st->shader_program & ~3u);
    if (off == 0xFFFFFFFFu) return -1;
    *uc = vm_base + off;
    u64 key = rsx_fp_structural_hash(*uc, VK_FP_MAX_BYTES, 1469598103934665603ull);
    if (!key) return -1;                       /* malformed or unterminated */
    const u32 ctrl     = st->shader_control;
    const u32 ctrl_key = ctrl & CELL_GCM_SHADER_CONTROL_32_BITS_EXPORTS;
    const u32 alpha_en = (st->alpha_test_enable && st->alpha_func != 0x0207u) ? 1u : 0u;
    const u32 alpha_fn = alpha_en ? st->alpha_func : 0u;
    key = vk_fnv1a64(&ctrl_key, sizeof ctrl_key, key);
    key = vk_fnv1a64(&alpha_en, sizeof alpha_en, key);
    key = vk_fnv1a64(&alpha_fn, sizeof alpha_fn, key);
    for (u32 i = 0; i < s_g.fp_count; i++)
        if (s_g.fp[i].key == key) return s_g.fp[i].mod ? (int)i : -1;
    if (s_g.fp_count >= VK_FP_CACHE) return -1;

    char what[64];
    snprintf(what, sizeof what, "fragment program %016llX", (unsigned long long)key);
    VkShaderModule m = VK_NULL_HANDLE;
    u32 nconst = 0;
    int ni = rsx_fp_decompile_buffered_ex(*uc, VK_FP_MAX_BYTES, ctrl, 0,
                                          s_g.hlsl, VK_HLSL_BYTES, &nconst);
    if (ni > 0 && alpha_en &&
        rsx_fp_apply_alpha_test_buffered(s_g.hlsl, VK_HLSL_BYTES, st->alpha_func) < 0)
        ni = -1;
    if (ni <= 0) VK_LOG("%s: decompile failed (%d)\n", what, ni);
    else         m = vk_guest_module(what, RSX_SHADER_STAGE_FRAGMENT);
    if (s_g.fp_count < 32)
        VK_LOG("%s: %d instrs, %u constants -> %s\n", what, ni, nconst,
               m ? "ok" : "FAILED (fixed-function instead)");
    const int slot = (int)s_g.fp_count++;
    s_g.fp[slot].key    = key;
    s_g.fp[slot].mod    = m;
    s_g.fp[slot].nconst = nconst;
    return m ? slot : -1;
}

static VkPipeline vk_guest_pipeline(int vs, int fs, int ztest, int zwrite, u32 cmp)
{
    const u32 dkey = (u32)ztest | ((u32)zwrite << 1) | (cmp << 2);
    for (u32 i = 0; i < s_g.pipe_count; i++)
        if (s_g.pipes[i].vs == vs && s_g.pipes[i].fs == fs && s_g.pipes[i].depth_key == dkey)
            return s_g.pipes[i].pipe;
    if (s_g.pipe_count >= VK_GPIPE_CACHE) return VK_NULL_HANDLE;

    VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = s_g.vp[vs].mod, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = s_g.fp[fs].mod, .pName = "main" },
    };
    VkVertexInputBindingDescription vb = { 0, VK_GUEST_FLOATS * 4u, VK_VERTEX_INPUT_RATE_VERTEX };
    VkVertexInputAttributeDescription va[VK_GUEST_ATTRS];
    for (u32 a = 0; a < VK_GUEST_ATTRS; a++) {
        va[a].location = a;
        va[a].binding  = 0;
        va[a].format   = VK_FORMAT_R32G32B32A32_SFLOAT;
        va[a].offset   = a * 16u;
    }
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vb,
        .vertexAttributeDescriptionCount = VK_GUEST_ATTRS, .pVertexAttributeDescriptions = va };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
    VkPipelineViewportStateCreateInfo vp = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .scissorCount = 1 };
    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
    VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = ztest ? VK_TRUE : VK_FALSE,
        .depthWriteEnable = zwrite ? VK_TRUE : VK_FALSE,
        .depthCompareOp = (VkCompareOp)cmp };
    VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xF };
    VkPipelineColorBlendStateCreateInfo cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &cba };
    VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dy = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2, .pDynamicStates = dyn };
    VkGraphicsPipelineCreateInfo gci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = stages, .pVertexInputState = &vi,
        .pInputAssemblyState = &ia, .pViewportState = &vp, .pRasterizationState = &rs,
        .pMultisampleState = &ms, .pDepthStencilState = &ds, .pColorBlendState = &cb,
        .pDynamicState = &dy, .layout = s_g.pipe_layout, .renderPass = s_vk.render_pass,
        .subpass = 0 };
    VkPipeline p = VK_NULL_HANDLE;
    VkResult r = (s_vkc[5]++, pvkCreateGraphicsPipelines(s_vk.device, VK_NULL_HANDLE, 1, &gci, NULL, &p));
    if (r != VK_SUCCESS) {
        VK_LOG("guest pipeline: vkCreateGraphicsPipelines failed (%d)\n", (int)r);
        return VK_NULL_HANDLE;
    }
    vk_gpipe_entry* e = &s_g.pipes[s_g.pipe_count++];
    e->vs = vs; e->fs = fs; e->depth_key = dkey; e->pipe = p;
    return p;
}

/* One vertex: all sixteen attributes as float4, attribute n at float 4n. */
static int vk_guest_push(const rsx_state* st, u32 idx)
{
    if (s_g.cpu_count == s_g.cpu_cap) {
        size_t cap = s_g.cpu_cap ? s_g.cpu_cap * 2 : 1024;
        float* n = (float*)realloc(s_g.cpu, cap * VK_GUEST_FLOATS * sizeof(float));
        if (!n) return -1;
        s_g.cpu = n; s_g.cpu_cap = cap;
    }
    float* v = s_g.cpu + s_g.cpu_count * VK_GUEST_FLOATS;
    for (u32 a = 0; a < VK_GUEST_ATTRS; a++) rsx_fetch_attrib(st, (int)a, idx, v + a * 4u);
    s_g.cpu_count++;
    return 0;
}

static void vk_guest_tri(const rsx_state* st, u32 i0, u32 i1, u32 i2)
{
    vk_guest_push(st, i0);
    vk_guest_push(st, i1);
    vk_guest_push(st, i2);
}

/* RSX_PIPELINE_CACHE=<file>: the driver's pipeline cache, loaded at start and
 * written back (through a unique temporary file) a few seconds after new
 * pipelines were built, so a later run skips the driver's own compile. A
 * driver rejects data from another driver or device itself (the header
 * carries the vendor, device and cache UUID), so a stale file is harmless --
 * and when it is (a driver update), RSX_PIPELINE_LIST rebuilds the pipelines
 * already seen in the background (vk_plist_open, by the engine's pipelines). */
static void vk_plist_open(int rebuild);
static void vk_plist_close(void);
static void vk_prog_open(void);
static void vk_prog_close(void);
static void vk_skeys_start(void);

/* APH_PREPARE=1 (the launcher's "Prepare shaders"): main.cpp brings Vulkan
 * up without the game and calls rsx_vulkan_prepare_shaders, which builds every
 * listed pipeline variant on all cores into the pipeline cache and exits. */
static int vk_prepare_mode(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("APH_PREPARE"); on = e && *e == '1'; }
    return on;
}

/* The program list: RSX_PROGRAM_LIST, or the one beside the pipeline cache that
 * vk_pcache_init picks when that names none. Kept here rather than put into the
 * environment, which other threads may be reading by then (setenv is not safe
 * against a concurrent getenv). */
static char s_prog_list_default[1100];
static const char* vk_prog_list_path(void)
{
    const char* p = getenv("RSX_PROGRAM_LIST");
    return (p && *p) ? p : s_prog_list_default;
}

/* <the pipeline cache's folder>/<name> into out; 0 when there is no cache path. */
static int vk_cache_sibling(char* out, size_t cap, const char* name)
{
    const char* pc = getenv("RSX_PIPELINE_CACHE");
    if (!pc || !*pc) return 0;
    snprintf(out, cap, "%s", pc);
    char* sl = strrchr(out, '/');
    char* bs = strrchr(out, '\\');
    if (bs && (!sl || bs > sl)) sl = bs;
    if (!sl) return 0;
    snprintf(sl + 1, cap - (size_t)(sl + 1 - out), "%s", name);
    return 1;
}

/* <cache folder>/shaders.state, for the launcher: what this start found in the
 * pipeline cache -- ok, empty, or refused (another driver built it: a driver
 * update, so the shaders want preparing again). */
static void vk_shaders_state(const char* what)
{
    char path[1100];
    if (!vk_cache_sibling(path, sizeof path, "shaders.state")) return;
    FILE* f = fopen(path, "w");
    if (!f) return;
    VkPhysicalDeviceProperties p;
    pvkGetPhysicalDeviceProperties(s_vk.phys, &p);
    fprintf(f, "cache=%s\ndriver=", what);
    for (int i = 0; i < VK_UUID_SIZE; i++) fprintf(f, "%02x", p.pipelineCacheUUID[i]);
    fprintf(f, "\ndriver_version=%u\ngpu=%s\n", p.driverVersion, p.deviceName);
    fclose(f);
}
static SDL_atomic_t s_pw_dirty;          /* the pre-warm built pipelines: save the cache */
static void* s_pw_blob; static size_t s_pw_blob_n;   /* vk_prewarm_thread */
#define VK_PW_MAX_WORKERS 16             /* the boot pre-warm's (up to 8) and the up-front compile's */
static VkPipelineCache s_pw_cache[VK_PW_MAX_WORKERS];   /* the pre-warm workers' own (keep mode) */
static u32 s_pw_bg_nth;                 /* workers the boot pre-warm started; the rest are the up-front compile's */
static u32 s_pw_total;                  /* variants the pre-warm took on */
static SDL_atomic_t s_pw_fg_stop;       /* the up-front compile's workers stop (skipped) */
static SDL_atomic_t s_pw_merge;            /* 1: the workers are done, their caches wait for vk_ap_merge */
/* macOS: MoltenVK's pipeline cache holds MSL, and creating a cache from a
 * file compiles every Metal library in it, one after another, before
 * vkCreatePipelineCache returns: 53 s for a 15 MB file on an M1 Pro, on the
 * window's thread (the beach ball at every start, growing as the file
 * grows). So on macOS the file is neither loaded nor saved unless
 * RSX_PIPELINE_CACHE_LOAD=1 or shaders compile before play (below); the pre-warm builds the listed variants from
 * RSX_PIPELINE_LIST on background threads instead (vk_prewarm_thread). */
int phl_prewarm_setting(void);   /* Perihelion crates/runtime prewarm: 1 compiles before play */
int phl_prewarm_input_held(void);   /* and 1 while the title screen is held for that compile */
static int vk_pcache_file_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("RSX_PIPELINE_CACHE_LOAD");
#ifdef __APPLE__
        /* Compiling before play (the default): loaded and saved. With the Metal shader
         * cache warm a 6.6 MB file took 37 ms, and the up-front compile 1.5 s instead of
         * 8.5 s, with no pipeline left to build in play (2x 1.20 route, 2026-12-09). */
        on = e && *e ? *e == '1' : phl_prewarm_setting();
#else
        on = !(e && *e == '0');
#endif
    }
    return on;
}

/* The pipeline cache file. On macOS, unless RSX_PIPELINE_CACHE_LOAD=1 names the old
 * one, it is pipelines-metal.bin beside RSX_PIPELINE_CACHE: a file kept from before the
 * cache was loaded there by default holds Metal libraries for shaders this build no longer
 * generates, and MoltenVK compiles every one of them at load (a 19 MB 1.00 file from
 * 2026-11-17 held a launch for about 40 s). The new file only ever holds what this
 * build's runs saved. */
static const char* vk_pcache_path(void)
{
    static char s_path[1100];
    static int done;
    if (!done) {
        done = 1;
        const char* p = getenv("RSX_PIPELINE_CACHE");
        snprintf(s_path, sizeof s_path, "%s", p ? p : "");
#ifdef __APPLE__
        const char* e = getenv("RSX_PIPELINE_CACHE_LOAD");
        if (s_path[0] && !(e && *e == '1') && !vk_cache_sibling(s_path, sizeof s_path, "pipelines-metal.bin"))
            s_path[0] = 0;
#endif
    }
    return s_path[0] ? s_path : NULL;
}

/* vk_pcache_init's cache creation, run through phl_run_pumping (crates/runtime pump.rs). */
extern int phl_run_pumping(int (*work)(void*), void* arg, void (*pump)(void*), void* pump_arg, unsigned period_ms);
typedef struct { const VkPipelineCacheCreateInfo* ci; VkPipelineCache* out; VkResult r; } vk_pcache_job;
static int vk_pcache_job_run(void* p)
{
    vk_pcache_job* j = (vk_pcache_job*)p;
    j->r = pvkCreatePipelineCache(s_vk.device, j->ci, NULL, j->out);
    return 0;
}
static void vk_pump_cb(void* u) { (void)u; vk_keep_responsive(); }

static void vk_pcache_init(void)
{
    const char* path = vk_pcache_path();
    void* data = NULL; size_t n = 0;
    if (path && *path && !vk_pcache_file_on())
        VK_LOG("pipeline cache: %s not loaded (RSX_PIPELINE_CACHE_LOAD=1 loads it; MoltenVK compiles all of it up front)\n", path);
    if (path && *path && vk_pcache_file_on()) {
        FILE* f = fopen(path, "rb");
        if (f) {
            fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
            /* RSX_PIPELINE_CACHE_MB (default 192): a bigger file is not
             * loaded -- the driver keeps all of it in RAM for the whole run,
             * and nothing ever prunes it (a dev run/ reached 85 MB with debug
             * variants). The next save writes only what this run builds. High
             * enough that a whole playthrough's pipelines never trip it, or
             * every later start would rebuild them all. */
            const char* mb_ = getenv("RSX_PIPELINE_CACHE_MB");
            const long cap_ = (long)(mb_ && atoi(mb_) > 0 ? atoi(mb_) : 192) << 20;
            if (len > cap_) VK_LOG("pipeline cache: %s is %ld MB, over the %ld MB cap: starting fresh\n",
                                   path, len >> 20, cap_ >> 20);
            else if (len > 0 && (data = malloc((size_t)len)) &&
                     fread(data, 1, (size_t)len, f) == (size_t)len) n = (size_t)len;
            fclose(f);
            /* Saved by another build or descriptor layout (or before the key file): its MSL
             * may bind textures where this build's layout has none, and Metal refuses those
             * pipelines. Start fresh; the pre-warm rebuilds the listed ones. */
            if (n && !rsx_pcache_key_matches(path, s_g.pcache_key)) {
                VK_LOG("pipeline cache: %s was saved by another build or descriptor layout: starting fresh\n", path);
                free(data); data = NULL; n = 0;
            }
        }
    }
    vk_keep_responsive();
    VkPipelineCacheCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
                                     .initialDataSize = n, .pInitialData = n ? data : NULL };
    int rebuild = n == 0;                                    /* nothing to start from */
    const unsigned long long t_load = ps3_qpc_us();         /* MoltenVK compiles every library in it here */
    /* On a thread of its own while this one keeps taking window events: with
     * Metal's compiler cache cold (a new build's first launch) that compile
     * took 135 s, a black window with the spinning cursor (crates/runtime pump.rs). */
    vk_pcache_job job = { &ci, &s_g.pcache, VK_ERROR_INITIALIZATION_FAILED };
    if (phl_run_pumping(vk_pcache_job_run, &job, vk_pump_cb, NULL, 16) != 0)
        job.r = pvkCreatePipelineCache(s_vk.device, &ci, NULL, &s_g.pcache);
    if (job.r != VK_SUCCESS) {
        ci.initialDataSize = 0; ci.pInitialData = NULL;      /* data refused: start empty */
        rebuild = 1;
        if (pvkCreatePipelineCache(s_vk.device, &ci, NULL, &s_g.pcache) != VK_SUCCESS)
            s_g.pcache = VK_NULL_HANDLE;
    }
    if (path && *path && vk_pcache_file_on())
        VK_LOG("pipeline cache: %s, %zu bytes loaded in %.0f ms\n", path, n, (ps3_qpc_us() - t_load) / 1e3);
    /* The header names the driver that built it (32 bytes: size, version,
     * vendor, device, pipelineCacheUUID); a driver update changes the UUID and
     * the driver then ignores the whole file without a word -- every pipeline
     * is compiled again the first time it is drawn (owner, 2026-10-20: more
     * stutter right after a graphics driver update). Say so in log.txt. */
    if (n >= 32) {
        VkPhysicalDeviceProperties p;
        pvkGetPhysicalDeviceProperties(s_vk.phys, &p);
        if (memcmp((const unsigned char*)data + 16, p.pipelineCacheUUID, VK_UUID_SIZE) != 0) {
            VK_LOG("pipeline cache: built by another driver version (graphics driver updated?) -- not usable, "
                   "rebuilding\n");
            rebuild = 1;
        }
    }
    vk_shaders_state(n == 0 ? "empty" : rebuild ? "refused" : "ok");
    if (n && data) { s_pw_blob = data; s_pw_blob_n = n; }   /* the pre-warm's caches start from it (vk_plist_open frees it otherwise) */
    else free(data);
    { const char* s = getenv("RSX_PIPELINE_SALT"); s_g.pcache_salt = s ? (u32)strtoul(s, NULL, 0) : 0u; }
    /* The program list next to the pipeline cache when nobody named
     * one (the macOS player and the routes did not): what lets the pre-warm
     * make a list recorded by an older build fit this one (vk_rg_scan). */
    { const char* pl = getenv("RSX_PROGRAM_LIST");
      if ((!pl || !*pl) && !vk_cache_sibling(s_prog_list_default, sizeof s_prog_list_default, "program-list.bin"))
          s_prog_list_default[0] = 0; }
    if (s_g.pcache) vk_plist_open(rebuild);                  /* and the pre-warm, if needed */
    vk_prog_open();
    vk_skeys_start();                                        /* and the shipped shader keys */
}

/* The save runs on a thread of its own: fetching an 18 MB cache from the
 * driver and writing it took ~160 ms, and done from the draw path it was a
 * visible hitch every 5 s while new pipelines kept appearing. Reading a
 * pipeline cache's data needs no external synchronisation against pipeline
 * creation, so the render thread carries on. */
static SDL_atomic_t s_pcache_busy;
static SDL_atomic_t s_pw_running;      /* pre-warm has not finished using its caches */
static void vk_prewarm_release_caches(int merge_into_main);
static void vk_ap_merge(void);
static int SDLCALL vk_pcache_save_thread(void* arg)
{
    ps3_thread_name("pipeline cache save");
    const char* path = (const char*)arg;
    int saved = 0;
    size_t n = 0;
    if (pvkGetPipelineCacheData(s_vk.device, s_g.pcache, &n, NULL) == VK_SUCCESS && n) {
        void* data = malloc(n);
        if (data && pvkGetPipelineCacheData(s_vk.device, s_g.pcache, &n, data) == VK_SUCCESS) {
            char tmp[1100];
            FILE* f = vk_open_cache_tmp(path, tmp, sizeof tmp);
            if (f) {
                const int written = fwrite(data, 1, n, f) == n;
                saved = vk_finish_cache_write(f, written, tmp, path) == 0;
                if (saved) rsx_pcache_key_mark(path, s_g.pcache_key);
            }
        }
        free(data);
    }
    /* The render thread consumes this flag; only it owns pcache_dirty. */
    if (!saved) SDL_AtomicSet(&s_pw_dirty, 1);
    SDL_AtomicSet(&s_pcache_busy, 0);
    return saved ? 0 : -1;
}

static void vk_pcache_save(int force)
{
    static unsigned long long s_last;
    static const char* path = (const char*)-1;
    if (path == (const char*)-1) path = vk_pcache_path();
    if (SDL_AtomicSet(&s_pw_dirty, 0)) s_g.pcache_dirty++;
    const int file_on = s_g.pcache && path && *path && vk_pcache_file_on();
    /* Finished worker caches can go even when only their pipelines are
     * kept. Avoid merging while the file worker is reading the main cache. */
    if (!file_on) {
        vk_prewarm_release_caches(0);
    } else if (SDL_AtomicGet(&s_pw_merge) == 1 && SDL_AtomicCAS(&s_pcache_busy, 0, 1)) {
        vk_prewarm_release_caches(1);
        SDL_AtomicSet(&s_pcache_busy, 0);
    }
    if (!file_on || !s_g.pcache_dirty) return;
    const unsigned long long now = ps3_qpc_us();
    if (!force && now - s_last < 5000000ull) return;      /* batch a burst of builds */
    if (!SDL_AtomicCAS(&s_pcache_busy, 0, 1)) return;     /* one save at a time */
    vk_ap_merge();
    s_last = now;
    s_g.pcache_dirty = 0;                                 /* builds from here on re-dirty it */
    if (force) { vk_pcache_save_thread((void*)path); return; }
    SDL_Thread* t = SDL_CreateThread(vk_pcache_save_thread, "pcache-save", (void*)path);
    if (t) SDL_DetachThread(t);
    else vk_pcache_save_thread((void*)path);
}

/* ---------------------------------------------------------------------------
 * Ray-traced shadows (perihelion-runtime rsx::rt), on Apple through Metal.
 *
 * MoltenVK has no Vulkan ray tracing, so the tracing runs in Metal on the
 * MTLBuffers behind three Vulkan buffers (VK_EXT_metal_objects), in descriptor
 * set 1 of every engine pipeline: the capture buffer (scene vertices in ray
 * space, written by capture variants of the scene draws' vertex programs), the
 * request buffer (rays the light shaders file) and the visibility words (one
 * bit per pixel). A light draw whose pixel program traces is drawn twice: a
 * request pass with nothing written to its targets, then, once the GPU has
 * finished it and Rust has built the frame's structure and traced the rays,
 * the real draw, which reads its pixel's bit. Push constants say what each
 * draw does (vk_rt_push). The CPU waits for the GPU at each light draw:
 * simple and correct, and the first thing to change (shared events, and a
 * frame's light draws traced together) once it is seen to work.
 * -------------------------------------------------------------------------*/
#if defined(__APPLE__)
#  include <TargetConditionals.h>
#endif
/* VK_RT_METAL: Apple, tracing in Metal through VK_EXT_metal_objects. Elsewhere (and on a Mac
 * with PH_RT_NATIVE=1) the native path (rsx::rt::native): capture only so far. */
#if defined(__APPLE__) && TARGET_OS_OSX
#  define VK_RT_METAL 1
#  include <vulkan/vulkan_metal.h>
extern int   ph_rt_vk_init(void* device);
extern int   ph_rt_vk_buffers(void* cap, u32 cap_verts, void* req, u32 req_cap, void* vis);
extern int   ph_rt_vk_event(void* event);
extern int   ph_rt_vk_queue(void* queue);
#else
#  define VK_RT_METAL 0
#endif
#define VK_RT 1
extern int   ph_rt_vk_init_native(void);
extern int   ph_rt_vk_buffers_native(const float* cap, u32 cap_verts, void* req, u32 req_cap, u32* vis, uint64_t vis_bytes);
/* Native step (c), rsx::rt::rq: the device with ray query where it has it, and the trace on the GPU. */
extern VkResult ph_rt_vk_rq_create_device(void* gipa, void* instance, VkPhysicalDevice pd, const VkDeviceCreateInfo* ci,
                                          const VkAllocationCallbacks* al, VkDevice* out, PFN_vkCreateDevice create);
extern int   ph_rt_vk_rq_init(void* gipa, void* instance, void* phys, void* device);
extern int   ph_rt_vk_buffers_rq(uint64_t cap, uint64_t req, u32 req_cap, uint64_t vis, uint64_t vis_bytes);
extern int   ph_rt_vk_native_gpu(void);
extern int   ph_rt_vk_trace_cmd(void* cmd);
extern void  ph_rt_vk_clear(uint64_t off, uint64_t len);
extern int   ph_rt_vk_trace(uint64_t wait, uint64_t signal);
extern void  ph_rt_vk_lost(void);
extern int   ph_rt_capture(u32 vertex_count, const u32* indices, u32 index_count, int strip, u32 depth, u32 tex, int may_skip, u32* out);
extern void  ph_rt_end_frame(void);
extern int   ph_rt_enabled(void);
extern float ph_rt_scale(void);
extern u32 ph_rt_xform_slot(void);
extern int   ph_rt_patch_vs(const char* hlsl, char* out, u32 out_size);
extern u32   ph_rt_patch_vs_growth(void);
extern uint64_t ph_rt_gi_init(void* gipa, void* instance, void* phys, void* device, u32 w, u32 h,
                              int (*compile)(const char*, int, u32*, u32, u32*, char*, u32));
extern int   ph_rt_gi_prepare(void* cmd);
extern void  ph_rt_gi_denoise(void* cmd);
/* The push constants, as rsx::rt::hlsl::PUSH declares them. */
typedef struct { float vp[4]; int32_t base; u32 on; float scale; u32 pad; u32 mode, bit, width, cap, height, list; } vk_rt_push;
#define VK_RT_CAP_VERTS (4u << 20)   /* 48 MB: a frame's scene vertices */
static struct {
    int ok;                          /* ray tracing runs: Metal (MoltenVK gave a device that ray traces) or native, and set 1 exists */
    int native;                      /* the native path (rsx::rt::native), not Metal */
#if VK_RT_METAL
    PFN_vkExportMetalObjectsEXT exp;
#endif
    VkDescriptorSetLayout set_layout;
    VkDescriptorPool pool;
    VkDescriptorSet set;
    vk_buffer cap, req, vis;
    u32 cap_verts, req_cap, vis_px;
    u32 list_px;                     /* PH_RT_LATE: light-list entries a half holds (rsx::rt::list) */
    uint64_t tl_val;                 /* the timeline semaphore's last value asked for */
    u32 late_k, late_half;           /* PH_RT_LATE: tracing draws this frame; the half they file into */
    vk_buffer gi_dummy;              /* binding 3 while GI is off: too small for the light shaders' stores */
    VkBuffer gi_buf;                 /* PH_RT_GI: rt-vk's depth input, binding 3 */
    u32 gi_w, gi_h;                  /* the target size GI started at (0: not tried) */
    u32 gi_want_w, gi_want_h;        /* a larger one seen this frame: GI restarts at it at the frame boundary */
    u32 vis_want;                    /* pixels of a larger target seen this frame: set 1 grows at the frame boundary */
} s_rt;
/* PH_RT_LATE=1: one trace a frame, at the present, for every light draw's rays; each light
 * draw reads the frame before's results for its place in the frame's order (up to 32 draws),
 * so shadows trail the picture by a frame. The visibility buffer holds two halves of three
 * words a pixel (lit bits, filed bits, depth), each followed by its light-list page
 * (rsx::rt::list: 32 light slots a filing pixel for passes that shade many lights): one half
 * filed into this frame, one read. */
static int vk_rt_late(void)
{
    static int late = -1;
    if (late < 0) { const char* e = getenv("PH_RT_LATE"); late = e && (*e == '1' || *e == '2') ? *e - '0' : 0; }
    return late != 0;
}
/* PH_RT_LATE=2: as 1, but a draw's bit follows its pixel program and its place among that
 * program's draws (ph_rt_late_bit), not its place in the frame's order, so a light draw added,
 * dropped or moved doesn't make the others read each other's shadows for a frame. */
static int vk_rt_late_keyed(void)
{
    static int keyed = -1;
    if (keyed < 0) { const char* e = getenv("PH_RT_LATE"); keyed = e && *e == '2'; }
    return keyed;
}
extern u32  ph_rt_late_bit(uint64_t fs);
extern u32  ph_rt_ps_class(const char* ps);   /* 0 none, 1 files rays, 2 the GI exchange or reads visibility only */
extern u32  ph_rt_list_px(u32 vis_px, u32 step);
/* PH_RT_STEP: a ray every this many pixels each way (1..8; 2, half resolution, by default). */
static u32 vk_rt_step(void)
{
    static int step = -1;
    if (step < 0) { const char* e = getenv("PH_RT_STEP"); step = e ? atoi(e) : 2; if (step < 1 || step > 8) step = 2; }
    return (u32)step;
}
/* PH_RT_LATE: words in one half of the visibility buffer, its draw page (three words a pixel)
 * then its light-list page (three words a filing pixel, rsx::rt::list). */
static u32 vk_rt_half(void) { return (s_rt.vis_px + s_rt.list_px) * 3u; }
extern void ph_rt_late_end(void);
extern void ph_rt_lights(u32 traced, u32 untraced);
static u32 s_rt_lights[2];          /* this frame's light draws: traced, untraced (PH_RT_LOG's window) */
extern void ph_rt_late_reset(void);
static vk_rt_push s_rt_pc;
static int s_rt_push;                /* the next batched draw binds set 1 and pushes s_rt_pc */
static VkPipeline s_rt_plain_pipe;   /* the next draw needs no capture: its pipeline with the game's own vertex program */

#if VK_RT
#if VK_RT_METAL
static void* vk_rt_export(VkDeviceMemory mem)
{
    VkExportMetalBufferInfoEXT bi = { .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_BUFFER_INFO_EXT, .memory = mem };
    VkExportMetalObjectsInfoEXT oi = { .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT, .pNext = &bi };
    s_rt.exp(s_vk.device, &oi);
    return (void*)bi.mtlBuffer;
}
#endif

/* (Re)makes the three buffers at these sizes, after the GPU has finished with
 * the old ones, and points set 1 and Rust at them. 0 when done. */
static int vk_rt_buffers(u32 cap_verts, u32 req_cap, u32 vis_px)
{
    if (s_bt.ready) vk_bt_submit(1, VK_NULL_HANDLE, VK_NULL_HANDLE);
    vk_destroy_buffer(&s_rt.cap); vk_destroy_buffer(&s_rt.req); vk_destroy_buffer(&s_rt.vis);
    s_rt.cap_verts = s_rt.req_cap = s_rt.vis_px = s_rt.list_px = 0;
    /* Visibility: with PH_RT_LATE two halves, each three words a pixel and then the light-list
     * page (vk_rt_half), else two words a pixel. The placeholders made at startup (cap_verts
     * below the real size) take the late layout with no list page and without reading either
     * switch: vk_rt_late and vk_rt_step cache their first answers, and a game sets PH_RT_LATE
     * and PH_RT_STEP at its first frame end, after the device (and these placeholders) exist. */
    const int placeholder = cap_verts < VK_RT_CAP_VERTS;
    const int late_layout = placeholder || vk_rt_late();
    const u32 list_px = (!placeholder && late_layout) ? ph_rt_list_px(vis_px, vk_rt_step()) : 0u;
    const VkDeviceSize vis_bytes = late_layout ? (VkDeviceSize)(vis_px + list_px) * 24u : (VkDeviceSize)vis_px * 8u;
    /* Native: the GPU tracer copies the capture and zeroes the count and the cleared range. */
    const VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        (s_rt.native ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT : 0);
    if (vk_create_host_buffer(&s_rt.cap, (VkDeviceSize)cap_verts * 12u, u) ||
        vk_create_host_buffer(&s_rt.req, 16u + (VkDeviceSize)req_cap * 32u, u) ||
        vk_create_host_buffer(&s_rt.vis, vis_bytes, u) ||
        !s_rt.req.coherent) {
        VK_LOG("ray-traced shadows: no memory for %u vertices and %u pixels%c", cap_verts, vis_px, 10);
        return -1;
    }
    memset(s_rt.req.ptr, 0, 16);
    if (s_rt.vis.ptr) memset(s_rt.vis.ptr, 0, (size_t)vis_bytes);
    s_rt.late_k = s_rt.late_half = 0;
    if (vk_rt_late_keyed()) ph_rt_late_reset();
    int took;
#if VK_RT_METAL
    if (!s_rt.native) {
        void* c = vk_rt_export(s_rt.cap.mem);
        void* r = vk_rt_export(s_rt.req.mem);
        void* v = vk_rt_export(s_rt.vis.mem);
        took = c && r && v && ph_rt_vk_buffers(c, cap_verts, r, req_cap, v);
    } else
#endif
    {   /* native: Rust reads and writes them on the CPU (traced there), so mapped and coherent */
        const int mapped = s_rt.cap.ptr && s_rt.req.ptr && s_rt.vis.ptr && s_rt.cap.coherent && s_rt.req.coherent && s_rt.vis.coherent;
        took = ph_rt_vk_buffers_native(mapped ? (const float*)s_rt.cap.ptr : NULL, cap_verts,
                                       mapped ? s_rt.req.ptr : NULL, req_cap, mapped ? (u32*)s_rt.vis.ptr : NULL,
                                       (uint64_t)vis_bytes);
        if (took && ph_rt_vk_native_gpu())
            took = ph_rt_vk_buffers_rq((uint64_t)s_rt.cap.buf, (uint64_t)s_rt.req.buf, req_cap, (uint64_t)s_rt.vis.buf,
                                       (uint64_t)vis_bytes);
    }
    if (!took) {
        VK_LOG("ray-traced shadows: the buffers are not available to Rust%c", 10);
        return -1;
    }
    if (!s_rt.gi_dummy.buf) { if (vk_create_host_buffer(&s_rt.gi_dummy, 16u, u)) return -1; if (s_rt.gi_dummy.ptr) memset(s_rt.gi_dummy.ptr, 0, 16); }
    VkDescriptorBufferInfo bi[4] = { { s_rt.cap.buf, 0, VK_WHOLE_SIZE }, { s_rt.req.buf, 0, VK_WHOLE_SIZE },
                                     { s_rt.vis.buf, 0, VK_WHOLE_SIZE },
                                     { s_rt.gi_buf ? s_rt.gi_buf : s_rt.gi_dummy.buf, 0, VK_WHOLE_SIZE } };
    VkWriteDescriptorSet w[4];
    for (u32 i = 0; i < 4; i++)
        w[i] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s_rt.set,
                                       .dstBinding = i, .descriptorCount = 1,
                                       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i] };
    pvkUpdateDescriptorSets(s_vk.device, 4, w, 0, NULL);
    s_rt.cap_verts = cap_verts; s_rt.req_cap = req_cap; s_rt.vis_px = vis_px; s_rt.list_px = list_px;
    return 0;
}

#if VK_RT_METAL
/* vkCreateDevice while ray tracing is wanted: with timeline semaphores too
 * (VK_KHR_timeline_semaphore), as the device's own create left as it was;
 * without them when that is refused. */
static PFN_vkCreateDevice s_rt_create;
static int s_rt_tl;
static VKAPI_ATTR VkResult VKAPI_CALL vk_rt_create_device(VkPhysicalDevice pd, const VkDeviceCreateInfo* ci,
                                                         const VkAllocationCallbacks* al, VkDevice* out)
{
    const char* ex[16];
    u32 n = ci->enabledExtensionCount;
    s_rt_tl = 0;
    if (n < 16 && vk_has_device_extension(pd, "VK_KHR_timeline_semaphore")) {
        for (u32 i = 0; i < n; i++) ex[i] = ci->ppEnabledExtensionNames[i];
        ex[n++] = "VK_KHR_timeline_semaphore";
        VkPhysicalDeviceTimelineSemaphoreFeaturesKHR tf = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES_KHR,
            .pNext = (void*)ci->pNext, .timelineSemaphore = VK_TRUE };
        VkDeviceCreateInfo c2 = *ci;
        c2.pNext = &tf; c2.enabledExtensionCount = n; c2.ppEnabledExtensionNames = ex;
        if (s_rt_create(pd, &c2, al, out) == VK_SUCCESS) { s_rt_tl = 1; return VK_SUCCESS; }
    }
    return s_rt_create(pd, ci, al, out);
}

/* The timeline semaphore and its MTLSharedEvent to Rust: traces then keep their
 * order on the GPU. Without it the backend waits for the GPU before each trace. */
static void vk_rt_init_event(void)
{
    PFN_vkCreateSemaphore cs = pvkCreateSemaphore;
    if (!s_rt_tl || !cs) return;
    VkSemaphoreTypeCreateInfoKHR ti = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO_KHR,
                                        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE_KHR, .initialValue = 0 };
    VkSemaphoreCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &ti };
    VkSemaphore sem = VK_NULL_HANDLE;
    if (cs(s_vk.device, &ci, NULL, &sem) != VK_SUCCESS) return;
    VkExportMetalSharedEventInfoEXT ei = { .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_SHARED_EVENT_INFO_EXT,
                                           .semaphore = sem };
    VkExportMetalObjectsInfoEXT oi = { .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT, .pNext = &ei };
    s_rt.exp(s_vk.device, &oi);
    if (ei.mtlSharedEvent && ph_rt_vk_event((void*)ei.mtlSharedEvent)) { s_rt_tl_sem = sem; s_rt.tl_val = 0; }
    /* The queue's own MTLCommandQueue: the traces go behind its work (PH_RT_OWN_QUEUE=1: Rust's own). */
    { const char* e = getenv("PH_RT_OWN_QUEUE");
      VkExportMetalCommandQueueInfoEXT qi = { .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_COMMAND_QUEUE_INFO_EXT, .queue = s_vk.queue };
      VkExportMetalObjectsInfoEXT qo = { .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT, .pNext = &qi };
      if (s_rt_tl_sem && !(e && *e == '1')) { s_rt.exp(s_vk.device, &qo); if (qi.mtlCommandQueue) ph_rt_vk_queue((void*)qi.mtlCommandQueue); } }
    if (!s_rt_tl_sem) pvkDestroySemaphore(s_vk.device, sem, NULL);
    VK_LOG("ray-traced shadows: %s%c", s_rt_tl_sem ? "ordered on the GPU (timeline semaphore as MTLSharedEvent)"
                                                 : "the CPU waits for the GPU before each trace", 10);
}

/* After the device: its MTLDevice to Rust. */
static void vk_rt_init_device(void)
{
    if (s_rt_create) { pvkCreateDevice = s_rt_create; s_rt_create = NULL; }
    s_rt.exp = (PFN_vkExportMetalObjectsEXT)pvkGetDeviceProcAddr(s_vk.device, "vkExportMetalObjectsEXT");
    if (!s_rt.exp) return;
    VkExportMetalDeviceInfoEXT di = { .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_DEVICE_INFO_EXT };
    VkExportMetalObjectsInfoEXT oi = { .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT, .pNext = &di };
    s_rt.exp(s_vk.device, &oi);
    s_rt.ok = di.mtlDevice && ph_rt_vk_init((void*)di.mtlDevice);
    VK_LOG("ray-traced shadows: %s%c", s_rt.ok ? "available (Metal through VK_EXT_metal_objects)"
                                                : "unavailable (the Metal device does not ray trace)", 10);
    if (s_rt.ok) vk_rt_init_event();
}
#endif

/* The native path (no Metal interop): Rust captures the scene draws into the backend's own
 * buffers (rsx::rt::native) and traces them, on the GPU with ray query where the device has it
 * (rsx::rt::rq), else on the CPU. */
static PFN_vkCreateDevice s_rt_rq_create;
static int s_rt_rq_api;   /* the instance asked for Vulkan 1.2 or later (ray query needs it) */
static VKAPI_ATTR VkResult VKAPI_CALL vk_rt_rq_create_device(VkPhysicalDevice pd, const VkDeviceCreateInfo* ci,
                                                            const VkAllocationCallbacks* al, VkDevice* out)
{
    return ph_rt_vk_rq_create_device((void*)pvkGetInstanceProcAddr, (void*)s_vk.instance, pd, ci, al, out, s_rt_rq_create);
}
static void vk_rt_init_native(void)
{
    s_rt.native = 1;
    s_rt.ok = ph_rt_vk_init_native();
    const int gpu = s_rt.ok && ph_rt_vk_rq_init((void*)pvkGetInstanceProcAddr, (void*)s_vk.instance,
                                                (void*)s_vk.phys, (void*)s_vk.device);
    VK_LOG("ray-traced shadows: %s%c", !s_rt.ok ? "native Vulkan unavailable"
                                     : gpu ? "native Vulkan, traced on the GPU (ray query)"
                                           : "native Vulkan, traced on the CPU", 10);
}
/* PH_RT_NATIVE=1: the native path, also on a Mac (off by default while it only captures). */
/* PH_RT_NATIVE: on a Mac 1 asks for the native path over the Metal interop; elsewhere (no
 * Metal) it is the only path and on unless 0. */
static int vk_rt_native_wanted(void)
{
    const char* e = getenv("PH_RT_NATIVE");
#ifdef __APPLE__
    return e && *e == '1';
#else
    return !(e && *e == '0');
#endif
}

/* With the guest programs' layout: set 1 and small buffers. 0 = not available. */
static int vk_rt_init_set(void)
{
    if (s_rt.ok && !s_bt.ready) { ph_rt_vk_lost(); s_rt.ok = 0; }   /* PS3RECOMP_VK_SYNC: no batches to draw twice in */
    if (!s_rt.ok) return 0;
    const VkShaderStageFlags both = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutBinding b[4];
    for (u32 i = 0; i < 4; i++) b[i] = (VkDescriptorSetLayoutBinding){ i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, both, NULL };
    VkDescriptorSetLayoutCreateInfo lci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                            .bindingCount = 4, .pBindings = b };
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 };
    VkDescriptorPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                       .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps };
    if (pvkCreateDescriptorSetLayout(s_vk.device, &lci, NULL, &s_rt.set_layout) != VK_SUCCESS ||
        pvkCreateDescriptorPool(s_vk.device, &pci, NULL, &s_rt.pool) != VK_SUCCESS) { ph_rt_vk_lost(); return s_rt.ok = 0; }
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                        .descriptorPool = s_rt.pool, .descriptorSetCount = 1,
                                        .pSetLayouts = &s_rt.set_layout };
    if (pvkAllocateDescriptorSets(s_vk.device, &dai, &s_rt.set) != VK_SUCCESS || vk_rt_buffers(64, 64, 64)) {
        ph_rt_vk_lost();
        return s_rt.ok = 0;
    }
    return 1;
}

/* Before a draw with a ray tracing pipeline into a w x h target: the buffers
 * at full size (a wait for the GPU the first time and when the target grows).
 * 0 when they are. */
/* PH_RT_GI=1 (with PH_RT_LATE=1): ray-traced diffuse GI at quarter resolution, Perihelion
 * rsx/rt/gi.rs: rt-vk's passes in this backend's command buffers, their rays in Metal beside
 * the shadows'. The light shaders store each fourth pixel's view depth into binding 3. */
static int vk_rt_gi_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("PH_RT_GI"); on = e && *e == '1' && vk_rt_late(); }
    return on;
}

/* At the largest tracing target's size seen (the scene's, not a smaller offscreen target that
 * happens to trace first): GI's passes, and binding 3 to its exchange. vk_rt_ensure only notes
 * a larger size mid-frame, since the frame's open command buffer may already bind set 1 and the
 * old exchange; the present starts GI here, at the frame boundary, with no recording open and
 * the device idle, from the one thread that submits (the Metal rays are ordered before the
 * Vulkan work that waited for them). This frame keeps the old grid; the next has the new one. */
static void vk_rt_gi_start(u32 w, u32 h)
{
    s_rt.gi_w = w; s_rt.gi_h = h;
    if (s_bt.recording) vk_bt_submit(1, VK_NULL_HANDLE, VK_NULL_HANDLE);
    pvkDeviceWaitIdle(s_vk.device);
    const uint64_t b = ph_rt_gi_init((void*)pvkGetInstanceProcAddr, (void*)s_vk.instance, (void*)s_vk.phys,
                                     (void*)s_vk.device, w, h, rsx_hlsl_to_spirv);
    VK_LOG("ray-traced GI: %s%c", b ? "on (quarter resolution)" : "unavailable", 10);
    if (!b) return;
    s_rt.gi_buf = (VkBuffer)(uintptr_t)b;
    VkDescriptorBufferInfo bi = { s_rt.gi_buf, 0, VK_WHOLE_SIZE };
    VkWriteDescriptorSet wr = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s_rt.set, .dstBinding = 3,
                                .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi };
    pvkUpdateDescriptorSets(s_vk.device, 1, &wr, 0, NULL);
}

static int vk_rt_ensure(u32 w, u32 h)
{
    const u32 px = w * h;
    const uint64_t gi_had = (uint64_t)s_rt.gi_w * s_rt.gi_h, gi_next = (uint64_t)s_rt.gi_want_w * s_rt.gi_want_h;
    if ((uint64_t)w * h > (gi_had > gi_next ? gi_had : gi_next) && s_rt.cap_verts >= VK_RT_CAP_VERTS && vk_rt_gi_on()) {
        s_rt.gi_want_w = w; s_rt.gi_want_h = h;   /* vk_rt_gi_start at the frame boundary */
    }
    if (s_rt.cap_verts >= VK_RT_CAP_VERTS && s_rt.vis_px >= px) return 0;
    /* Too small: this draw keeps the raster shadows, and set 1 grows between frames
     * (vk_rt_grow). Growing here replaced buffers earlier draws of the frame had bound, and
     * restarted the late draw count mid-frame, so later draws filed under earlier ones' bits. */
    if (px > s_rt.vis_want) s_rt.vis_want = px;
    return -1;
}

/* At the frame boundary (vk_eng_present): set 1 at the largest target the frame wanted. */
static void vk_rt_grow(void)
{
    if (!s_rt.vis_want) return;
    const u32 want = s_rt.vis_want > s_rt.vis_px ? s_rt.vis_want : s_rt.vis_px;
    s_rt.vis_want = 0;
    if (!vk_rt_buffers(VK_RT_CAP_VERTS, want, want)) return;
    if (vk_rt_buffers(64, 64, 64)) s_rt.ok = 0;   /* set 1 must stay valid for the pipelines that use it */
}
#endif

static int vk_guest_init(void)
{
    if (!rsx_vulkan_backend_guest_programs()) return 0;
    s_g.hlsl = (char*)malloc(VK_HLSL_BYTES);
    s_g.spv  = (u32*)malloc(VK_SPV_WORDS * sizeof(u32));
    if (!s_g.hlsl || !s_g.spv) { VK_LOG("guest programs: out of memory\n"); return -1; }

    VkPhysicalDeviceProperties p;
    pvkGetPhysicalDeviceProperties(s_vk.phys, &p);
    s_g.max_ubo_range = p.limits.maxUniformBufferRange;
    /* Velocity twins read both constant blocks through one range (vk_eng_draw_batched). */
    s_vel.ok = s_g.max_ubo_range >= (512u + 2u) * 16u + 512u * 16u;
    VkDeviceSize align = p.limits.minUniformBufferOffsetAlignment;
    if (align == 0) align = 256;
    s_g.ps_off = (VK_VPCONST_BYTES + align - 1u) / align * align;
    if (VK_VPCONST_BYTES > s_g.max_ubo_range) {
        VK_LOG("guest programs: maxUniformBufferRange %llu < VPConst\n",
               (unsigned long long)s_g.max_ubo_range);
        return -1;
    }

    const VkShaderStageFlags both = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutBinding b[17] = {
        /* Dynamic: where the two constant blocks sit is a bind-time offset, so
         * a descriptor set depends only on the textures and samplers and the
         * batched path can reuse one across draws (vk_eng_set_for). */
        { RSX_SPIRV_VPCONST_BINDING, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, both, NULL },
        { RSX_SPIRV_PSCONST_BINDING, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, both, NULL },
        { RSX_SPIRV_TEXTURE_BINDING, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, RSX_MAX_TEXTURES,
          VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { RSX_SPIRV_SAMPLER_BINDING, VK_DESCRIPTOR_TYPE_SAMPLER, RSX_MAX_TEXTURES,
          VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { VK_FX_DEPTH_BINDING, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { VK_FX_COLOR_BINDING, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { VK_FX_KEPT_BINDING, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { VK_FX_KEPT2_BINDING, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { VK_FX_LIGHT_BINDING, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { VK_VEL_BINDING, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { VK_FX_HISTORY_BINDING, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { VK_FX_HISTORY_OUT_BINDING, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { VK_FX_HDR_GAIN_BINDING, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { VK_MAT_BINDING + 0u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { VK_MAT_BINDING + 1u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { VK_MAT_BINDING + 2u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        /* TextureCube rsx_texcube[16] : register(t48) -- the fragment
         * decompiler's cube array style (rsx_fp_cube_array_style). Last, so a device
         * without cube arrays can leave it off the end. */
        { VK_CUBE_BINDING, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, RSX_MAX_TEXTURES,
          VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
    };
    VkDescriptorSetLayoutCreateInfo lci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 17, .pBindings = b };
    VK_CHECK(pvkCreateDescriptorSetLayout(s_vk.device, &lci, NULL, &s_g.set_layout),
             "vkCreateDescriptorSetLayout(guest)");
    VkDescriptorPoolSize ps[5] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2 },
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2u * RSX_MAX_TEXTURES + 8u },
        { VK_DESCRIPTOR_TYPE_SAMPLER, RSX_MAX_TEXTURES },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 },   /* flash lights, velocity */
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 },    /* the history store, HDR highlights */
    };
    VkDescriptorPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                       .maxSets = 1, .poolSizeCount = 5, .pPoolSizes = ps };
    VK_CHECK(pvkCreateDescriptorPool(s_vk.device, &pci, NULL, &s_g.pool),
             "vkCreateDescriptorPool(guest)");
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                        .descriptorPool = s_g.pool, .descriptorSetCount = 1,
                                        .pSetLayouts = &s_g.set_layout };
    VK_CHECK(pvkAllocateDescriptorSets(s_vk.device, &dai, &s_g.set), "vkAllocateDescriptorSets(guest)");
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                        .setLayoutCount = 1, .pSetLayouts = &s_g.set_layout };
#if VK_RT
    /* Ray-traced shadows: set 1 and the push constants (vk_rt_push). */
    VkDescriptorSetLayout sets2[2];
    VkPushConstantRange rt_pcr = { both, 0, (u32)sizeof(vk_rt_push) };
    if (vk_rt_init_set()) {
        sets2[0] = s_g.set_layout; sets2[1] = s_rt.set_layout;
        plci.setLayoutCount = 2; plci.pSetLayouts = sets2;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &rt_pcr;
    }
#endif
    VK_CHECK(pvkCreatePipelineLayout(s_vk.device, &plci, NULL, &s_g.pipe_layout),
             "vkCreatePipelineLayout(guest)");
    if (vk_create_host_buffer(&s_g.ubo,
                              s_g.ps_off + (RSX_FP_MAX_INLINE_CONSTANTS + 1u) * 16u,
                              VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) || !s_g.ubo.coherent) {
        VK_LOG("guest programs: no host-coherent uniform memory\n");
        return -1;
    }
    if (vk_make_dummy_cube()) { VK_LOG("guest programs: cannot create the dummy cube\n"); return -1; }
    {   /* The pipeline cache's key: this build and the layout every engine pipeline uses. */
        u32 w[17 * 4 + 4], k = 0;
        const u32 nb = lci.bindingCount < 17u ? lci.bindingCount : 17u;   /* the bindings the layout has */
        w[k++] = nb;
        for (u32 i = 0; i < nb; i++) {
            w[k++] = b[i].binding; w[k++] = (u32)b[i].descriptorType;
            w[k++] = b[i].descriptorCount; w[k++] = (u32)b[i].stageFlags;
        }
        w[k++] = plci.setLayoutCount; w[k++] = plci.pushConstantRangeCount;
        w[k++] = plci.pushConstantRangeCount ? plci.pPushConstantRanges[0].size : 0u;
        s_g.pcache_key = rsx_pcache_key(w, k);
    }
    { extern int rsx_fp_cube_array_style; rsx_fp_cube_array_style = 1; }
    vk_pcache_init();
    s_g.on = 1;
    VK_LOG("guest programs: on (HLSL -> SPIR-V through glslang)\n");
    return 0;
}

static void vk_guest_shutdown(void)
{
    vk_plist_close();                    /* stops the pre-warm: it uses the layout below */
    vk_prog_close();
    if (s_vk.device && s_rt.set_layout) {
        vk_destroy_buffer(&s_rt.cap); vk_destroy_buffer(&s_rt.req); vk_destroy_buffer(&s_rt.vis);
        if (s_rt.pool) pvkDestroyDescriptorPool(s_vk.device, s_rt.pool, NULL);
        pvkDestroyDescriptorSetLayout(s_vk.device, s_rt.set_layout, NULL);
        s_rt.pool = VK_NULL_HANDLE; s_rt.set_layout = VK_NULL_HANDLE; s_rt.ok = 0;
    }
    if (s_vk.device && s_rt_tl_sem) {
        pvkDestroySemaphore(s_vk.device, s_rt_tl_sem, NULL);
        s_rt_tl_sem = VK_NULL_HANDLE; s_rt_tl_sig = s_rt_tl_wait = 0;
    }
    if (s_vk.device) {
        for (u32 i = 0; i < s_g.pipe_count; i++)
            if (s_g.pipes[i].pipe) pvkDestroyPipeline(s_vk.device, s_g.pipes[i].pipe, NULL);
        for (u32 i = 0; i < s_g.vp_count; i++)
            if (s_g.vp[i].mod) pvkDestroyShaderModule(s_vk.device, s_g.vp[i].mod, NULL);
        for (u32 i = 0; i < s_g.fp_count; i++)
            if (s_g.fp[i].mod) pvkDestroyShaderModule(s_vk.device, s_g.fp[i].mod, NULL);
        if (s_g.pipe_layout) pvkDestroyPipelineLayout(s_vk.device, s_g.pipe_layout, NULL);
        if (s_g.pool)        pvkDestroyDescriptorPool(s_vk.device, s_g.pool, NULL);
        if (s_g.set_layout)  pvkDestroyDescriptorSetLayout(s_vk.device, s_g.set_layout, NULL);
        vk_destroy_buffer(&s_g.ubo);
        vk_destroy_buffer(&s_g.vertices);
    }
    free(s_g.hlsl);
    free(s_g.spv);
    free(s_g.cpu);
    memset(&s_g, 0, sizeof s_g);
}

static int vk_ensure_buffer(vk_buffer* b, VkDeviceSize bytes, VkBufferUsageFlags usage)
{
    if (b->buf && b->size >= bytes) return 0;
    VkDeviceSize size = b->size ? b->size : 64 * 1024;
    while (size < bytes) size *= 2;
    vk_destroy_buffer(b);                 /* idle: every submission is waited on */
    if (vk_create_host_buffer(b, size, usage)) return -1;
    if (!b->coherent) { VK_LOG("vertex memory is not host-coherent\n"); return -1; }
    return 0;
}


/* Returns 1 when the draw went through the guest programs (or had nothing to
 * draw), 0 when the caller must use the fixed-function path instead. */
static int vk_guest_draw(const rsx_state* st, u32 prim, u32 first, u32 count)
{
    if (!s_g.on) return 0;
    if (vk_cube_mask(st) || vk_vtex_mask(st)) {
        if (!(s_g.warned & 1u)) {
            VK_LOG("guest programs: cube maps and vertex textures are not supported "
                   "yet; those draws use the fixed-function path\n");
            s_g.warned |= 1u;
        }
        return 0;
    }
    const int vs = vk_vp_slot(st);
    if (vs < 0) return 0;
    const u8* fp_uc = NULL;
    const int fs = vk_fp_slot(st, &fp_uc);
    if (fs < 0) return 0;
    /* The constant count must be what the program was compiled against. */
    if (rsx_fp_collect_constants(fp_uc, VK_FP_MAX_BYTES, &s_g.consts) < 0 ||
        s_g.consts.count != s_g.fp[fs].nconst)
        return 0;
    const u32 nslots = s_g.consts.count ? s_g.consts.count : 1u;
    const u32 fp_len = (nslots + 1u) * 16u;
    if (fp_len > s_g.max_ubo_range) return 0;

    const int ztest  = st->depth_test_enable ? 1 : 0;
    const int zwrite = ztest && st->depth_mask;
    VkPipeline pipe = vk_guest_pipeline(vs, fs, ztest, zwrite, vk_compare_slot(st->depth_func));
    if (!pipe) return 0;

    s_g.cpu_count = 0;
    vk_expand(st, prim, first, count, vk_guest_tri);
    if (!s_g.cpu_count) return 1;
    const VkDeviceSize bytes = (VkDeviceSize)s_g.cpu_count * VK_GUEST_FLOATS * sizeof(float);
    if (vk_ensure_buffer(&s_g.vertices, bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) return 0;
    memcpy(s_g.vertices.ptr, s_g.cpu, (size_t)bytes);

    /* VPConst: the 512 transform constants, then the viewport epilogue as the
     * Metal and D3D12 backends write it -- x/y identity, and z remapped from
     * GL clip space to [0, 1] when the guest programmed a z scale. */
    u8* vpc = (u8*)s_g.ubo.ptr;
    memcpy(vpc, st->vertex_constants, RSX_MAX_VERTEX_CONSTANTS * 16u);
    float* vpx = (float*)(vpc + RSX_MAX_VERTEX_CONSTANTS * 16u);
    vpx[0] = vpx[1] = vpx[3] = 1.0f;
    vpx[4] = vpx[5] = vpx[7] = 0.0f;
    if (st->viewport_scale[2] != 0.0f) { vpx[2] = st->viewport_scale[2]; vpx[6] = st->viewport_offset[2]; }
    else                                { vpx[2] = 1.0f;                  vpx[6] = 0.0f; }
    /* PSConstants: inline constants as host-order bit patterns, then fp_alpha. */
    u8* fpc = (u8*)s_g.ubo.ptr + s_g.ps_off;
    memset(fpc, 0, fp_len);
    if (s_g.consts.count) memcpy(fpc, s_g.consts.values, s_g.consts.count * 16u);
    float* alpha = (float*)(fpc + nslots * 16u);
    alpha[0] = rsx_fp_alpha_ref(st->alpha_ref, st->surface_format & 0x1Fu);
    alpha[2] = rsx_fp_alpha_scale(st->surface_format & 0x1Fu);
    { extern float g_rsx_res_scale_x, g_rsx_res_scale_y;   /* WPOS in guest pixels (rsx_fp_decompiler input_expr) */
      alpha[1] = 1.0f / g_rsx_res_scale_x; alpha[3] = 1.0f / g_rsx_res_scale_y; }

    /* Descriptors: rewritten per draw, which is safe because every submission
     * is waited on before the next one is recorded. */
    VkDescriptorBufferInfo bi[2] = {
        { s_g.ubo.buf, 0, VK_VPCONST_BYTES },
        { s_g.ubo.buf, s_g.ps_off, fp_len },
    };
    VkDescriptorImageInfo ii[RSX_MAX_TEXTURES], si[RSX_MAX_TEXTURES];
    for (u32 u = 0; u < RSX_MAX_TEXTURES; u++) {
        ii[u] = (VkDescriptorImageInfo){ VK_NULL_HANDLE,
                                         s_vk.tex_ready[u] ? s_vk.tex[u].view : s_vk.dummy.view,
                                         VK_IMAGE_LAYOUT_GENERAL };
        si[u] = (VkDescriptorImageInfo){ s_vk.tex_sampler[u] ? s_vk.tex_sampler[u] : s_vk.sampler,
                                         VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED };
    }
    VkWriteDescriptorSet w[4] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s_g.set,
          .dstBinding = RSX_SPIRV_VPCONST_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &bi[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s_g.set,
          .dstBinding = RSX_SPIRV_PSCONST_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &bi[1] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s_g.set,
          .dstBinding = RSX_SPIRV_TEXTURE_BINDING, .descriptorCount = RSX_MAX_TEXTURES,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = ii },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s_g.set,
          .dstBinding = RSX_SPIRV_SAMPLER_BINDING, .descriptorCount = RSX_MAX_TEXTURES,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER, .pImageInfo = si },
    };
    pvkUpdateDescriptorSets(s_vk.device, 4, w, 0, NULL);

    if (vk_begin() || vk_main_fb()) return 0;
    vk_barrier_image(s_vk.color.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    vk_barrier_image(s_vk.depth.img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_GENERAL);
    VkRenderPassBeginInfo rbi = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                                  .renderPass = s_vk.render_pass, .framebuffer = s_vk.framebuffer,
                                  .renderArea = { { 0, 0 }, { s_vk.width, s_vk.height } } };
    pvkCmdBeginRenderPass(s_vk.cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    pvkCmdBindPipeline(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    s_vk_foreign_bind = 1;   /* the batched path's cached binds are gone */
    VkViewport vpt = { 0.0f, 0.0f, (float)s_vk.width, (float)s_vk.height, 0.0f, 1.0f };
    VkRect2D sc = { { 0, 0 }, { s_vk.width, s_vk.height } };
    pvkCmdSetViewport(s_vk.cmd, 0, 1, &vpt);
    pvkCmdSetScissor(s_vk.cmd, 0, 1, &sc);
    { static const uint32_t zero_offs[2] = { 0, 0 };
      pvkCmdBindDescriptorSets(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_g.pipe_layout,
                               0, 1, &s_g.set, 2, zero_offs); }
    VkDeviceSize off = 0;
    pvkCmdBindVertexBuffers(s_vk.cmd, 0, 1, &s_g.vertices.buf, &off);
    pvkCmdDraw(s_vk.cmd, (u32)s_g.cpu_count, 1, 0, 0);
    pvkCmdEndRenderPass(s_vk.cmd);
    if (vk_submit_and_wait()) return 0;
    s_g.draws++;
    return 1;
}

static void vk_draw(u32 prim, u32 first, u32 count)
{
    const rsx_state* st = s_vk.state;
    if (!st || !s_vk.device || count < 3) return;
    if (vk_guest_draw(st, prim, first, count)) return;

    s_vk.cpu_count = 0;
    vk_expand(st, prim, first, count, vk_emit_tri);
    if (!s_vk.cpu_count) return;

    const VkDeviceSize bytes = (VkDeviceSize)s_vk.cpu_count * sizeof(vk_vertex);
    if (vk_ensure_vertex_buffer(bytes)) return;
    memcpy(s_vk.vertices.ptr, s_vk.cpu_verts, (size_t)bytes);

    /* Depth writes need the test enabled, as on the hardware and in both
     * reference backends. */
    const int ztest  = st->depth_test_enable ? 1 : 0;
    const int zwrite = ztest && st->depth_mask;
    VkPipeline pipe = vk_get_pipeline(ztest, zwrite, vk_compare_slot(st->depth_func));
    if (!pipe) return;
    const int32_t textured = (s_vk.tex_ready[0] && st->vertex_attribs[8].enabled) ? 1 : 0;

    if (vk_begin() || vk_main_fb()) return;
    vk_barrier_image(s_vk.color.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    vk_barrier_image(s_vk.depth.img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_GENERAL);
    VkRenderPassBeginInfo rbi = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                                  .renderPass = s_vk.render_pass, .framebuffer = s_vk.framebuffer,
                                  .renderArea = { { 0, 0 }, { s_vk.width, s_vk.height } } };
    pvkCmdBeginRenderPass(s_vk.cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    pvkCmdBindPipeline(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    s_vk_foreign_bind = 1;   /* the batched path's cached binds are gone */
    /* Whole target, as the null backend's ndc_to_px maps it. */
    VkViewport vp = { 0.0f, 0.0f, (float)s_vk.width, (float)s_vk.height, 0.0f, 1.0f };
    VkRect2D sc = { { 0, 0 }, { s_vk.width, s_vk.height } };
    pvkCmdSetViewport(s_vk.cmd, 0, 1, &vp);
    pvkCmdSetScissor(s_vk.cmd, 0, 1, &sc);
    pvkCmdBindDescriptorSets(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_vk.pipe_layout,
                             0, 1, &s_vk.desc_set, 0, NULL);
    pvkCmdPushConstants(s_vk.cmd, s_vk.pipe_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                        0, sizeof textured, &textured);
    VkDeviceSize off = 0;
    pvkCmdBindVertexBuffers(s_vk.cmd, 0, 1, &s_vk.vertices.buf, &off);
    pvkCmdDraw(s_vk.cmd, (u32)s_vk.cpu_count, 1, 0, 0);
    pvkCmdEndRenderPass(s_vk.cmd);
    vk_submit_and_wait();
}

static void vk_cb_draw_arrays(void* ud, u32 primitive, u32 first, u32 count)
{
    (void)ud;
    vk_draw(primitive, first, count);
}

static void vk_cb_draw_indexed(void* ud, u32 primitive, u32 offset, u32 count)
{
    /* Not read yet, as in the null backend: the harness geometry is
     * non-indexed. Real titles need this; it lands with the index fetch. */
    (void)ud; (void)primitive; (void)offset; (void)count;
}

/* ---------------------------------------------------------------------------
 * Clear and present
 * -------------------------------------------------------------------------*/
static void vk_cb_clear(void* ud, u32 flags, u32 color, float depth, u8 stencil)
{
    (void)ud; (void)stencil;                       /* no stencil buffer yet */
    s_vk.clear_argb = color;
    /* CLEAR_SURFACE bits: 0x01 depth, 0x02 stencil, 0xF0 the colour channels
     * (all or nothing, as in the null backend). */
    const int do_color = (flags & 0xF0u) != 0;
    const int do_depth = (flags & 0x01u) != 0;
    if (!s_vk.device || (!do_color && !do_depth)) return;

    if (vk_begin()) return;
    if (do_color) {
        VkClearColorValue v;
        v.float32[0] = (float)((color >> 16) & 0xFFu) / 255.0f;   /* R */
        v.float32[1] = (float)((color >>  8) & 0xFFu) / 255.0f;   /* G */
        v.float32[2] = (float)( color        & 0xFFu) / 255.0f;   /* B */
        v.float32[3] = (float)((color >> 24) & 0xFFu) / 255.0f;   /* A */
        VkImageSubresourceRange r = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vk_barrier_image(s_vk.color.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
        pvkCmdClearColorImage(s_vk.cmd, s_vk.color.img, VK_IMAGE_LAYOUT_GENERAL, &v, 1, &r);
    }
    if (do_depth && !vk_main_fb()) {
        VkClearDepthStencilValue d = { depth, 0 };
        VkImageSubresourceRange r = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
        vk_barrier_image(s_vk.depth.img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_GENERAL);
        pvkCmdClearDepthStencilImage(s_vk.cmd, s_vk.depth.img, VK_IMAGE_LAYOUT_GENERAL, &d, 1, &r);
    }
    vk_submit_and_wait();
}

/* ---------------------------------------------------------------------------
 * Optional window: PS3RECOMP_VK_WINDOW=1
 *
 * An SDL2 window with a Vulkan swapchain. Rendering still targets the
 * offscreen image, so readback and every test are unchanged; a present then
 * also blits that image into the next swapchain image. Any failure on this
 * path drops back to headless with a message instead of failing the run.
 * -------------------------------------------------------------------------*/
static int vk_env_on(const char* name)
{
    const char* v = getenv(name);
    return v && v[0] && v[0] != '0';
}

/* Presentation has stopped using these images and semaphores. */
static void vk_pp_forget_direct(void);
static void vk_destroy_swapchain(void)
{
    vk_pp_forget_direct();   /* its views and framebuffers name these images */
    for (u32 i = 0; i < s_vk.sc_count; i++)
        pvkDestroySemaphore(s_vk.device, s_vk.sc_done[i], NULL);
    free(s_vk.sc_done);
    free(s_vk.sc_images);
    s_vk.sc_done = NULL;
    s_vk.sc_images = NULL;
    s_vk.sc_count = 0;
    if (s_vk.swapchain && pvkDestroySwapchainKHR)
        pvkDestroySwapchainKHR(s_vk.device, s_vk.swapchain, NULL);
    s_vk.swapchain = VK_NULL_HANDLE;
}

static SDL_atomic_t s_present_fatal;

/* The WSI fence signal can follow the queue's consumption of the semaphore. */
static int vk_present_wait_acquire(vk_acquire_sync* acquire)
{
    if (!acquire->pending) return 0;
    VkResult r = pvkWaitForFences(s_vk.device, 1, &acquire->done, VK_TRUE, 2000000000ull);
    if (r != VK_SUCCESS) {
        vk_device_lost_report(r);
        VK_LOG("acquisition completion failed (VkResult %d); requesting game process exit\n", (int)r);
        SDL_AtomicSet(&s_present_fatal, 1);
        return -1;
    }
    acquire->pending = 0;
    return 0;
}

static void vk_present_destroy_acquire(vk_acquire_sync* acquire)
{
    if (acquire->semaphore) pvkDestroySemaphore(s_vk.device, acquire->semaphore, NULL);
    if (acquire->done) pvkDestroyFence(s_vk.device, acquire->done, NULL);
    memset(acquire, 0, sizeof *acquire);
}

/* Call after device idle, before retiring the swapchain's acquisition state. */
static int vk_present_drop_acquires(void)
{
    for (u32 i = 0; i < VK_BT_SLOTS; i++)
        if (vk_present_wait_acquire(&s_bt.s[i].acquire)) return -1;
    if (vk_present_wait_acquire(&s_vk.acquire)) return -1;
    for (u32 i = 0; i < VK_BT_SLOTS; i++)
        vk_present_destroy_acquire(&s_bt.s[i].acquire);
    vk_present_destroy_acquire(&s_vk.acquire);
    return 0;
}

static void vk_window_drop(const char* why)
{
    if (why) VK_LOG("window disabled, continuing headless: %s\n", why);
    if (s_vk.device && pvkDeviceWaitIdle) {
        pvkDeviceWaitIdle(s_vk.device);
        if (vk_present_drop_acquires()) return;
        vk_destroy_swapchain();
    }
    if (s_vk.surface && s_vk.instance && pvkDestroySurfaceKHR)
        pvkDestroySurfaceKHR(s_vk.instance, s_vk.surface, NULL);
#ifdef __APPLE__
    if (s_vk.window) SDL_DestroyWindow(s_vk.window);
    if (s_vk.windowed) {
        SDL_Vulkan_UnloadLibrary();
#else
    if (s_vk.window) {
        SDL_DestroyWindow(s_vk.window);
#endif
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
    }
    s_vk.window = NULL;
    s_vk.surface = VK_NULL_HANDLE;
    s_vk.windowed = 0;
}

static void vk_window_open(const char* title)
{
    if (!vk_env_on("PS3RECOMP_VK_WINDOW")) return;
    rsx_host_ui_load_options();       /* also the DPI hint, before video init */
    if (SDL_InitSubSystem(SDL_INIT_VIDEO) != 0) {
        VK_LOG("window disabled, continuing headless: SDL video init failed: %s\n", SDL_GetError());
        return;
    }
#ifdef __APPLE__
    /* SDL and the renderer must use the same Vulkan loader. */
    if (SDL_Vulkan_LoadLibrary(s_vk_apple_loaded_path) != 0) {
        VK_LOG("Vulkan loader failed: %s\n", SDL_GetError());
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
        return;
    }
#endif
    /* Controllers, if cellPadInit has not started them already (it usually
     * has: the game calls it before the window opens -- v79 meant this to be
     * the place, and the owner's 0.8 log showed it is not). Same hints as
     * cellPad.c pad_init_backend, which must precede the first controller
     * opened; Raw Input off there is what makes Xbox pads read on any thread. */
    SDL_SetHint(SDL_HINT_GAMECONTROLLER_USE_BUTTON_LABELS, "0");
    SDL_SetHint(SDL_HINT_JOYSTICK_RAWINPUT, "0");   /* Xbox pads through XInput: cellPad.c pad_init_backend */
    SDL_SetHint(SDL_HINT_AUTO_UPDATE_JOYSTICKS, "0");  /* read by the pad poll only, not this pump: the same */
    SDL_SetHint(SDL_HINT_AUTO_UPDATE_SENSORS, "0");
    if (SDL_InitSubSystem(SDL_INIT_GAMECONTROLLER) != 0)
        VK_LOG("controller init failed here (cellPadInit retries): %s\n", SDL_GetError());
    Uint32 flags = SDL_WINDOW_VULKAN | SDL_WINDOW_SHOWN;
    int win_w = (int)s_vk.width, win_h = (int)s_vk.height;
#ifdef __ANDROID__
    if (vk_env_on("PS3RECOMP_VK_FULLSCREEN")) flags |= SDL_WINDOW_FULLSCREEN_DESKTOP;
#else
    /* Display mode and window size from the settings menu (rsx_host_ui.h). */
    { unsigned uf = 0; rsx_host_ui_initial_window(&win_w, &win_h, &uf); flags |= uf; }
#endif
    s_vk.window = SDL_CreateWindow(title && title[0] ? title : "ps3recomp",
                                   SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                   win_w, win_h, flags);
    s_vk.windowed = 1;          /* so vk_window_drop also shuts SDL video down */
    if (!s_vk.window) {
        char why[256];
        snprintf(why, sizeof why, "SDL_CreateWindow failed: %s", SDL_GetError());
        vk_window_drop(why);
        return;
    }
    /* A game composes no text: SDL starts text input (an IME / Text Services
     * attachment on Windows) for every window; turn it off. */
    SDL_StopTextInput();
    unsigned n = 0;
    if (!SDL_Vulkan_GetInstanceExtensions(s_vk.window, &n, NULL) || n == 0 || n > 16 ||
        !SDL_Vulkan_GetInstanceExtensions(s_vk.window, &n, s_vk.inst_exts)) {
        char why[256];
        snprintf(why, sizeof why, "no Vulkan surface extensions (%s)", SDL_GetError());
        vk_window_drop(why);
        return;
    }
    s_vk.inst_ext_count = n;
    const char* hold = getenv("PS3RECOMP_VK_HOLD");
    s_vk.hold_seconds = hold ? atof(hold) : 0.0;
    VK_LOG("window: SDL video driver '%s', %u surface extension(s)\n",
           SDL_GetCurrentVideoDriver(), n);
}

static VkPresentModeKHR vk_pick_present_mode(int setting);
static int vk_create_swapchain_images(void)
{
    u32 n = 0;
    VK_CHECK(pvkGetSwapchainImagesKHR(s_vk.device, s_vk.swapchain, &n, NULL),
             "vkGetSwapchainImagesKHR");
    if (!n) { VK_LOG("swapchain returned no images\n"); return -1; }
    /* The implementation may supply more than the requested minimum. */
    s_vk.sc_images = calloc(n, sizeof(*s_vk.sc_images));
    s_vk.sc_done = calloc(n, sizeof(*s_vk.sc_done));
    if (!s_vk.sc_images || !s_vk.sc_done) {
        VK_LOG("could not allocate state for %u swapchain images\n", n);
        return -1;
    }
    VK_CHECK(pvkGetSwapchainImagesKHR(s_vk.device, s_vk.swapchain, &n, s_vk.sc_images),
             "vkGetSwapchainImagesKHR");

    VkSemaphoreCreateInfo semi = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    for (u32 i = 0; i < n; i++) {
        VK_CHECK(pvkCreateSemaphore(s_vk.device, &semi, NULL, &s_vk.sc_done[i]),
                 "vkCreateSemaphore");
        s_vk.sc_count++;
    }
    return 0;
}

static VkSurfaceTransformFlagBitsKHR vk_swapchain_geometry(
    const VkSurfaceCapabilitiesKHR* caps, VkExtent2D* extent)
{
    VkExtent2D ext = caps->currentExtent;
    /* Android reports the panel's native orientation: a landscape app on a
     * portrait-native phone gets currentTransform ROTATE_90/270 and a
     * portrait extent. We blit unrotated, so ask for IDENTITY (the
     * compositor rotates) and swap the extent to match. */
    VkSurfaceTransformFlagBitsKHR xform = caps->currentTransform;
    if ((caps->supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) &&
        xform != VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) {
        if (ext.width != 0xFFFFFFFFu &&
            (xform & (VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR |
                      VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR |
                      VK_SURFACE_TRANSFORM_HORIZONTAL_MIRROR_ROTATE_90_BIT_KHR |
                      VK_SURFACE_TRANSFORM_HORIZONTAL_MIRROR_ROTATE_270_BIT_KHR))) {
            u32 t = ext.width; ext.width = ext.height; ext.height = t;
        }
        xform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    }
    if (ext.width == 0xFFFFFFFFu) {
        int w = 0, hh = 0;
        SDL_Vulkan_GetDrawableSize(s_vk.window, &w, &hh);
        ext.width = (u32)w; ext.height = (u32)hh;
        if (ext.width  < caps->minImageExtent.width)  ext.width  = caps->minImageExtent.width;
        if (ext.height < caps->minImageExtent.height) ext.height = caps->minImageExtent.height;
        if (ext.width  > caps->maxImageExtent.width)  ext.width  = caps->maxImageExtent.width;
        if (ext.height > caps->maxImageExtent.height) ext.height = caps->maxImageExtent.height;
    }
    *extent = ext;
    return xform;
}

static int vk_create_swapchain(void)
{
    VkSurfaceCapabilitiesKHR caps;
    VK_CHECK(pvkGetPhysicalDeviceSurfaceCapabilitiesKHR(s_vk.phys, s_vk.surface, &caps),
             "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        VK_LOG("swapchain images cannot be blit destinations\n"); return -1;
    }

    u32 nf = 0;
    VK_CHECK(pvkGetPhysicalDeviceSurfaceFormatsKHR(s_vk.phys, s_vk.surface, &nf, NULL),
             "vkGetPhysicalDeviceSurfaceFormatsKHR");
    if (nf == 0) { VK_LOG("surface reports no formats\n"); return -1; }
    if (nf > 128) nf = 128;
    VkSurfaceFormatKHR fmts[128];
    {   const VkResult fr = pvkGetPhysicalDeviceSurfaceFormatsKHR(s_vk.phys, s_vk.surface, &nf, fmts);
        if (fr != VK_SUCCESS && fr != VK_INCOMPLETE) {
            VK_LOG("vkGetPhysicalDeviceSurfaceFormatsKHR failed (VkResult %d)\n", (int)fr); return -1;
        } }
    /* UNORM, not SRGB: the offscreen target holds the guest's values as-is. With HDR on, an
     * extended linear or HDR10 format where the surface offers one (rsx::hdr, Rust). */
    VkSurfaceFormatKHR fmt = fmts[0];
    int out = 0;
    if (nf == 1 && fmts[0].format == VK_FORMAT_UNDEFINED) {
        fmt.format = VK_FORMAT_B8G8R8A8_UNORM;
    } else {
        int f[128], cs[128];
        for (u32 i = 0; i < nf; i++) { f[i] = (int)fmts[i].format; cs[i] = (int)fmts[i].colorSpace; }
        rsx_host_options ho; rsx_host_ui_options(&ho);
        for (int pass = 0; pass < 2; pass++) {
            const int i = rsx_hdr_pick(pass ? RSX_UI_HDR_OFF : ho.hdr, f, cs, nf, &out);
            if (i < 0) { out = 0; break; }
            fmt = fmts[i];
            if (!out) break;
            /* An HDR format the swapchain can't take a blit into falls back to SDR. */
            VkFormatProperties hp;
            pvkGetPhysicalDeviceFormatProperties(s_vk.phys, fmt.format, &hp);
            if (hp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) break;
            VK_LOG("HDR swapchain format %d cannot be a blit destination; SDR\n", (int)fmt.format);
            out = 0;
        }
    }
    s_vk.sc_out = out;
    VkFormatProperties fp;
    pvkGetPhysicalDeviceFormatProperties(s_vk.phys, fmt.format, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT)) {
        VK_LOG("swapchain format %d cannot be a blit destination\n", (int)fmt.format); return -1;
    }

    VkExtent2D ext;
    const VkSurfaceTransformFlagBitsKHR xform = vk_swapchain_geometry(&caps, &ext);
    /* A minimised window has a 0x0 surface. That is not a failure: the caller
     * keeps the old swapchain, stops presenting and asks again later (1). */
    if (!ext.width || !ext.height) return 1;

    static const VkCompositeAlphaFlagBitsKHR alphas[] = {
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
        VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
    };
    VkCompositeAlphaFlagBitsKHR alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    for (size_t k = 0; k < 4; k++)
        if (caps.supportedCompositeAlpha & alphas[k]) { alpha = alphas[k]; break; }

    /* The present mode and image count follow the Presentation setting
     * (vk_pick_present_mode, rsx_present_image_count: Rust). Low latency
     * (IMMEDIATE) doesn't wait for the refresh where the driver can show a frame
     * at once; in a macOS window MoltenVK still waits for a free drawable at the
     * refresh. FIFO waits for it (Variable refresh keeps the title under it).
     * Low latency and Variable refresh take the fewest images: a frame waits
     * behind fewer before the display. */
    rsx_host_options po; rsx_host_ui_options(&po);   /* one read: the mode and count agree */
    const VkPresentModeKHR present_mode = vk_pick_present_mode(po.vsync);
    const u32 count = rsx_present_image_count(po.vsync, (int)present_mode, caps.minImageCount, caps.maxImageCount);
    VkSwapchainKHR old = s_vk.swapchain;
    VkSwapchainCreateInfoKHR sci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = s_vk.surface, .minImageCount = count,
        .imageFormat = fmt.format, .imageColorSpace = fmt.colorSpace,
        .imageExtent = ext, .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | (caps.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = xform, .compositeAlpha = alpha,
        .presentMode = present_mode,
        .clipped = VK_TRUE, .oldSwapchain = old,
    };
    VkSwapchainKHR sc = VK_NULL_HANDLE;
    VkResult r = pvkCreateSwapchainKHR(s_vk.device, &sci, NULL, &sc);
    vk_destroy_swapchain();
    if (r != VK_SUCCESS) { VK_LOG("vkCreateSwapchainKHR failed (VkResult %d)\n", (int)r); return -1; }
    s_vk.swapchain = sc;
    s_vk.sc_fmt = fmt.format;
    s_vk.sc_rt = (caps.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0;
    if (vk_create_swapchain_images()) {
        vk_destroy_swapchain();
        return -1;
    }
    s_vk.sc_extent = ext;
    s_vk.sc_transform = xform;
    VK_LOG("window swapchain %ux%u, %u images, format %d, colour space %d (%s)\n", ext.width, ext.height, s_vk.sc_count,
           (int)fmt.format, (int)fmt.colorSpace, out == 1 ? "HDR, extended linear" : out == 2 ? "HDR10" : "SDR");
    return 0;
}

/* Set while the window has no drawable area (minimised). Dropping the window
 * for that left the title headless for the rest of the session: minimise once
 * and the picture never came back, while the game and its audio ran on. */
static int s_vk_win_minimized = 0;

/* Rebuild the swapchain; a 0x0 surface parks the window instead of losing it. */
static void vk_swapchain_rebuild(void)
{
    int r = vk_create_swapchain();
    if (r == 1) {
        if (!s_vk_win_minimized) VK_LOG("window has no drawable area (minimised) -- presenting paused\n");
        s_vk_win_minimized = 1;
        return;
    }
    if (r) { vk_window_drop("the swapchain could not be recreated"); return; }
    if (s_vk_win_minimized) VK_LOG("window restored -- presenting resumed\n");
    s_vk_win_minimized = 0;
}

static void vk_swapchain_lost(void)
{
    pvkDeviceWaitIdle(s_vk.device);
    if (vk_present_drop_acquires()) return;
    vk_swapchain_rebuild();
}

/* The window behind the surface went away (Android destroys the native
 * window when the app is backgrounded and makes a new one on resume):
 * rebuild the surface itself, then the swapchain on it. */
static void vk_surface_lost(void)
{
    pvkDeviceWaitIdle(s_vk.device);
    if (vk_present_drop_acquires()) return;
    vk_destroy_swapchain();
    if (s_vk.surface) { pvkDestroySurfaceKHR(s_vk.instance, s_vk.surface, NULL); s_vk.surface = VK_NULL_HANDLE; }
    if (!SDL_Vulkan_CreateSurface(s_vk.window, s_vk.instance, &s_vk.surface)) {
        char why[256];
        snprintf(why, sizeof why, "SDL_Vulkan_CreateSurface (after surface loss) failed: %s", SDL_GetError());
        vk_window_drop(why);
        return;
    }
    VkBool32 ok = VK_FALSE;
    if (pvkGetPhysicalDeviceSurfaceSupportKHR(s_vk.phys, s_vk.queue_family, s_vk.surface, &ok) != VK_SUCCESS || !ok) {
        vk_window_drop("the recreated surface cannot be presented from the graphics queue");
        return;
    }
    VK_LOG("window surface recreated\n");
    vk_swapchain_rebuild();
}

/* SUBOPTIMAL also comes back every frame when we deliberately present with
 * an IDENTITY transform on a rotated panel (see vk_create_swapchain), so only
 * rebuild when the selected extent or transform changes. */
static void vk_swapchain_suboptimal(void)
{
    VkSurfaceCapabilitiesKHR caps;
    if (pvkGetPhysicalDeviceSurfaceCapabilitiesKHR(s_vk.phys, s_vk.surface, &caps) != VK_SUCCESS) return;
    if (caps.currentExtent.width == UINT32_MAX) return;
    VkExtent2D extent;
    const VkSurfaceTransformFlagBitsKHR transform = vk_swapchain_geometry(&caps, &extent);
    if (extent.width != s_vk.sc_extent.width || extent.height != s_vk.sc_extent.height ||
        transform != s_vk.sc_transform) vk_swapchain_lost();
}

/* ---------------------------------------------------------------------------
 * Presentation: aspect ratio, upscaling, brightness and the host overlay
 * (the settings menu and FPS counter, rsx_host_ui.h)
 *
 * The frame reaches the window one of two ways:
 *   - plain: the display image is blitted into the swapchain image, fitted to
 *     the guest's 16:9 with black bars (or stretched, as before), linear or
 *     nearest -- what every frame did until now, minus the stretching;
 *   - through a pass, when the sharp upscaler, a brightness change or the
 *     overlay is on: a shader draws the display image into a window-sized
 *     image (bicubic + contrast-adaptive sharpening, brightness curve), the
 *     overlay is drawn on top at the window's own resolution, and the result
 *     is copied 1:1 into the swapchain image.
 * The shaders are HLSL, translated by the same glslang path as the guest's.
 * Any failure here falls back to the plain path for the rest of the run.
 * -------------------------------------------------------------------------*/
static int vk_eng_upload_rows(VkImage img, u32 layer, u32 mip, u32 w, u32 h,
                              size_t tight, u32 rows, const void* src, u32 row_bytes);
static VkCommandBuffer s_upload_pre;   /* vk_eng_upload_rows: record into this one (vk_bt_pre) */

static const char* const k_pp_vs =
"struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };\n"
"VSOut main(uint id : SV_VertexID) {\n"
"    VSOut o;\n"
"    float2 p = float2(id == 1u ? 3.0 : -1.0, id == 2u ? -3.0 : 1.0);\n"
"    o.pos = float4(p, 0.0, 1.0);\n"
"    o.uv = float2((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);\n"
"    return o;\n"
"}\n";

/* pc_src = (w, h, 1/w, 1/h) of the display image; pc_par = (mode, sharpness
 * 0..1, brightness exponent, HDR scale). With HDR (scale > 0) the result is
 * linear light: the game's display values decoded with a 2.2 gamma, times
 * the scale (paper white in the swapchain's units, rsx_hdr_scale); the
 * overlay does the same with its pc_src.w. A negative scale is HDR10 drawn straight into
 * the output image: linear light times -scale (1.0 = 10,000 nits), then BT.2020 and PQ
 * (rsx::hdr ENCODE_PS's curve). mode 1: Catmull-Rom (five bilinear taps)
 * then a contrast-adaptive sharpen whose strength falls where the
 * neighbourhood is already contrasty, so edges do not ring. */
/* fpow: exp2(log2(x) * e). Measured on MoltenVK (M1 Pro, 2026-12-16): pow cost 1.2 ms a frame at
 * 4K for one per channel and 5 ms for HDR10's three, where the pass itself costs 0.2 ms. */
#define VK_PQ709_HLSL \
"float3 fpow(float3 x, float e) { return exp2(log2(max(x, 1e-10)) * e); }\n" \
"float3 pq709(float3 c) {\n" \
"    c = max(mul(float3x3(0.6274040, 0.3292820, 0.0433136, 0.0690970, 0.9195400, 0.0113612,\n" \
"                         0.0163916, 0.0880132, 0.8955950), c), 0.0);\n" \
"    float3 p = fpow(saturate(c), 0.1593017578125);\n" \
"    return fpow((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p), 78.84375);\n" \
"}\n"
static const char* const k_pp_ps =
"Texture2D src : register(t0);\n"
"SamplerState smp : register(s0);\n"
"[[vk::push_constant]] cbuffer PC { float4 pc_src; float4 pc_par; float4 pc_hdr; };\n"
"float3 tap(float2 uv) { return src.SampleLevel(smp, uv, 0.0).rgb; }\n"
VK_PQ709_HLSL
/* HDR10's whole encode (gamma, scale, BT.2020, PQ) from the lookup: 65 points an axis in the
 * square root of each channel, a blue slice per 65 columns; two bilinear taps and a lerp. */
"Texture2D pq_tab : register(t1);\n"
"SamplerState pq_smp : register(s1);\n"
"float3 pq_lut(float3 c) {\n"
"    float3 g = sqrt(saturate(c)) * 64.0;\n"
"    float b0 = min(floor(g.z), 63.0);\n"
"    float2 uv = float2((b0 * 65.0 + g.x + 0.5) / 4225.0, (g.y + 0.5) / 65.0);\n"
"    float3 lo = pq_tab.SampleLevel(pq_smp, uv, 0.0).rgb;\n"
"    float3 hi = pq_tab.SampleLevel(pq_smp, uv + float2(65.0 / 4225.0, 0.0), 0.0).rgb;\n"
"    return lerp(lo, hi, g.z - b0);\n"
"}\n"
/* HDR highlights (rsx_hdr_gain, t2): the final pass's picture before the HUD (rgb) and how far
 * each pixel's highlight goes past paper white (a, of the display's headroom pc_hdr.x). Where the
 * frame still shows that picture, light is multiplied by 1 + a * headroom; where the HUD drew, the
 * pixels differ and stay at paper white. Without them (SDR, no stores) a is 0. */
"Texture2D hdr_gain : register(t2);\n"
"float hi_gain(float2 uv) {\n"
"    float4 g = hdr_gain.SampleLevel(pq_smp, uv, 0.0);\n"
"    float3 d = abs(tap(uv) - g.rgb);\n"
"    float keep = saturate(1.0 - (max(d.r, max(d.g, d.b)) - 0.02) * 25.0);\n"
"    return 1.0 + g.a * pc_hdr.x * keep;\n"
"}\n"
"float3 bicubic(float2 uv) {\n"
"    float2 p = uv * pc_src.xy - 0.5;\n"
"    float2 f = frac(p);\n"
"    float2 tc = (floor(p) + 0.5) * pc_src.zw;\n"
"    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));\n"
"    float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);\n"
"    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));\n"
"    float2 w3 = f * f * (-0.5 + 0.5 * f);\n"
"    float2 w12 = w1 + w2;\n"
"    float2 t0 = tc - pc_src.zw, t3 = tc + 2.0 * pc_src.zw, t12 = tc + (w2 / w12) * pc_src.zw;\n"
"    float3 c = tap(float2(t12.x, t0.y)) * (w12.x * w0.y) + tap(float2(t0.x, t12.y)) * (w0.x * w12.y)\n"
"             + tap(t12) * (w12.x * w12.y) + tap(float2(t3.x, t12.y)) * (w3.x * w12.y)\n"
"             + tap(float2(t12.x, t3.y)) * (w12.x * w3.y);\n"
"    float ws = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;\n"
"    return c / ws;\n"
"}\n"
"float3 sharpen(float2 uv, float3 c) {\n"
"    float2 t = pc_src.zw;\n"
"    float3 n = tap(uv + float2(0.0, -t.y)), s = tap(uv + float2(0.0, t.y));\n"
"    float3 e = tap(uv + float2(t.x, 0.0)), w = tap(uv + float2(-t.x, 0.0));\n"
"    float3 mn = min(c, min(min(n, s), min(e, w)));\n"
"    float3 mx = max(c, max(max(n, s), max(e, w)));\n"
"    float3 amp = sqrt(saturate(min(mn, 1.0 - mx) / max(mx, 1e-4)));\n"
"    float3 wt = amp * (-1.0 / lerp(8.0, 4.5, pc_par.y));\n"
"    return saturate((c + (n + s + e + w) * wt) / (1.0 + 4.0 * wt));\n"
"}\n"
"float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {\n"
"    float3 c;\n"
"    if (pc_par.x > 0.5) c = sharpen(uv, saturate(bicubic(uv)));\n"
"    else c = tap(uv);\n"
"    float k = pc_hdr.x > 0.0 ? hi_gain(uv) : 1.0;\n"
"    if (pc_par.w > 0.0) return float4(fpow(saturate(c), pc_par.z * 2.2) * (pc_par.w * k), 1.0);\n"
"    if (pc_par.w < 0.0) {\n"
"        if (k > 1.001) return float4(pq709(fpow(saturate(c), pc_par.z * 2.2) * (-pc_par.w * k)), 1.0);\n"
"        return float4(pq_lut(c), 1.0);\n"
"    }\n"
"    return float4(fpow(saturate(c), pc_par.z), 1.0);\n"
"}\n";

static const char* const k_ui_vs =
"[[vk::push_constant]] cbuffer PC { float4 pc_src; float4 pc_par; };\n"
"struct VSIn { float2 pos : POSITION; float2 uv : TEXCOORD0; float4 col : COLOR0; };\n"
"struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; float4 col : COLOR0; };\n"
"VSOut main(VSIn i) {\n"
"    VSOut o;\n"
"    o.pos = float4(i.pos.x * pc_src.x - 1.0, 1.0 - i.pos.y * pc_src.y, 0.0, 1.0);\n"
"    o.uv = i.uv; o.col = i.col;\n"
"    return o;\n"
"}\n";

static const char* const k_ui_ps =
"Texture2D font : register(t0);\n"
"SamplerState smp : register(s0);\n"
"[[vk::push_constant]] cbuffer PC { float4 pc_src; float4 pc_par; };\n"
VK_PQ709_HLSL
"float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0, float4 col : COLOR0) : SV_Target {\n"
"    float4 t = font.SampleLevel(smp, uv, 0.0);\n"
"    float3 c = col.rgb * t.rgb;\n"
"    if (pc_src.w > 0.0) c = fpow(saturate(c), 2.2) * pc_src.w;\n"
"    else if (pc_src.w < 0.0) c = pq709(fpow(saturate(c), 2.2) * -pc_src.w);   /* blended in PQ: fine for text */\n"
"    return float4(c, col.a * t.a);\n"
"}\n";

#define VK_UI_MAX_VERTS 98304u

static struct {
    int failed, ready;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkRenderPass rp;
    VkPipeline post, ui;
    VkSampler lin, near_;
    VkFormat fmt;                   /* img's: RGBA8, or RGBA16F (linear light) with HDR */
    vk_image img; u32 w, h; VkFramebuffer fb;
    /* HDR10: img encoded (BT.2020, PQ) into enc, which is blitted to the swapchain. */
    VkRenderPass enc_rp; VkPipeline enc; vk_image enc_img; VkFramebuffer enc_fb; u32 enc_w, enc_h;
    /* HDR straight into the output image (vk_pp_direct): its format's pass and pipelines, and
     * the views and framebuffers of the images it has drawn into. */
    VkFormat dfmt; VkRenderPass drp; VkPipeline dpost, dui;
    struct { VkImage img; vk_image view; VkFramebuffer fb; u32 w, h; } dfb[8]; u32 dfb_next;
    vk_image font; unsigned font_gen, sheet_gen; int atlas_w, atlas_h;
    /* HDR10's encode as a lookup (rsx_hdr_pq_lut) for its gamma and scale. */
    vk_image lut; float lut_gamma, lut_scale;
    rsx_ui_font cpu_font;
    rsx_ui_vtx* verts;
    unsigned swap_gen, sampler_gen;
    char shot[512];                 /* dev: write the next composed frame here */
    /* Photo mode (crates/runtime/src/photo): its pass, built on first use, and the pass that
     * draws the overlay over a picture already copied out (s_pp.rp's attachment, loaded). */
    VkPipeline photo; VkRenderPass rp_load; int photo_failed;
} s_pp;

/* Photo mode, Rust (crates/runtime/src/photo). rsx_photo_frame runs on every compose: closed,
 * it is one load and returns 0, and its first call is what lets photo mode open. */
typedef struct { float k[32]; int32_t capture, x, y, w, h; } rsx_photo_post;
extern int rsx_photo_frame(uint32_t w, uint32_t h, rsx_photo_post* out);
extern const char* rsx_photo_hlsl(void);
extern void rsx_photo_picture(const uint8_t* rgba, uint32_t w, uint32_t h, uint32_t pitch);
_Static_assert(sizeof(rsx_photo_post) == 148, "rsx_photo_post is photo::Post");
static struct { vk_buffer b; u32 w, h; int pending; } s_photo_shot;

static int vk_pp_shader(const char* hlsl, int stage, VkShaderModule* out)
{
    u32 words = 0;
    if (rsx_hlsl_to_spirv(hlsl, stage, s_g.spv, VK_SPV_WORDS, &words, s_g.log, sizeof s_g.log) || !words) {
        VK_LOG("presentation shader: %s\n", s_g.log);
        return -1;
    }
    VkShaderModuleCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize = (size_t)words * 4u, .pCode = s_g.spv };
    return pvkCreateShaderModule(s_vk.device, &ci, NULL, out) == VK_SUCCESS ? 0 : -1;
}

static VkPipeline vk_pp_pipeline(VkShaderModule vs, VkShaderModule fs, int ui, VkPipelineLayout layout, VkRenderPass rp)
{
    VkPipelineShaderStageCreateInfo st[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT,
          .module = vs, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
          .module = fs, .pName = "main" } };
    VkVertexInputBindingDescription vb = { 0, sizeof(rsx_ui_vtx), VK_VERTEX_INPUT_RATE_VERTEX };
    VkVertexInputAttributeDescription va[3] = {
        { 0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(rsx_ui_vtx, x) },
        { 1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(rsx_ui_vtx, u) },
        { 2, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(rsx_ui_vtx, rgba) } };
    VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = ui ? 1u : 0u, .pVertexBindingDescriptions = &vb,
        .vertexAttributeDescriptionCount = ui ? 3u : 0u, .pVertexAttributeDescriptions = va };
    VkPipelineInputAssemblyStateCreateInfo ia = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
    VkPipelineViewportStateCreateInfo vp = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .scissorCount = 1 };
    VkPipelineRasterizationStateCreateInfo rs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f };
    VkPipelineMultisampleStateCreateInfo ms = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
    VkPipelineColorBlendAttachmentState cba = {
        .blendEnable = ui ? VK_TRUE : VK_FALSE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA, .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .colorBlendOp = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO, .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
        .alphaBlendOp = VK_BLEND_OP_ADD, .colorWriteMask = 0xF };
    VkPipelineColorBlendStateCreateInfo cb = { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &cba };
    VkPipelineDepthStencilStateCreateInfo ds = { .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dy = { .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2, .pDynamicStates = dyn };
    VkGraphicsPipelineCreateInfo gci = { .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = st, .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vp, .pRasterizationState = &rs, .pMultisampleState = &ms,
        .pDepthStencilState = &ds, .pColorBlendState = &cb, .pDynamicState = &dy,
        .layout = layout, .renderPass = rp, .subpass = 0 };
    VkPipeline p = VK_NULL_HANDLE;
    if ((s_vkc[5]++, pvkCreateGraphicsPipelines(s_vk.device, VK_NULL_HANDLE, 1, &gci, NULL, &p)) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return p;
}

/* Photo mode's pipeline and the overlay's loading pass, on first use; 0 when usable. */
static int vk_pp_photo_init(void)
{
    if (s_pp.photo && s_pp.rp_load) return 0;
    if (s_pp.photo_failed) return -1;
    s_pp.photo_failed = 1;
    VkAttachmentDescription att = { .format = s_pp.fmt, .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_GENERAL, .finalLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_GENERAL };
    VkSubpassDescription sub = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                                 .colorAttachmentCount = 1, .pColorAttachments = &cref };
    VkRenderPassCreateInfo rci = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                                   .attachmentCount = 1, .pAttachments = &att, .subpassCount = 1, .pSubpasses = &sub };
    if (!s_pp.rp_load && pvkCreateRenderPass(s_vk.device, &rci, NULL, &s_pp.rp_load) != VK_SUCCESS) return -1;
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    const char* ps = rsx_photo_hlsl();
    if (ps && *ps && !vk_pp_shader(k_pp_vs, RSX_SHADER_STAGE_VERTEX, &vs) &&
        !vk_pp_shader(ps, RSX_SHADER_STAGE_FRAGMENT, &fs))
        s_pp.photo = vk_pp_pipeline(vs, fs, 0, s_pp.layout, s_pp.rp);
    if (vs) pvkDestroyShaderModule(s_vk.device, vs, NULL);
    if (fs) pvkDestroyShaderModule(s_vk.device, fs, NULL);
    if (!s_pp.photo) { VK_LOG("photo mode pass unavailable; the frame is shown unfiltered\n"); return -1; }
    s_pp.photo_failed = 0;
    VK_LOG("photo mode pass ready\n");
    return 0;
}

/* Build the pass's objects once; 0 when usable. */
static int vk_pp_init(void)
{
    if (s_pp.ready) return 0;
    if (s_pp.failed || !s_bt.ready || !s_g.spv || !rsx_hlsl_to_spirv_available()) return -1;
    s_pp.failed = 1;
    /* t0/s0: the image; t1/s1: HDR10's lookup, always linear (the image itself where unused). */
    /* t2: the HDR highlights (rsx_hdr_gain, read with s1), transparent black without them. */
    VkDescriptorSetLayoutBinding b[5] = {
        { RSX_SPIRV_TEXTURE_BINDING, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { RSX_SPIRV_SAMPLER_BINDING, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { RSX_SPIRV_TEXTURE_BINDING + 1u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { RSX_SPIRV_SAMPLER_BINDING + 1u, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { RSX_SPIRV_TEXTURE_BINDING + 2u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL } };
    VkDescriptorSetLayoutCreateInfo dl = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .bindingCount = 5, .pBindings = b };
    if (pvkCreateDescriptorSetLayout(s_vk.device, &dl, NULL, &s_pp.dsl) != VK_SUCCESS) return -1;
    /* 128 bytes: photo mode's 32 floats; the other passes push 48 or fewer. */
    VkPushConstantRange pr = { VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 128 };
    VkPipelineLayoutCreateInfo pl = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                      .setLayoutCount = 1, .pSetLayouts = &s_pp.dsl,
                                      .pushConstantRangeCount = 1, .pPushConstantRanges = &pr };
    if (pvkCreatePipelineLayout(s_vk.device, &pl, NULL, &s_pp.layout) != VK_SUCCESS) return -1;
    if (!s_pp.fmt) s_pp.fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkAttachmentDescription att = { .format = s_pp.fmt, .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_GENERAL };
    VkSubpassDescription sub = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                                 .colorAttachmentCount = 1, .pColorAttachments = &cref };
    VkRenderPassCreateInfo rci = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                                   .attachmentCount = 1, .pAttachments = &att, .subpassCount = 1, .pSubpasses = &sub };
    if (pvkCreateRenderPass(s_vk.device, &rci, NULL, &s_pp.rp) != VK_SUCCESS) return -1;
    VkSamplerCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0.0f,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK };
    if (pvkCreateSampler(s_vk.device, &sci, NULL, &s_pp.lin) != VK_SUCCESS) return -1;
    sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
    if (pvkCreateSampler(s_vk.device, &sci, NULL, &s_pp.near_) != VK_SUCCESS) return -1;
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE, uvs = VK_NULL_HANDLE, ufs = VK_NULL_HANDLE;
    int bad = vk_pp_shader(k_pp_vs, RSX_SHADER_STAGE_VERTEX, &vs) || vk_pp_shader(k_pp_ps, RSX_SHADER_STAGE_FRAGMENT, &fs) ||
              vk_pp_shader(k_ui_vs, RSX_SHADER_STAGE_VERTEX, &uvs) || vk_pp_shader(k_ui_ps, RSX_SHADER_STAGE_FRAGMENT, &ufs);
    if (!bad) {
        s_pp.post = vk_pp_pipeline(vs, fs, 0, s_pp.layout, s_pp.rp);
        s_pp.ui = vk_pp_pipeline(uvs, ufs, 1, s_pp.layout, s_pp.rp);
        bad = !s_pp.post || !s_pp.ui;
    }
    if (vs) pvkDestroyShaderModule(s_vk.device, vs, NULL);
    if (fs) pvkDestroyShaderModule(s_vk.device, fs, NULL);
    if (uvs) pvkDestroyShaderModule(s_vk.device, uvs, NULL);
    if (ufs) pvkDestroyShaderModule(s_vk.device, ufs, NULL);
    if (bad) { VK_LOG("presentation pass unavailable; plain blit to the window\n"); return -1; }
    s_pp.verts = (rsx_ui_vtx*)malloc(VK_UI_MAX_VERTS * sizeof(rsx_ui_vtx));
    if (!s_pp.verts) return -1;
    s_pp.failed = 0; s_pp.ready = 1;
    VK_LOG("presentation pass ready (upscaling, brightness, settings overlay)\n");
    return 0;
}

static void vk_pp_shutdown(void)
{
    if (!s_vk.device) return;
    vk_pp_forget_direct();
    if (s_pp.dpost) pvkDestroyPipeline(s_vk.device, s_pp.dpost, NULL);
    if (s_pp.dui) pvkDestroyPipeline(s_vk.device, s_pp.dui, NULL);
    if (s_pp.drp) pvkDestroyRenderPass(s_vk.device, s_pp.drp, NULL);
    if (s_pp.fb) pvkDestroyFramebuffer(s_vk.device, s_pp.fb, NULL);
    vk_destroy_image(&s_pp.img);
    if (s_pp.enc_fb) pvkDestroyFramebuffer(s_vk.device, s_pp.enc_fb, NULL);
    vk_destroy_image(&s_pp.enc_img);
    if (s_pp.enc) pvkDestroyPipeline(s_vk.device, s_pp.enc, NULL);
    if (s_pp.enc_rp) pvkDestroyRenderPass(s_vk.device, s_pp.enc_rp, NULL);
    vk_destroy_image(&s_pp.font);
    vk_destroy_image(&s_pp.lut); s_pp.lut_gamma = s_pp.lut_scale = 0.0f;
    if (s_pp.post) pvkDestroyPipeline(s_vk.device, s_pp.post, NULL);
    if (s_pp.ui) pvkDestroyPipeline(s_vk.device, s_pp.ui, NULL);
    if (s_pp.photo) pvkDestroyPipeline(s_vk.device, s_pp.photo, NULL);
    if (s_pp.rp_load) pvkDestroyRenderPass(s_vk.device, s_pp.rp_load, NULL);
    if (s_pp.lin) pvkDestroySampler(s_vk.device, s_pp.lin, NULL);
    if (s_pp.near_) pvkDestroySampler(s_vk.device, s_pp.near_, NULL);
    if (s_pp.rp) pvkDestroyRenderPass(s_vk.device, s_pp.rp, NULL);
    if (s_pp.layout) pvkDestroyPipelineLayout(s_vk.device, s_pp.layout, NULL);
    if (s_pp.dsl) pvkDestroyDescriptorSetLayout(s_vk.device, s_pp.dsl, NULL);
    free(s_pp.verts);
    free(s_pp.cpu_font.pixels);
    memset(&s_pp, 0, sizeof s_pp);
}

/* The window-sized image the pass draws into. */
static int vk_pp_target(u32 w, u32 h)
{
    if (s_pp.img.img && s_pp.w == w && s_pp.h == h) return 0;
    if (s_pp.fb && !vk_bt_defer_framebuffer(s_pp.fb)) pvkDestroyFramebuffer(s_vk.device, s_pp.fb, NULL);
    s_pp.fb = VK_NULL_HANDLE;
    vk_destroy_image(&s_pp.img);
    s_pp.w = s_pp.h = 0;
    if (vk_create_image(&s_pp.img, s_pp.fmt, w, h,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT)) { vk_destroy_image(&s_pp.img); return -1; }
    VkFramebufferCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = s_pp.rp,
                                    .attachmentCount = 1, .pAttachments = &s_pp.img.view,
                                    .width = w, .height = h, .layers = 1 };
    if ((s_vkc[2]++, pvkCreateFramebuffer(s_vk.device, &fci, NULL, &s_pp.fb)) != VK_SUCCESS) {
        vk_destroy_image(&s_pp.img); return -1;
    }
    s_pp.w = w; s_pp.h = h;
    return 0;
}

/* The pass's image format for what the swapchain carries: RGBA8 in SDR, RGBA16F
 * (linear light) with HDR. A change (the HDR setting, a new swapchain) rebuilds the
 * pass's objects once the GPU is idle; the swapchain and filter generations stay. */
static void vk_pp_format(int out)
{
    const VkFormat want = out ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
    if (s_pp.fmt == want || (!s_pp.fmt && want == VK_FORMAT_R8G8B8A8_UNORM)) { s_pp.fmt = want; return; }
    const unsigned sg = s_pp.swap_gen, fg = s_pp.sampler_gen;
    if (s_pp.ready || s_pp.failed) { pvkDeviceWaitIdle(s_vk.device); vk_pp_shutdown(); }
    s_pp.swap_gen = sg; s_pp.sampler_gen = fg;
    s_pp.fmt = want;
}

/* HDR10's encode pass and its w x h 10-bit image; 0 when usable. */
static int vk_pp_enc_target(u32 w, u32 h)
{
    if (!s_pp.enc_rp) {
        VkAttachmentDescription att = { .format = VK_FORMAT_A2B10G10R10_UNORM_PACK32, .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_GENERAL };
        VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_GENERAL };
        VkSubpassDescription sub = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     .colorAttachmentCount = 1, .pColorAttachments = &cref };
        VkRenderPassCreateInfo rci = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                                       .attachmentCount = 1, .pAttachments = &att, .subpassCount = 1, .pSubpasses = &sub };
        if (pvkCreateRenderPass(s_vk.device, &rci, NULL, &s_pp.enc_rp) != VK_SUCCESS) { s_pp.enc_rp = VK_NULL_HANDLE; return -1; }
        VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
        if (!vk_pp_shader(k_pp_vs, RSX_SHADER_STAGE_VERTEX, &vs) &&
            !vk_pp_shader(rsx_hdr_encode_program(), RSX_SHADER_STAGE_FRAGMENT, &fs))
            s_pp.enc = vk_pp_pipeline(vs, fs, 0, s_pp.layout, s_pp.enc_rp);
        if (vs) pvkDestroyShaderModule(s_vk.device, vs, NULL);
        if (fs) pvkDestroyShaderModule(s_vk.device, fs, NULL);
        if (!s_pp.enc) { VK_LOG("HDR10 encode pass unavailable\n"); return -1; }
    }
    if (!s_pp.enc) return -1;
    if (s_pp.enc_img.img && s_pp.enc_w == w && s_pp.enc_h == h) return 0;
    if (s_pp.enc_fb && !vk_bt_defer_framebuffer(s_pp.enc_fb)) pvkDestroyFramebuffer(s_vk.device, s_pp.enc_fb, NULL);
    s_pp.enc_fb = VK_NULL_HANDLE;
    vk_destroy_image(&s_pp.enc_img);
    s_pp.enc_w = s_pp.enc_h = 0;
    if (vk_create_image(&s_pp.enc_img, VK_FORMAT_A2B10G10R10_UNORM_PACK32, w, h,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT)) { vk_destroy_image(&s_pp.enc_img); return -1; }
    VkFramebufferCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = s_pp.enc_rp,
                                    .attachmentCount = 1, .pAttachments = &s_pp.enc_img.view,
                                    .width = w, .height = h, .layers = 1 };
    if ((s_vkc[2]++, pvkCreateFramebuffer(s_vk.device, &fci, NULL, &s_pp.enc_fb)) != VK_SUCCESS) {
        s_pp.enc_fb = VK_NULL_HANDLE; vk_destroy_image(&s_pp.enc_img); return -1;
    }
    s_pp.enc_w = w; s_pp.enc_h = h;
    return 0;
}

/* HDR drawn straight into the output image (the swapchain's, or RSX_PP_OFFSCREEN's) in one
 * pass: the scale, the 2.2 decode and, for HDR10, BT.2020 and PQ happen in the pass's own
 * shader, so there is no 16-bit image, no encode pass and no blit. The pass and its two
 * pipelines are made for the output's format; 0 when usable. */
static int vk_pp_direct(VkFormat fmt)
{
    if (s_pp.drp && s_pp.dfmt == fmt) return s_pp.dpost && s_pp.dui ? 0 : -1;
    if (s_pp.drp) {
        pvkDeviceWaitIdle(s_vk.device);
        vk_pp_forget_direct();
        if (s_pp.dpost) pvkDestroyPipeline(s_vk.device, s_pp.dpost, NULL);
        if (s_pp.dui) pvkDestroyPipeline(s_vk.device, s_pp.dui, NULL);
        pvkDestroyRenderPass(s_vk.device, s_pp.drp, NULL);
        s_pp.drp = VK_NULL_HANDLE; s_pp.dpost = s_pp.dui = VK_NULL_HANDLE;
    }
    s_pp.dfmt = fmt;
    /* The caller has the image in TRANSFER_DST (as for a blit) and moves it on from there. */
    VkAttachmentDescription att = { .format = fmt, .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL };
    VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkSubpassDescription sub = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                                 .colorAttachmentCount = 1, .pColorAttachments = &cref };
    VkSubpassDependency dep[2] = {
        { VK_SUBPASS_EXTERNAL, 0,
          VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
          VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
          VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
          VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT, 0 },
        { 0, VK_SUBPASS_EXTERNAL,
          VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
          VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, 0 } };
    VkRenderPassCreateInfo rci = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                                   .attachmentCount = 1, .pAttachments = &att, .subpassCount = 1, .pSubpasses = &sub,
                                   .dependencyCount = 2, .pDependencies = dep };
    if (pvkCreateRenderPass(s_vk.device, &rci, NULL, &s_pp.drp) != VK_SUCCESS) { s_pp.drp = VK_NULL_HANDLE; return -1; }
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE, uvs = VK_NULL_HANDLE, ufs = VK_NULL_HANDLE;
    if (!vk_pp_shader(k_pp_vs, RSX_SHADER_STAGE_VERTEX, &vs) && !vk_pp_shader(k_pp_ps, RSX_SHADER_STAGE_FRAGMENT, &fs) &&
        !vk_pp_shader(k_ui_vs, RSX_SHADER_STAGE_VERTEX, &uvs) && !vk_pp_shader(k_ui_ps, RSX_SHADER_STAGE_FRAGMENT, &ufs)) {
        s_pp.dpost = vk_pp_pipeline(vs, fs, 0, s_pp.layout, s_pp.drp);
        s_pp.dui = vk_pp_pipeline(uvs, ufs, 1, s_pp.layout, s_pp.drp);
    }
    if (vs) pvkDestroyShaderModule(s_vk.device, vs, NULL);
    if (fs) pvkDestroyShaderModule(s_vk.device, fs, NULL);
    if (uvs) pvkDestroyShaderModule(s_vk.device, uvs, NULL);
    if (ufs) pvkDestroyShaderModule(s_vk.device, ufs, NULL);
    if (!s_pp.dpost || !s_pp.dui) { VK_LOG("HDR presentation pass into the output image unavailable\n"); return -1; }
    VK_LOG("HDR presentation pass draws straight into the output image (VkFormat %d), one pass\n", (int)fmt);
    return 0;
}

/* The framebuffer of output image `img` (w x h, s_pp.dfmt), made the first time it is drawn
 * into; a swapchain has a few images, so a handful are kept. */
static VkFramebuffer vk_pp_direct_fb(VkImage img, u32 w, u32 h)
{
    for (u32 i = 0; i < 8u; i++)
        if (s_pp.dfb[i].img == img && s_pp.dfb[i].w == w && s_pp.dfb[i].h == h && s_pp.dfb[i].fb) return s_pp.dfb[i].fb;
    const u32 i = s_pp.dfb_next++ & 7u;
    if (s_pp.dfb[i].fb && !vk_bt_defer_framebuffer(s_pp.dfb[i].fb)) pvkDestroyFramebuffer(s_vk.device, s_pp.dfb[i].fb, NULL);
    vk_destroy_image(&s_pp.dfb[i].view);   /* owns only the view */
    memset(&s_pp.dfb[i], 0, sizeof s_pp.dfb[i]);
    VkImageViewCreateInfo vci = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img,
                                  .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = s_pp.dfmt,
                                  .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
    if (pvkCreateImageView(s_vk.device, &vci, NULL, &s_pp.dfb[i].view.view) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkFramebufferCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = s_pp.drp,
                                    .attachmentCount = 1, .pAttachments = &s_pp.dfb[i].view.view,
                                    .width = w, .height = h, .layers = 1 };
    if ((s_vkc[2]++, pvkCreateFramebuffer(s_vk.device, &fci, NULL, &s_pp.dfb[i].fb)) != VK_SUCCESS) {
        vk_destroy_image(&s_pp.dfb[i].view); s_pp.dfb[i].fb = VK_NULL_HANDLE; return VK_NULL_HANDLE;
    }
    s_pp.dfb[i].img = img; s_pp.dfb[i].w = w; s_pp.dfb[i].h = h;
    return s_pp.dfb[i].fb;
}

/* The output images are going (a new swapchain, the pass rebuilt): their views and
 * framebuffers go with them. */
static void vk_pp_forget_direct(void)
{
    if (!s_vk.device) return;
    for (u32 i = 0; i < 8u; i++) {
        if (s_pp.dfb[i].fb && !vk_bt_defer_framebuffer(s_pp.dfb[i].fb)) pvkDestroyFramebuffer(s_vk.device, s_pp.dfb[i].fb, NULL);
        vk_destroy_image(&s_pp.dfb[i].view);
    }
    memset(s_pp.dfb, 0, sizeof s_pp.dfb);
}

/* The overlay's atlas at the size this window wants, on the GPU: the font
 * (white, coverage in alpha) with the save screen's icon sheet below it
 * (rsx_host_ui_atlas_size). */
static int vk_pp_font(u32 w, u32 h)
{
    const int font_new = rsx_host_ui_font_for(&s_pp.cpu_font, (int)w, (int)h);
    const unsigned sheet_gen = rsx_host_ui_sheet(NULL);
    if (!font_new && s_pp.font.img && s_pp.font_gen == s_pp.cpu_font.gen && s_pp.sheet_gen == sheet_gen) return 0;
    if (!s_pp.cpu_font.pixels) return -1;
    const rsx_ui_font* f = &s_pp.cpu_font;
    int aw = 0, ah = 0;
    rsx_host_ui_atlas_size(f, &aw, &ah);
    u8* px = (u8*)calloc((size_t)aw * (size_t)ah, 4);
    if (!px) return -1;
    for (int y = 0; y < f->atlas_h; y++)
        for (int x = 0; x < f->atlas_w; x++) {
            u8* d = px + ((size_t)y * aw + x) * 4;
            d[0] = d[1] = d[2] = 255; d[3] = f->pixels[(size_t)y * f->atlas_w + x];
        }
    const unsigned got = rsx_host_ui_sheet(px + (size_t)f->atlas_h * aw * 4);
    if (aw != RSX_UI_SHEET_W) {   /* the sheet came in at its own width: spread its rows */
        for (int y = RSX_UI_SHEET_H - 1; y >= 0; y--) {
            memmove(px + ((size_t)(f->atlas_h + y) * aw) * 4, px + (size_t)f->atlas_h * aw * 4 + (size_t)y * RSX_UI_SHEET_W * 4,
                    (size_t)RSX_UI_SHEET_W * 4);
            memset(px + ((size_t)(f->atlas_h + y) * aw + RSX_UI_SHEET_W) * 4, 0, (size_t)(aw - RSX_UI_SHEET_W) * 4);
        }
    }
    if (!s_pp.font.img || s_pp.atlas_w != aw || s_pp.atlas_h != ah) {
        vk_destroy_image(&s_pp.font);
        if (vk_create_image(&s_pp.font, VK_FORMAT_R8G8B8A8_UNORM, (u32)aw, (u32)ah,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT)) {
            vk_destroy_image(&s_pp.font); free(px); return -1;
        }
    }
    if (vk_begin()) { free(px); return -1; }
    vk_barrier_image(s_pp.font.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
    const int rc = vk_eng_upload_rows(s_pp.font.img, 0, 0, (u32)aw, (u32)ah, (size_t)aw * 4,
                                      (u32)ah, px, (u32)aw * 4);
    free(px);
    if (rc) return -1;
    s_pp.font_gen = f->gen; s_pp.sheet_gen = got; s_pp.atlas_w = aw; s_pp.atlas_h = ah;
    return 0;
}

/* HDR10's lookup for this gamma (pc_par.z) and scale (paper white, 1.0 = 10,000 nits), made
 * again only when either changes (a setting); 0 when usable. Measured on MoltenVK (M1 Pro,
 * 2026-12-16): the encode's exp2/log2 per channel cost about 1 ms a frame at 4K. */
static int vk_pp_lut(float gamma, float scale)
{
    enum { N = 65 };
    if (s_pp.lut.img && s_pp.lut_gamma == gamma && s_pp.lut_scale == scale) return 0;
    u16* px = (u16*)malloc((size_t)N * N * N * 4 * sizeof(u16));
    if (!px) return -1;
    if (rsx_hdr_pq_lut(gamma, scale, px, N) != N) { free(px); return -1; }
    if (!s_pp.lut.img &&
        vk_create_image(&s_pp.lut, VK_FORMAT_R16G16B16A16_UNORM, N * N, N,
                        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT)) {
        vk_destroy_image(&s_pp.lut); free(px); return -1;
    }
    if (vk_begin()) { free(px); return -1; }
    vk_barrier_image(s_pp.lut.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
    const int rc = vk_eng_upload_rows(s_pp.lut.img, 0, 0, N * N, N, (size_t)N * N * 8, N, px, N * N * 8);
    free(px);
    if (rc) return -1;
    s_pp.lut_gamma = gamma; s_pp.lut_scale = scale;
    VK_LOG("HDR10 encode lookup %ux%u for gamma %.3f, scale %.4f%c", N * N, N, (double)gamma, (double)scale, 10);
    return 0;
}

static VkDescriptorSet vk_pp_set(VkImageView view, VkSampler smp)
{
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                        .descriptorPool = s_bt.s[s_bt.cur].pool, .descriptorSetCount = 1,
                                        .pSetLayouts = &s_pp.dsl };
    if (pvkAllocateDescriptorSets(s_vk.device, &dai, &set) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkDescriptorImageInfo ii = { VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo si = { smp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED };
    VkDescriptorImageInfo li = { VK_NULL_HANDLE, s_pp.lut.view ? s_pp.lut.view : view, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo ls = { s_pp.lin, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED };
    VkDescriptorImageInfo gi = { VK_NULL_HANDLE, s_hdrg.fresh && s_hdrg.view ? s_hdrg.view : s_vk.mat_none.view,
                                 VK_IMAGE_LAYOUT_GENERAL };
    VkWriteDescriptorSet w[5] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = RSX_SPIRV_TEXTURE_BINDING,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &ii },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = RSX_SPIRV_SAMPLER_BINDING,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER, .pImageInfo = &si },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = RSX_SPIRV_TEXTURE_BINDING + 1u,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &li },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = RSX_SPIRV_SAMPLER_BINDING + 1u,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER, .pImageInfo = &ls },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = RSX_SPIRV_TEXTURE_BINDING + 2u,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &gi } };
    pvkUpdateDescriptorSets(s_vk.device, 5, w, 0, NULL);
    return set;
}

/* Where the guest's frame goes in a w x h window: the aspect setting's shape, centred
 * (Rust: perihelion-runtime rsx::present). */
static void vk_pp_rect(const rsx_host_options* o, u32 w, u32 h, int32_t r[4])
{
    rsx_present_rect(o->aspect, w, h, s_vk.guest_w, s_vk.guest_h, r);
}

static struct { vk_buffer b; char path[512]; u32 w, h; int pending, f16; } s_pp_shot;
static void vk_pp_write_shot(void);
static int vk_pp_photo_copy(const rsx_photo_post* p, const int32_t r[4]);

/* Record the frame into swapchain image `dst` (in TRANSFER_DST_OPTIMAL).
 * Returns 0 when it did, -1 to have the caller do the plain blit. */
/* 1 when the last composed frame drew the touch buttons' pictures: the overlay
 * then leaves those buttons' shapes out (vk_overlay_build). A frame that falls
 * back to the plain blit clears it, and the next frame draws the shapes. */
static int s_touch_icons_shown;
/* `dfmt`: dst's format when the pass can draw straight into it (colour attachment), else 0. */
static int vk_pp_compose(VkImage dst, VkFormat dfmt, u32 w, u32 h, const rsx_host_options* o)
{
    s_touch_icons_shown = 0;
    if (!s_pp.shot[0]) rsx_host_ui_take_shot(s_pp.shot, (int)sizeof s_pp.shot);
    const int ui = rsx_host_ui_visible();
    /* HDR always draws through the pass: the plain blit can't turn the frame into light. */
    const int hdr = s_vk.sc_out;
    /* The sharp upscaler only where the frame is scaled: shown 1:1 (the display image as big as
     * its place in the window), the bicubic is the image itself and the plain copy is exact, so
     * the pass and its sharpen are skipped. */
    int32_t r[4]; vk_pp_rect(o, w, h, r);
    const int sharp = o->upscale == RSX_UI_UPSCALE_SHARP &&
                      !((u32)r[2] == s_vk.width && (u32)r[3] == s_vk.height);
    /* Photo mode: SDR only (HDR is hidden in 1.0); its pass replaces `post`. */
    rsx_photo_post ph;
    const int photo = rsx_photo_frame((u32)r[2], (u32)r[3], &ph) && !hdr;
    const int need = sharp || o->brightness || ui || s_pp.shot[0] || hdr || photo;
    if (!need) return -1;
    /* HDR goes straight into dst in one pass where it can (vk_pp_direct); a shot needs the image. */
    /* If that can't be set up, the two-pass path below still works. */
    int direct = hdr && dfmt && !s_pp.shot[0];
    if (!direct) vk_pp_format(hdr);
    if (vk_pp_init()) return -1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (direct && (vk_pp_direct(dfmt) || !(fb = vk_pp_direct_fb(dst, w, h)))) {
        direct = 0;
        vk_pp_format(hdr);
        if (vk_pp_init()) return -1;
    }
    VkRenderPass rp = direct ? s_pp.drp : s_pp.rp;
    VkPipeline post = direct ? s_pp.dpost : s_pp.post, uip = direct ? s_pp.dui : s_pp.ui;
    const int use_photo = photo && !direct && !vk_pp_photo_init();
    if (use_photo) post = s_pp.photo;
    if (!direct) {
        if (vk_pp_target(w, h)) return -1;
        if (hdr == 2 && vk_pp_enc_target(w, h)) return -1;
        fb = s_pp.fb;
    }
    /* Paper white in the swapchain's units (0 in SDR): the pass's and the overlay's. */
    const float hdr_scale = hdr ? rsx_hdr_scale(hdr, o->hdr_paper) : 0.0f;
    /* What the shaders get: linear (EDR); 1 into the 16-bit image HDR10's encode pass then
     * scales; negative for HDR10 encoded in this pass. */
    const float out_scale = hdr == 2 ? (direct ? -hdr_scale : 1.0f) : hdr_scale;
    if (ui && vk_pp_font(w, h)) return -1;
    if (hdr == 2 && direct && vk_pp_lut(exp2f(-0.1f * (float)o->brightness), hdr_scale)) return -1;
    if (vk_begin()) return -1;
    /* The final pass's highlights (rsx_hdr_gain) this frame: its stores before this pass reads them,
     * and how far past paper white they go (the display's peak over paper white, less 1). */
    const int hi = hdr && s_hdrg.fresh && s_hdrg.view;
    if (hi) vk_full_barrier();
    const float headroom = hi && o->hdr_paper > 0 && o->hdr_peak > o->hdr_paper
                         ? (float)o->hdr_peak / (float)o->hdr_paper - 1.0f : 0.0f;
    VkDescriptorSet scene = vk_pp_set(s_vk.color.view, o->upscale == RSX_UI_UPSCALE_NEAREST && !use_photo ? s_pp.near_ : s_pp.lin);
    s_hdrg.fresh = 0;
    VkDescriptorSet font = (ui && s_pp.font.view) ? vk_pp_set(s_pp.font.view, s_pp.lin) : VK_NULL_HANDLE;
    if (!scene) return -1;
    int nv = 0;
    if (font) nv = rsx_host_ui_build(&s_pp.cpu_font, (int)w, (int)h, s_pp.verts, (int)VK_UI_MAX_VERTS);
    VkDeviceSize voff = 0;
    void* vdst = nv ? vk_bt_alloc((VkDeviceSize)nv * sizeof(rsx_ui_vtx), 16, &voff) : NULL;
    if (vdst) memcpy(vdst, s_pp.verts, (size_t)nv * sizeof(rsx_ui_vtx));
    else nv = 0;

    VkClearValue black = { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } } };
    VkRenderPassBeginInfo rbi = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = rp,
                                  .framebuffer = fb, .renderArea = { { 0, 0 }, { w, h } },
                                  .clearValueCount = 1, .pClearValues = &black };
    pvkCmdBeginRenderPass(s_vk.cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    s_vk_foreign_bind = 1;
    VkViewport vp = { (float)r[0], (float)r[1], (float)r[2], (float)r[3], 0.0f, 1.0f };
    VkRect2D sc = { { r[0], r[1] }, { (u32)r[2], (u32)r[3] } };
    pvkCmdSetViewport(s_vk.cmd, 0, 1, &vp);
    pvkCmdSetScissor(s_vk.cmd, 0, 1, &sc);
    pvkCmdBindPipeline(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, post);
    pvkCmdBindDescriptorSets(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_pp.layout, 0, 1, &scene, 0, NULL);
    const float pc[12] = { (float)s_vk.width, (float)s_vk.height, 1.0f / (float)s_vk.width, 1.0f / (float)s_vk.height,
                           sharp ? 1.0f : 0.0f, (float)o->sharpness / 10.0f,
                           exp2f(-0.1f * (float)o->brightness), out_scale, headroom, 0.0f, 0.0f, 0.0f };
    if (use_photo)
        pvkCmdPushConstants(s_vk.cmd, s_pp.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof ph.k, ph.k);
    else
        pvkCmdPushConstants(s_vk.cmd, s_pp.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof pc, pc);
    pvkCmdDraw(s_vk.cmd, 3, 1, 0, 0);
    int open = 1;
    if (use_photo && ph.capture && vk_pp_photo_copy(&ph, r)) {
        /* The picture is copied out without the overlay; the overlay goes on after it. */
        open = 0;
        if (nv) {
            VkRenderPassBeginInfo lbi = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = s_pp.rp_load,
                                          .framebuffer = fb, .renderArea = { { 0, 0 }, { w, h } } };
            pvkCmdBeginRenderPass(s_vk.cmd, &lbi, VK_SUBPASS_CONTENTS_INLINE);
            open = 1;
        }
    }
    if (nv) {
        VkViewport fvp = { 0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f };
        VkRect2D fsc = { { 0, 0 }, { w, h } };
        pvkCmdSetViewport(s_vk.cmd, 0, 1, &fvp);
        pvkCmdSetScissor(s_vk.cmd, 0, 1, &fsc);
        pvkCmdBindPipeline(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, uip);
        pvkCmdBindDescriptorSets(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_pp.layout, 0, 1, &font, 0, NULL);
        const float upc[8] = { 2.0f / (float)w, 2.0f / (float)h, 0, out_scale, 0, 0, 0, 0 };
        pvkCmdPushConstants(s_vk.cmd, s_pp.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof upc, upc);
        pvkCmdBindVertexBuffers(s_vk.cmd, 0, 1, &s_bt.s[s_bt.cur].arena.buf, &voff);
        pvkCmdDraw(s_vk.cmd, (u32)nv, 1, 0, 0);
        s_touch_icons_shown = touch_controls_active() && rsx_host_ui_touch_icons_ready();
    }
    if (open) pvkCmdEndRenderPass(s_vk.cmd);
    if (direct) return 0;   /* dst is drawn; the pass's dependency orders what follows */
    vk_full_barrier();
    VkImageCopy cp = { .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                       .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .extent = { w, h, 1 } };
    VkImageBlit bl = { .srcSubresource = cp.srcSubresource, .srcOffsets = { { 0, 0, 0 }, { (int32_t)w, (int32_t)h, 1 } },
                       .dstSubresource = cp.dstSubresource, .dstOffsets = { { 0, 0, 0 }, { (int32_t)w, (int32_t)h, 1 } } };
    VkImage out_img = s_pp.img.img;
    if (hdr == 2) {
        /* HDR10: the linear image into BT.2020 and PQ (rsx::hdr ENCODE_PS), at paper white. */
        VkDescriptorSet lin = vk_pp_set(s_pp.img.view, s_pp.near_);
        if (!lin) return -1;
        VkRenderPassBeginInfo ebi = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = s_pp.enc_rp,
                                      .framebuffer = s_pp.enc_fb, .renderArea = { { 0, 0 }, { w, h } } };
        pvkCmdBeginRenderPass(s_vk.cmd, &ebi, VK_SUBPASS_CONTENTS_INLINE);
        VkViewport evp = { 0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f };
        VkRect2D esc = { { 0, 0 }, { w, h } };
        pvkCmdSetViewport(s_vk.cmd, 0, 1, &evp);
        pvkCmdSetScissor(s_vk.cmd, 0, 1, &esc);
        pvkCmdBindPipeline(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_pp.enc);
        pvkCmdBindDescriptorSets(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_pp.layout, 0, 1, &lin, 0, NULL);
        const float epc[8] = { 0, 0, 0, 0, 0, 0, 0, hdr_scale };
        pvkCmdPushConstants(s_vk.cmd, s_pp.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof epc, epc);
        pvkCmdDraw(s_vk.cmd, 3, 1, 0, 0);
        pvkCmdEndRenderPass(s_vk.cmd);
        vk_full_barrier();
        out_img = s_pp.enc_img.img;
    }
    /* A blit, not a copy: the swapchain is usually BGRA. 1:1, so NEAREST. */
    pvkCmdBlitImage(s_vk.cmd, out_img, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1, &bl, VK_FILTER_NEAREST);
    if (s_pp.shot[0]) vk_pp_write_shot();
    return 0;
}

/* Photo mode's picture: rect `p->x, y, w, h` of the picture rect `r`, recorded now (after the
 * scene, ending the pass, before the overlay) and handed to rsx_photo_picture once the batch has
 * run (vk_pp_flush_photo). 1 when the pass was ended (the caller begins the overlay's). */
static int vk_pp_photo_copy(const rsx_photo_post* p, const int32_t r[4])
{
    int32_t x0 = r[0] + (p->x > 0 ? p->x : 0), y0 = r[1] + (p->y > 0 ? p->y : 0);
    int32_t x1 = r[0] + p->x + p->w, y1 = r[1] + p->y + p->h;
    if (x1 > r[0] + r[2]) x1 = r[0] + r[2];
    if (y1 > r[1] + r[3]) y1 = r[1] + r[3];
    if (x1 > (int32_t)s_pp.w) x1 = (int32_t)s_pp.w;
    if (y1 > (int32_t)s_pp.h) y1 = (int32_t)s_pp.h;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (s_photo_shot.pending || x1 <= x0 || y1 <= y0) return 0;
    const u32 cw = (u32)(x1 - x0), ch = (u32)(y1 - y0);
    vk_buffer st = {0};
    if (vk_create_host_buffer(&st, (VkDeviceSize)cw * ch * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
        vk_destroy_buffer(&st); return 0;
    }
    pvkCmdEndRenderPass(s_vk.cmd);
    vk_full_barrier();
    VkBufferImageCopy region = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                                 .imageOffset = { x0, y0, 0 }, .imageExtent = { cw, ch, 1 } };
    pvkCmdCopyImageToBuffer(s_vk.cmd, s_pp.img.img, VK_IMAGE_LAYOUT_GENERAL, st.buf, 1, &region);
    vk_full_barrier();
    s_photo_shot.b = st; s_photo_shot.w = cw; s_photo_shot.h = ch; s_photo_shot.pending = 1;
    return 1;
}

/* After the present's submit, or the headless pass (which may have submitted already): waits
 * for the batch, then gives the picture to photo mode. */
static void vk_pp_flush_photo(void)
{
    if (!s_photo_shot.pending) return;
    s_photo_shot.pending = 0;
    vk_bt_submit(1, VK_NULL_HANDLE, VK_NULL_HANDLE);
    vk_invalidate(&s_photo_shot.b);
    rsx_photo_picture((const uint8_t*)s_photo_shot.b.ptr, s_photo_shot.w, s_photo_shot.h, s_photo_shot.w * 4u);
    vk_destroy_buffer(&s_photo_shot.b);
}

/* Dev: the composed frame as a PPM (APH_UI_FILE "shot <path>"). The
 * copy is recorded with the frame; vk_pp_flush_shot writes the file once the
 * present's batch has been submitted. Waits for the GPU, so only on request. */
static void vk_pp_write_shot(void)
{
    vk_buffer st = {0};
    if (s_pp_shot.pending ||
        vk_create_host_buffer(&st, (VkDeviceSize)s_pp.w * s_pp.h * (s_pp.fmt == VK_FORMAT_R16G16B16A16_SFLOAT ? 8u : 4u),
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
        vk_destroy_buffer(&st); s_pp.shot[0] = 0; return;
    }
    vk_full_barrier();
    VkBufferImageCopy region = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                                 .imageExtent = { s_pp.w, s_pp.h, 1 } };
    pvkCmdCopyImageToBuffer(s_vk.cmd, s_pp.img.img, VK_IMAGE_LAYOUT_GENERAL, st.buf, 1, &region);
    s_pp_shot.b = st; s_pp_shot.w = s_pp.w; s_pp_shot.h = s_pp.h;
    s_pp_shot.f16 = s_pp.fmt == VK_FORMAT_R16G16B16A16_SFLOAT;
    snprintf(s_pp_shot.path, sizeof s_pp_shot.path, "%s", s_pp.shot);
    s_pp_shot.pending = 1;
    s_pp.shot[0] = 0;
}

static void vk_pp_flush_shot(void)
{
    if (!s_pp_shot.pending) return;
    s_pp_shot.pending = 0;
    vk_bt_submit(1, VK_NULL_HANDLE, VK_NULL_HANDLE);
    vk_invalidate(&s_pp_shot.b);
    if (s_pp_shot.f16) {
        /* HDR: the linear image as a PFM next to the path asked for, with its brightest value. */
        char p[540]; float peak = 0.0f;
        snprintf(p, sizeof p, "%s.pfm", s_pp_shot.path);
        if (!rsx_hdr_write_pfm(p, (const uint8_t*)s_pp_shot.b.ptr, s_pp_shot.w, s_pp_shot.h, s_pp_shot.w * 8u, &peak))
            VK_LOG("composed HDR frame written to %s (linear, 1.0 = paper white in the swapchain's units; brightest %.3f)\n", p, (double)peak);
        vk_destroy_buffer(&s_pp_shot.b);
        return;
    }
    FILE* f = fopen(s_pp_shot.path, "wb");
    if (f) {
        fprintf(f, "P6\n%u %u\n255\n", s_pp_shot.w, s_pp_shot.h);
        const unsigned char* px = (const unsigned char*)s_pp_shot.b.ptr;
        const size_t n = (size_t)s_pp_shot.w * s_pp_shot.h;
        unsigned char* rgb = (unsigned char*)malloc(n * 3);
        if (rgb) { for (size_t i = 0; i < n; i++) { rgb[i*3] = px[i*4]; rgb[i*3+1] = px[i*4+1]; rgb[i*3+2] = px[i*4+2]; }
                   fwrite(rgb, 1, n * 3, f); free(rgb); }
        fclose(f);
        VK_LOG("composed frame written to %s\n", s_pp_shot.path);
    }
    vk_destroy_buffer(&s_pp_shot.b);
}

/* The plain path: the display image into `r` of the swapchain image, bars
 * cleared to black. */
static void vk_pp_plain(VkImage dst, u32 w, u32 h, const rsx_host_options* o)
{
    int32_t r[4]; vk_pp_rect(o, w, h, r);
    if (r[2] != (int32_t)w || r[3] != (int32_t)h) {
        VkClearColorValue black = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } };
        VkImageSubresourceRange rr = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        pvkCmdClearColorImage(s_vk.cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &rr);
        VkImageMemoryBarrier b = { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = dst, .subresourceRange = rr };
        pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                              0, 0, NULL, 0, NULL, 1, &b);
    }
    VkImageBlit blit = {
        .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .srcOffsets = { { 0, 0, 0 }, { (int32_t)s_vk.width, (int32_t)s_vk.height, 1 } },
        .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .dstOffsets = { { r[0], r[1], 0 }, { r[0] + r[2], r[1] + r[3], 1 } },
    };
    pvkCmdBlitImage(s_vk.cmd, s_vk.color.img, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1, &blit, o->upscale == RSX_UI_UPSCALE_NEAREST ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
}

/* RSX_PP_SHOT=PATH (with RSX_PP_OFFSCREEN): frame RSX_PP_SHOT_AT (default 30) of the offscreen
 * image as a 16-bit PPM of PQ code values (Rust rsx::hdr::pq_ppm), so an HDR frame can be looked
 * at. Waits for the GPU, once. */
static void vk_pp_offscreen_shot(VkImage im, u32 w, u32 h, int out, const char* path)
{
    vk_buffer st = {0};
    const u32 bpp = out == 1 ? 8u : 4u;
    if (vk_begin() || vk_create_host_buffer(&st, (VkDeviceSize)w * h * bpp, VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
        vk_destroy_buffer(&st); return;
    }
    VkImageMemoryBarrier b = { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = im, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
    pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 0, NULL, 0, NULL, 1, &b);
    VkBufferImageCopy region = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                                 .imageExtent = { w, h, 1 } };
    pvkCmdCopyImageToBuffer(s_vk.cmd, im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, st.buf, 1, &region);
    if (!vk_submit_and_wait() && !vk_invalidate(&st)) {
        float peak = 0.0f;
        if (!rsx_hdr_write_pq_ppm(path, (const uint8_t*)st.ptr, w, h, w * bpp, out, &peak))
            VK_LOG("[pp-offscreen] frame written to %s (PQ, %s primaries; brightest %.0f nits)\n", path,
                   out == 2 ? "BT.2020" : "BT.709", (double)peak);
    }
    vk_destroy_buffer(&st);
}

/* RSX_PP_OFFSCREEN=WxH:OUT (Rust rsx::hdr::parse_offscreen): a headless run composes each
 * frame into an offscreen image of that size and kind (sdr, edr or hdr10), as a window's
 * present would, so the presentation pass can be timed in gpu-replay. With RSX_GPU_TIME=1
 * it is submitted on its own between two timestamps and its GPU time is logged every 100
 * frames ("[pp-offscreen]"). A measuring tool: the extra submissions cost the frame. */
static void vk_pp_offscreen(void)
{
    static int out = -2;
    static u32 w, h, n;
    static vk_image img;
    static VkFormat img_fmt;
    static VkQueryPool qp;
    static double sum_ms, max_ms;
    static const char* shot; static u32 shot_at, frames;
    if (out == -2) {
        out = rsx_hdr_offscreen(&w, &h);
        if (out < 0) return;
        shot = getenv("RSX_PP_SHOT");
        { const char* e = getenv("RSX_PP_SHOT_AT"); shot_at = e ? (u32)atoi(e) : 30u; }
        const VkFormat f = out == 2 ? VK_FORMAT_A2B10G10R10_UNORM_PACK32
                         : out == 1 ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_B8G8R8A8_UNORM;
        img_fmt = f;
        if (vk_create_image(&img, f, w, h, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT)) {
            vk_destroy_image(&img); out = -1; return;
        }
        /* RSX_PP_STAMPS=0: no stamps of its own, so the frame isn't split by a wait for them
         * (the whole frame's GPU time then shows the pass's cost). */
        const char* st = getenv("RSX_PP_STAMPS");
        if (s_ts_ns > 0.0 && !(st && *st == '0')) {
            VkQueryPoolCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                          .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
            if (pvkCreateQueryPool(s_vk.device, &qci, NULL, &qp) != VK_SUCCESS) qp = VK_NULL_HANDLE;
        }
        VK_LOG("[pp-offscreen] composing into %ux%u %s%s\n", w, h, out == 2 ? "HDR10" : out == 1 ? "EDR (linear)" : "SDR",
               qp ? ", timed" : " (RSX_GPU_TIME=1 times it)");
    }
    if (out < 0) return;
    s_vk.sc_out = out;
    rsx_host_options o; rsx_host_ui_options(&o);
    /* Stamped in the frame's own batch, behind a full barrier, so the stamps hold only the
     * pass and the GPU is as busy (and clocked) as in a real frame: waiting for the frame
     * first left it idle, which slows the pass that follows. */
    if (vk_begin()) return;
    if (qp) {
        vk_full_barrier();
        pvkCmdResetQueryPool(s_vk.cmd, qp, 0, 2);
        pvkCmdWriteTimestamp(s_vk.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    }
    VkImageMemoryBarrier b = { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img.img, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
    pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 0, NULL, 0, NULL, 1, &b);
    if (vk_pp_compose(img.img, img_fmt, w, h, &o)) vk_pp_plain(img.img, w, h, &o);
    const int shoot = shot && *shot && ++frames == shot_at;
    if (!qp) { if (shoot) vk_pp_offscreen_shot(img.img, w, h, out, shot); return; }
    pvkCmdWriteTimestamp(s_vk.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    if (vk_submit_and_wait()) return;
    uint64_t ts[2];
    if (pvkGetQueryPoolResults(s_vk.device, qp, 0, 2, sizeof ts, ts, sizeof ts[0],
                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) return;
    const double ms = (double)(ts[1] - ts[0]) * s_ts_ns / 1e6;
    sum_ms += ms; if (ms > max_ms) max_ms = ms;
    if (++n % 100u == 0) {
        VK_LOG("[pp-offscreen] %ux%u %s: %.3f ms average, %.3f ms most, over %u frames\n", w, h,
               out == 2 ? "HDR10" : out == 1 ? "EDR" : "SDR", sum_ms / 100.0, max_ms, 100u);
        sum_ms = 0.0; max_ms = 0.0;
    }
    if (shoot) vk_pp_offscreen_shot(img.img, w, h, out, shot);
}

/* Blit the offscreen target into the next swapchain image and present it. */
/* The Presentation setting's present mode among the surface's (rsx_present_mode_pick, Rust:
 * IMMEDIATE for Low latency, FIFO for VSync and Variable refresh, MAILBOX where asked; FIFO
 * when the surface lacks the one wanted). */
static VkPresentModeKHR vk_pick_present_mode(int setting)
{
    VkPresentModeKHR modes[16]; u32 n = 16;
    int have[16]; u32 nh = 0;
    if (pvkGetPhysicalDeviceSurfacePresentModesKHR &&
        pvkGetPhysicalDeviceSurfacePresentModesKHR(s_vk.phys, s_vk.surface, &n, modes) >= 0)
        for (u32 i = 0; i < n && i < 16; i++) have[nh++] = (int)modes[i];
    const VkPresentModeKHR picked = (VkPresentModeKHR)rsx_present_mode_pick(setting, have, nh);
    __atomic_store_n(&g_rsx_present_vsync, rsx_present_mode_limit(), __ATOMIC_RELAXED);   /* the frame-rate cap's menu text */
    VK_LOG("present mode %s for %s%c", picked == VK_PRESENT_MODE_MAILBOX_KHR ? "mailbox" :
           picked == VK_PRESENT_MODE_IMMEDIATE_KHR ? "immediate" : "fifo", rsx_present_mode_token(setting), 10);
    return picked;
}

/* A surface can exist before there is a swapchain, such as when a window
 * opens minimized or the native surface is replaced while hidden. */
static int vk_window_swapchain_ready(u32 swap_gen)
{
    if (!s_vk.windowed) return 0;
    if (swap_gen != s_pp.swap_gen) {
        s_pp.swap_gen = swap_gen;
        vk_swapchain_lost();
    } else if (s_vk_win_minimized) {
        VkSurfaceCapabilitiesKHR caps;
        const VkResult r = pvkGetPhysicalDeviceSurfaceCapabilitiesKHR(s_vk.phys, s_vk.surface, &caps);
        if (r == VK_ERROR_SURFACE_LOST_KHR) { vk_surface_lost(); return 0; }
        if (r != VK_SUCCESS || !caps.currentExtent.width || !caps.currentExtent.height) return 0;
        vk_swapchain_lost();
    }
    return s_vk.windowed && !s_vk_win_minimized && s_vk.swapchain;
}

/* Where the window present spends its time, for vk_eng_present's slow-present
 * line: acquire, compose + submit (the batch, which can wait for an earlier
 * frame), queue present. */
static unsigned long long s_pw_acq, s_pw_sub, s_pw_qp, s_pw_ui, s_pw_blit;

static vk_acquire_sync* vk_present_prepare_acquire(void)
{
    vk_acquire_sync* acquire = &s_vk.acquire;
    if (s_bt.ready) {
        vk_bt_slot* slot = &s_bt.s[s_bt.cur];
        /* Complete the previous submission's semaphore wait before passing
         * this slot's semaphore to vkAcquireNextImageKHR again. */
        if (vk_bt_wait_slot(slot)) return NULL;
        acquire = &slot->acquire;
    }
    if (vk_present_wait_acquire(acquire)) return NULL;
    if (!acquire->semaphore) {
        VkSemaphoreCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        VkSemaphore semaphore;
        if (pvkCreateSemaphore(s_vk.device, &ci, NULL, &semaphore) != VK_SUCCESS) {
            VK_LOG("acquire semaphore creation failed\n"); return NULL;
        }
        acquire->semaphore = semaphore;
    }
    if (!acquire->done) {
        VkFenceCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        VkFence fence;
        if (pvkCreateFence(s_vk.device, &ci, NULL, &fence) != VK_SUCCESS) {
            VK_LOG("acquire fence creation failed\n"); return NULL;
        }
        acquire->done = fence;
    }
    if (pvkResetFences(s_vk.device, 1, &acquire->done) != VK_SUCCESS) {
        VK_LOG("acquire fence reset failed\n"); return NULL;
    }
    return acquire;
}

/* A failed recording or submit can leave a signaled semaphore and an
 * acquired image. Discard the recording and retire that swapchain. */
static void vk_present_abandon(vk_acquire_sync* acquire)
{
    if (vk_present_wait_acquire(acquire)) return;
    pvkDeviceWaitIdle(s_vk.device);
    if (s_bt.ready) {
        s_bt.recording = 0;
        s_bt.in_pass = 0;
        pvkResetCommandBuffer(s_bt.s[s_bt.cur].cmd, 0);
        if (s_bt.s[s_bt.cur].pre_open) { pvkResetCommandBuffer(s_bt.s[s_bt.cur].pre, 0); s_bt.s[s_bt.cur].pre_open = 0; }
    } else {
        pvkResetCommandBuffer(s_vk.cmd, 0);
    }
    if (s_pp_shot.pending) {
        vk_destroy_buffer(&s_pp_shot.b);
        s_pp_shot.pending = 0;
    }
    vk_surface_lost();
}

static void vk_present_window(void)
{
    extern unsigned long long ps3_qpc_us(void);
    s_pw_acq = s_pw_sub = s_pw_qp = 0;
    if (SDL_AtomicGet(&s_present_fatal) || !s_vk.windowed) return;
    rsx_host_options opt; rsx_host_ui_options(&opt);
    if (!vk_window_swapchain_ready(opt.swap_gen)) {
        /* Guest rendering and fences must keep progressing without a window image. */
        if (s_bt.ready) vk_bt_submit(0, VK_NULL_HANDLE, VK_NULL_HANDLE);
        return;
    }

#ifdef __ANDROID__
    /* Android: the frame's drawing goes to the GPU now, before the swapchain
     * image is acquired; only the copy onto that image waits for it. Gated on
     * the acquire, the whole frame waited for the compositor to hand an image
     * back. */
    if (s_bt.ready && s_bt.recording) vk_bt_submit(0, VK_NULL_HANDLE, VK_NULL_HANDLE);
#endif
    vk_acquire_sync* acquire = vk_present_prepare_acquire();
    if (!acquire) return;
    u32 idx = 0;
    unsigned long long pw0 = ps3_qpc_us();
    VkResult r = pvkAcquireNextImageKHR(s_vk.device, s_vk.swapchain, UINT64_MAX,
                                        acquire->semaphore, acquire->done, &idx);
    s_pw_acq = ps3_qpc_us() - pw0; pw0 += s_pw_acq;
    if (r == VK_ERROR_OUT_OF_DATE_KHR) { vk_swapchain_lost(); return; }
    if (r == VK_ERROR_SURFACE_LOST_KHR) { vk_surface_lost(); return; }
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
        VK_LOG("vkAcquireNextImageKHR failed (VkResult %d)\n", (int)r); return;
    }

    acquire->pending = 1;
    if (vk_begin()) { vk_present_abandon(acquire); return; }
    vk_barrier_image(s_vk.color.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    VkImageMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = s_vk.sc_images[idx], .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 0, NULL, 0, NULL, 1, &b);
    if (vk_pp_compose(s_vk.sc_images[idx], s_vk.sc_rt ? s_vk.sc_fmt : VK_FORMAT_UNDEFINED,
                      s_vk.sc_extent.width, s_vk.sc_extent.height, &opt))
        vk_pp_plain(s_vk.sc_images[idx], s_vk.sc_extent.width, s_vk.sc_extent.height, &opt);
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = 0;
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                          0, 0, NULL, 0, NULL, 1, &b);
    if (s_bt.ready) {
        /* The frame's batch goes to the GPU here, gated on the acquire and
         * signalling the present -- no CPU wait. */
        if (vk_bt_submit(0, acquire->semaphore, s_vk.sc_done[idx])) {
            VK_LOG("vkQueueSubmit (window) failed\n"); vk_present_abandon(acquire); return;
        }
    } else {
        if (pvkEndCommandBuffer(s_vk.cmd) != VK_SUCCESS) {
            VK_LOG("vkEndCommandBuffer failed\n"); vk_present_abandon(acquire); return;
        }
        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1, .pWaitSemaphores = &acquire->semaphore,
            .pWaitDstStageMask = &wait_stage,
            .commandBufferCount = 1, .pCommandBuffers = &s_vk.cmd,
            .signalSemaphoreCount = 1, .pSignalSemaphores = &s_vk.sc_done[idx],
        };
        if (pvkResetFences(s_vk.device, 1, &s_vk.fence) != VK_SUCCESS ||
            pvkQueueSubmit(s_vk.queue, 1, &si, s_vk.fence) != VK_SUCCESS) {
            VK_LOG("window submission failed\n"); vk_present_abandon(acquire); return;
        }
        VkResult finished = pvkWaitForFences(s_vk.device, 1, &s_vk.fence, VK_TRUE, UINT64_MAX);
        if (finished != VK_SUCCESS) {
            vk_device_lost_report(finished);
            VK_LOG("window submission completion failed (VkResult %d); requesting game process exit\n", (int)finished);
            SDL_AtomicSet(&s_present_fatal, 1);
            return;
        }
    }

    VkPresentInfoKHR pi = {
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1, .pWaitSemaphores = &s_vk.sc_done[idx],
        .swapchainCount = 1, .pSwapchains = &s_vk.swapchain, .pImageIndices = &idx,
    };
    s_pw_sub = ps3_qpc_us() - pw0; pw0 += s_pw_sub;
    r = pvkQueuePresentKHR(s_vk.queue, &pi);
    s_pw_qp = ps3_qpc_us() - pw0;
    vk_pp_flush_shot();
    vk_pp_flush_photo();
    if (r == VK_ERROR_OUT_OF_DATE_KHR) vk_swapchain_lost();
    else if (r == VK_ERROR_SURFACE_LOST_KHR) vk_surface_lost();
    else if (r == VK_SUBOPTIMAL_KHR) vk_swapchain_suboptimal();
    else if (r != VK_SUCCESS) VK_LOG("vkQueuePresentKHR failed (VkResult %d)\n", (int)r);
}

/* PS3RECOMP_VK_DUMP_EVERY=<n> keeps only every n-th present -- what a long
 * headless boot needs to show how far it got, rather than only where it ended
 * -- and PS3RECOMP_VK_DUMP_GATE=<file> only while that file exists (a short
 * window of every frame, e.g. one animation, without dumping the boot).
 * 1 if present number `n` (counting from 1) is one the dump keeps. */
static long vk_dump_every(void)
{
    static long s_every = -1;
    if (s_every < 0) { const char* e = getenv("PS3RECOMP_VK_DUMP_EVERY");
                       s_every = e ? atol(e) : 1; if (s_every < 1) s_every = 1; }
    return s_every;
}
static int vk_dump_wanted(u32 n)
{
    if ((n - 1) % (u32)vk_dump_every()) return 0;
    static const char* gate = (const char*)1;
    if (gate == (const char*)1) gate = getenv("PS3RECOMP_VK_DUMP_GATE");
    if (gate) { FILE* gf = fopen(gate, "rb"); if (!gf) return 0; fclose(gf); }
    return 1;
}

static void vk_dump_ppm(const unsigned char* rgba)
{
    /* A path with a printf conversion ("frame_%04u.ppm") writes numbered
     * frames instead of overwriting one file. The present path already asked
     * vk_dump_wanted before reading this frame back. */
    const long s_every = vk_dump_every();
    char path[512];
    if (strchr(s_vk.dump_path, '%'))
        snprintf(path, sizeof path, s_vk.dump_path, (unsigned)(s_vk.presented / (u32)s_every));
    else
        snprintf(path, sizeof path, "%s", s_vk.dump_path);
    FILE* f = fopen(path, "wb");
    if (!f) { VK_LOG("cannot open %s for the frame dump\n", s_vk.dump_path); return; }
    fprintf(f, "P6\n%u %u\n255\n", s_vk.width, s_vk.height);
    /* One write: a call per pixel made each dump a ~170 ms hitch. */
    const size_t px = (size_t)s_vk.width * s_vk.height;
    unsigned char* rgb = (unsigned char*)malloc(px * 3);
    if (rgb) {
        for (size_t i = 0; i < px; i++) { rgb[i * 3] = rgba[i * 4]; rgb[i * 3 + 1] = rgba[i * 4 + 1]; rgb[i * 3 + 2] = rgba[i * 4 + 2]; }
        fwrite(rgb, 1, px * 3, f);
        free(rgb);
    } else {
        for (size_t i = 0; i < px; i++) fwrite(rgba + i * 4, 1, 3, f);
    }
    fclose(f);
}

/* ---------------------------------------------------------------------------
 * Host overlay: on-screen touch controls (touch_controls.h)
 *
 * Drawn into the offscreen frame just before it is presented, with its own
 * tiny alpha-blended pipeline: position (Vulkan NDC) + colour per vertex,
 * geometry built on the CPU each frame from the shared layout.
 * -------------------------------------------------------------------------*/
typedef struct { float x, y, r, g, b, a; } vk_ov_vtx;
static struct {
    VkShaderModule vs, fs;
    VkPipelineLayout layout;
    VkPipeline pipe;
    int failed;
    vk_ov_vtx* v; u32 n, cap;
    float sx, sy;          /* NDC per pixel */
    float ax;              /* x squash so circles stay round on the screen */
} s_ov;

static void ov_push(float px, float py, const float c[4])
{
    if (s_ov.n == s_ov.cap) {
        u32 cap = s_ov.cap ? s_ov.cap * 2 : 4096;
        vk_ov_vtx* nv = (vk_ov_vtx*)realloc(s_ov.v, cap * sizeof *nv);
        if (!nv) return;
        s_ov.v = nv; s_ov.cap = cap;
    }
    s_ov.v[s_ov.n++] = (vk_ov_vtx){ px * s_ov.sx - 1.0f, py * s_ov.sy - 1.0f, c[0], c[1], c[2], c[3] };
}
static void ov_tri(float x0, float y0, float x1, float y1, float x2, float y2, const float c[4])
{ ov_push(x0, y0, c); ov_push(x1, y1, c); ov_push(x2, y2, c); }
static void ov_quad(float x0, float y0, float x1, float y1, float x2, float y2, float x3, float y3, const float c[4])
{ ov_tri(x0, y0, x1, y1, x2, y2, c); ov_tri(x0, y0, x2, y2, x3, y3, c); }
/* Ellipse (rx already squashed by the caller via s_ov.ax). */
static void ov_disc(float cx, float cy, float rx, float ry, const float c[4])
{
    const int N = 28;
    for (int i = 0; i < N; i++) {
        float a0 = 6.2831853f * i / N, a1 = 6.2831853f * (i + 1) / N;
        ov_tri(cx, cy, cx + cosf(a0) * rx, cy + sinf(a0) * ry, cx + cosf(a1) * rx, cy + sinf(a1) * ry, c);
    }
}
static void ov_ring(float cx, float cy, float rx, float ry, float t, const float c[4])
{
    const int N = 28;
    for (int i = 0; i < N; i++) {
        float a0 = 6.2831853f * i / N, a1 = 6.2831853f * (i + 1) / N;
        float c0 = cosf(a0), s0 = sinf(a0), c1 = cosf(a1), s1 = sinf(a1);
        float ix = rx - t * s_ov.ax, iy = ry - t;
        ov_quad(cx + c0 * ix, cy + s0 * iy, cx + c0 * rx, cy + s0 * ry,
                cx + c1 * rx, cy + s1 * ry, cx + c1 * ix, cy + s1 * iy, c);
    }
}
static void ov_line(float x0, float y0, float x1, float y1, float w, const float c[4])
{
    /* Thickness in screen pixels: perpendicular computed in unsquashed space. */
    float dx = (x1 - x0) / s_ov.ax, dy = y1 - y0, l = sqrtf(dx * dx + dy * dy);
    if (l <= 0.0f) return;
    float nx = -dy / l * w * 0.5f * s_ov.ax, ny = dx / l * w * 0.5f;
    ov_quad(x0 + nx, y0 + ny, x1 + nx, y1 + ny, x1 - nx, y1 - ny, x0 - nx, y0 - ny, c);
}

/* A shoulder or stick-click name (L1, R2, L3...) in strokes, centred at (cx, cy),
 * h pixels tall, as the controller prints it. Each glyph is polylines in a
 * 0.8 x 1 box, a run of points ending at -1, the glyph at -2. */
static const float k_ov_glyph_L[] = { 0, 0, 0, 1, .8f, 1, -1, -2 };
static const float k_ov_glyph_R[] = { 0, 1, 0, 0, .6f, 0, .8f, .15f, .8f, .35f, .6f, .5f, 0, .5f, -1, .35f, .5f, .8f, 1, -1, -2 };
static const float k_ov_glyph_1[] = { .15f, .2f, .45f, 0, .45f, 1, -1, -2 };
static const float k_ov_glyph_2[] = { 0, .2f, .15f, 0, .65f, 0, .8f, .15f, .8f, .4f, 0, 1, .8f, 1, -1, -2 };
static const float k_ov_glyph_3[] = { 0, 0, .8f, 0, .35f, .42f, .6f, .42f, .8f, .6f, .8f, .85f, .65f, 1, 0, 1, -1, -2 };
static void ov_label(float cx, float cy, float h, float lw, const char* s, const float c[4])
{
    const float adv = 1.2f * h * s_ov.ax, gw = .8f * h * s_ov.ax;
    const int n = (int)strlen(s);
    float x = cx - (adv * (float)(n - 1) + gw) * 0.5f;
    const float y = cy - h * 0.5f;
    for (int i = 0; i < n; i++, x += adv) {
        const float* g = s[i] == 'L' ? k_ov_glyph_L : s[i] == 'R' ? k_ov_glyph_R : s[i] == '1' ? k_ov_glyph_1
                       : s[i] == '2' ? k_ov_glyph_2 : s[i] == '3' ? k_ov_glyph_3 : NULL;
        if (!g) continue;
        while (g[0] != -2.0f) {
            for (; g[2] != -1.0f; g += 2)
                ov_line(x + g[0] * h * s_ov.ax, y + g[1] * h, x + g[2] * h * s_ov.ax, y + g[3] * h, lw, c);
            g += 3;
        }
    }
}

static int vk_overlay_pipeline(void)
{
    if (s_ov.pipe) return 0;
    if (s_ov.failed || !s_vk.render_pass) return -1;
    s_ov.failed = 1;
    if (vk_create_shader(rsx_vk_overlay_vert_spv, sizeof rsx_vk_overlay_vert_spv, &s_ov.vs) ||
        vk_create_shader(rsx_vk_overlay_frag_spv, sizeof rsx_vk_overlay_frag_spv, &s_ov.fs)) return -1;
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    VK_CHECK(pvkCreatePipelineLayout(s_vk.device, &plci, NULL, &s_ov.layout), "vkCreatePipelineLayout(overlay)");
    VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = s_ov.vs, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = s_ov.fs, .pName = "main" },
    };
    VkVertexInputBindingDescription vb = { 0, sizeof(vk_ov_vtx), VK_VERTEX_INPUT_RATE_VERTEX };
    VkVertexInputAttributeDescription va[2] = {
        { 0, 0, VK_FORMAT_R32G32_SFLOAT,       0 },
        { 1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 8 },
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vb,
        .vertexAttributeDescriptionCount = 2, .pVertexAttributeDescriptions = va };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
    VkPipelineViewportStateCreateInfo vp = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .scissorCount = 1 };
    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
    VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    VkPipelineColorBlendAttachmentState cba = {
        .blendEnable = VK_TRUE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA, .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .colorBlendOp = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO, .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
        .alphaBlendOp = VK_BLEND_OP_ADD, .colorWriteMask = 0xF };
    VkPipelineColorBlendStateCreateInfo cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &cba };
    VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dy = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2, .pDynamicStates = dyn };
    VkGraphicsPipelineCreateInfo gci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = stages, .pVertexInputState = &vi,
        .pInputAssemblyState = &ia, .pViewportState = &vp, .pRasterizationState = &rs,
        .pMultisampleState = &ms, .pDepthStencilState = &ds, .pColorBlendState = &cb,
        .pDynamicState = &dy, .layout = s_ov.layout, .renderPass = s_vk.render_pass, .subpass = 0 };
    VK_CHECK((s_vkc[5]++, pvkCreateGraphicsPipelines(s_vk.device, VK_NULL_HANDLE, 1, &gci, NULL, &s_ov.pipe)),
             "vkCreateGraphicsPipelines(overlay)");
    s_ov.failed = 0;
    return 0;
}

static void vk_overlay_build(void)
{
    const float W = (float)s_vk.width, H = (float)s_vk.height;
    /* The frame's shape on the screen -- the aspect setting's, between bars, or
     * the whole screen (stretched): a button is round only in the shape it is
     * shown at. A near-square foldable or a 20:9 phone is not 16:9. The touch
     * hit test gets the same rectangle, so a tap lands where it is drawn. */
    float shown = W / H;
    if (s_vk.windowed && s_vk.sc_extent.width && s_vk.sc_extent.height) {
        rsx_host_options o; rsx_host_ui_options(&o);
        const float sw = (float)s_vk.sc_extent.width, sh = (float)s_vk.sc_extent.height;
        int32_t r[4]; vk_pp_rect(&o, s_vk.sc_extent.width, s_vk.sc_extent.height, r);
        if (r[2] > 0 && r[3] > 0) {
            shown = (float)r[2] / (float)r[3];
            touch_controls_set_frame((float)r[0] / sw, (float)r[1] / sh,
                                     (float)(r[0] + r[2]) / sw, (float)(r[1] + r[3]) / sh, shown);
        }
    }
    s_ov.n = 0;
    s_ov.sx = 2.0f / W; s_ov.sy = 2.0f / H;
    s_ov.ax = (W / H) / shown;
    const tc_button* L; const int n = touch_controls_layout(&L);
    const int icons = s_touch_icons_shown && !s_vk.dump_path;
    /* Buttons and stick from the same touch update. */
    uint32_t pressed; int st_act; float st_ax, st_ay, st_tx, st_ty;
    touch_controls_shown(&pressed, &st_act, &st_ax, &st_ay, &st_tx, &st_ty);
    /* APH_TOUCH_OPACITY fades all of it (touch_controls.h). */
    const float op = touch_controls_opacity();
    const float fill[4]  = { 0.0f, 0.0f, 0.0f, 0.22f * op };
    const float fillp[4] = { 1.0f, 1.0f, 1.0f, 0.35f * op };
    const float edge[4]  = { 1.0f, 1.0f, 1.0f, 0.50f * op };
    const float glyph[4] = { 1.0f, 1.0f, 1.0f, 0.80f * op };
    const float c_cross[4] = { 0.49f, 0.66f, 1.00f, 0.90f * op }, c_circle[4] = { 1.00f, 0.42f, 0.42f, 0.90f * op };
    const float c_square[4] = { 0.95f, 0.61f, 0.88f, 0.90f * op }, c_tri[4] = { 0.44f, 0.88f, 0.71f, 0.90f * op };
    for (int i = 0; i < n; i++) {
        const tc_button* k = &L[i];
        const float cx = k->x * W, cy = k->y * H, ry = k->r * H, rx = ry * s_ov.ax;
        const int on = (pressed >> i) & 1u;
        const float t = ry * 0.08f;
        if (k->shape == TC_SHAPE_STICK) {
            const int act = st_act; const float ax = st_ax, ay = st_ay, tx = st_tx, ty = st_ty;
            float bx = act ? ax * W : cx, by = act ? ay * H : cy;
            ov_disc(bx, by, rx, ry, fill);
            ov_ring(bx, by, rx, ry, t, edge);
            float kx = act ? tx * W : bx, ky = act ? ty * H : by;
            float lim = ry * 0.85f, dx = (kx - bx) / s_ov.ax, dy = ky - by, d = sqrtf(dx * dx + dy * dy);
            if (d > lim) { kx = bx + dx / d * lim * s_ov.ax; ky = by + dy / d * lim; }
            ov_disc(kx, ky, rx * 0.45f, ry * 0.45f, act ? fillp : edge);
            continue;
        }
        /* A button with a picture: the host UI draws it over the frame
         * (rsx_host_ui_touch_icon), when the last composed frame did. A frame
         * dump reads the frame before that, so it keeps the shapes. */
        if (icons && touch_controls_icon(k) >= 0) continue;
        float erx = (k->shape == TC_SHAPE_PILL) ? rx * 1.7f : rx;
        ov_disc(cx, cy, erx, ry, on ? fillp : fill);
        ov_ring(cx, cy, erx, ry, t, edge);
        const float g = ry * 0.45f, gx = g * s_ov.ax, lw = ry * 0.14f;
        switch (k->shape) {
        case TC_SHAPE_CROSS:
            ov_line(cx - gx, cy - g, cx + gx, cy + g, lw, c_cross);
            ov_line(cx - gx, cy + g, cx + gx, cy - g, lw, c_cross); break;
        case TC_SHAPE_CIRCLE:
            ov_ring(cx, cy, gx, g, lw, c_circle); break;
        case TC_SHAPE_SQUARE:
            ov_line(cx - gx, cy - g, cx + gx, cy - g, lw, c_square); ov_line(cx + gx, cy - g, cx + gx, cy + g, lw, c_square);
            ov_line(cx + gx, cy + g, cx - gx, cy + g, lw, c_square); ov_line(cx - gx, cy + g, cx - gx, cy - g, lw, c_square); break;
        case TC_SHAPE_TRIANGLE:
            ov_line(cx, cy - g, cx + gx, cy + g * 0.8f, lw, c_tri); ov_line(cx + gx, cy + g * 0.8f, cx - gx, cy + g * 0.8f, lw, c_tri);
            ov_line(cx - gx, cy + g * 0.8f, cx, cy - g, lw, c_tri); break;
        case TC_SHAPE_UP:    ov_tri(cx, cy - g, cx + gx, cy + g * 0.6f, cx - gx, cy + g * 0.6f, glyph); break;
        case TC_SHAPE_DOWN:  ov_tri(cx, cy + g, cx - gx, cy - g * 0.6f, cx + gx, cy - g * 0.6f, glyph); break;
        case TC_SHAPE_LEFT:  ov_tri(cx - gx, cy, cx + gx * 0.6f, cy - g, cx + gx * 0.6f, cy + g, glyph); break;
        case TC_SHAPE_RIGHT: ov_tri(cx + gx, cy, cx - gx * 0.6f, cy + g, cx - gx * 0.6f, cy - g, glyph); break;
        case TC_SHAPE_PILL: {
            /* L1 L2 R1 R2 L3 R3 by name, 1 bar = SELECT, play triangle =
             * START, 3 short bars = the settings menu (mask 0: no pad button). */
            if (k->mask == 0) {
                for (int j = -1; j <= 1; j++) ov_line(cx - gx * 0.9f, cy + g * 0.45f * j, cx + gx * 0.9f, cy + g * 0.45f * j, lw, glyph);
                break; }
            if (k->mask == 0x0008u) { ov_tri(cx - gx * 0.6f, cy - g * 0.7f, cx + gx * 0.8f, cy, cx - gx * 0.6f, cy + g * 0.7f, glyph); break; }
            /* The shoulders and stick clicks by name, as on the controller. */
            /* CELL_PAD_CTRL_*: L1 0x0400, L2 0x0100, R1 0x0800, R2 0x0200, L3 0x0002, R3 0x0004 */
            const char* name = k->mask == 0x0400u ? "L1" : k->mask == 0x0100u ? "L2"
                             : k->mask == 0x0800u ? "R1" : k->mask == 0x0200u ? "R2"
                             : k->mask == 0x0002u ? "L3" : k->mask == 0x0004u ? "R3" : NULL;
            if (name) { ov_label(cx, cy, g * 1.5f, lw * 0.8f, name, glyph); break; }
            ov_line(cx - gx * 1.2f, cy, cx + gx * 1.2f, cy, lw, glyph);   /* SELECT */
            break; }
        default: break;
        }
    }
}

/* Record the overlay into the open batch, over s_vk.color. */
static void vk_overlay_draw(void)
{
    if (!s_bt.ready || !touch_controls_active() || vk_overlay_pipeline()) return;
    vk_overlay_build();
    if (!s_ov.n) return;
    if (vk_begin() || vk_main_fb()) return;
    VkDeviceSize off = 0;
    void* dst = vk_bt_alloc((VkDeviceSize)s_ov.n * sizeof(vk_ov_vtx), 16, &off);
    if (!dst) return;
    memcpy(dst, s_ov.v, (size_t)s_ov.n * sizeof(vk_ov_vtx));
    VkRenderPassBeginInfo rbi = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                                  .renderPass = s_vk.render_pass, .framebuffer = s_vk.framebuffer,
                                  .renderArea = { { 0, 0 }, { s_vk.width, s_vk.height } } };
    pvkCmdBeginRenderPass(s_vk.cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    pvkCmdBindPipeline(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_ov.pipe);
    s_vk_foreign_bind = 1;   /* the batched path's cached binds are gone */
    VkViewport vp = { 0.0f, 0.0f, (float)s_vk.width, (float)s_vk.height, 0.0f, 1.0f };
    VkRect2D sc = { { 0, 0 }, { s_vk.width, s_vk.height } };
    pvkCmdSetViewport(s_vk.cmd, 0, 1, &vp);
    pvkCmdSetScissor(s_vk.cmd, 0, 1, &sc);
    pvkCmdBindVertexBuffers(s_vk.cmd, 0, 1, &s_bt.s[s_bt.cur].arena.buf, &off);
    pvkCmdDraw(s_vk.cmd, s_ov.n, 1, 0, 0);
    pvkCmdEndRenderPass(s_vk.cmd);
}

static void vk_target_axes(float k[2]);
static void vk_reshape_check(void);
static void vk_cb_present_frame(void);
static void vk_cb_present(void* ud, u32 buffer_id)
{
    (void)ud; (void)buffer_id;
    vk_cb_present_frame();
    if (s_vk.device) vk_reshape_check();   /* after the frame went: nothing recorded refers to the old images */
}
static int vk_frame_hold(void);
static void vk_cb_present_frame(void)
{
    if (!s_vk.device) return;
    if (s_ts_ns > 0.0) { rsx_gpu_time_frame(); vk_ptrace_frame(); }
    extern unsigned long long ps3_qpc_us(void);
    const unsigned long long ui0 = ps3_qpc_us();
    rsx_host_ui_on_present();
    { rsx_host_options o; rsx_host_ui_options(&o);
      if (o.sampler_gen != s_pp.sampler_gen) { s_pp.sampler_gen = o.sampler_gen; vk_apply_filter_options(&o); } }
    vk_overlay_draw();
    const int hold = vk_frame_hold();
    if (!s_vk.windowed) {
        vk_pp_offscreen();   /* RSX_PP_OFFSCREEN: the presentation pass, headless */
        vk_pp_flush_shot();  /* what the pass recorded a copy of: a windowed run does this after its present */
        vk_pp_flush_photo();
    }
    s_pw_ui = ps3_qpc_us() - ui0;

    /* Read the frame back only when someone will look at the pixels: the PPM
     * dump (on the presents it keeps) or a headless run's centre-pixel check.
     * A windowed frame goes straight to the swapchain with no CPU wait. The
     * gate is asked once per present: closing it while this frame is read
     * back must not drop a frame already chosen and paid for. */
    const int dump_this = s_vk.dump_path && vk_dump_wanted(s_vk.presented + 1);
    const int output_this = rsx_frame_output_wanted();   /* GPU capture or replay (rsx_capture.h) */
    if (s_bt.ready && !output_this) {
        /* The gate counts too: a headless run sets the dump path for its
         * captures and opens the gate only around them, and reading every
         * frame back for a dump that is then skipped held the GPU and this
         * thread in step on every present. */
        if (!dump_this && (s_vk.windowed || s_vk.dump_path)) {
            s_vk.presented++;
            s_g.last_draws = s_g.draws;
            s_g.draws = 0;
            if (s_vk.windowed && !hold) vk_present_window();
            else vk_bt_submit(0, VK_NULL_HANDLE, VK_NULL_HANDLE);
            return;
        }
    }

    /* Made by the first frame read back: a windowed game never reads one (15 MB at 2x). */
    if (!s_vk.readback.buf && vk_create_host_buffer(&s_vk.readback, (VkDeviceSize)s_vk.width * s_vk.height * 4u,
                                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
        vk_destroy_buffer(&s_vk.readback); return;
    }
    if (vk_begin()) return;
    vk_barrier_image(s_vk.color.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    VkBufferImageCopy region = {
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageExtent = { s_vk.width, s_vk.height, 1 },
    };
    pvkCmdCopyImageToBuffer(s_vk.cmd, s_vk.color.img, VK_IMAGE_LAYOUT_GENERAL,
                            s_vk.readback.buf, 1, &region);
    VkBufferMemoryBarrier host = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = s_vk.readback.buf, .offset = 0, .size = VK_WHOLE_SIZE,
    };
    pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                          0, 0, NULL, 1, &host, 0, NULL);
    if (vk_submit_and_wait()) return;

    vk_invalidate(&s_vk.readback);
    const unsigned char* px = (const unsigned char*)s_vk.readback.ptr;
    size_t c = ((size_t)(s_vk.height / 2) * s_vk.width + s_vk.width / 2) * 4;
    s_vk.last_center = ((u32)px[c] << 16) | ((u32)px[c + 1] << 8) | (u32)px[c + 2];
    s_vk.presented++;
    s_g.last_draws = s_g.draws;
    s_g.draws = 0;
    if (dump_this) vk_dump_ppm(px);
    if (output_this) rsx_frame_output(px, s_vk.width, s_vk.height, s_vk.width * 4u);
    if (!hold) vk_present_window();
}

/* ---------------------------------------------------------------------------
 * Register-file draw engine backend (rsx_draw_engine.h)
 *
 * The path the Metal backend takes: the shared engine walks the register
 * file, owns surfaces, texture caching, vertex compaction and pipeline keys,
 * and drives this backend through rsx_draw_backend. Selected with
 * PS3RECOMP_RSX_ENGINE=dispatch; only one of the two paths is registered at a
 * time, since the FIFO walker feeds both and would record every draw twice.
 *
 * Every operation is still one synchronous submission, so submit_and_wait has
 * nothing left to do by the time the engine calls it -- which is exactly the
 * contract it asks for (staging is free to reuse on return).
 *
 * Stage E1: colour and depth targets, clears, present and readback.
 * Pipelines, draws and textures are the next stages; until then
 * pipeline_create reports 0, which the engine caches as "cannot build".
 * -------------------------------------------------------------------------*/
#ifdef __ANDROID__
#define VK_ENG_MAX_OBJ 32768         /* the engine's texture cache is 16384, plus targets, depth, views */
#else
#define VK_ENG_MAX_OBJ 65536         /* the engine's texture cache is 32768, plus targets, depth, views */
#endif

enum { VK_ENG_FREE = 0, VK_ENG_COLOR, VK_ENG_DEPTH, VK_ENG_TEXTURE, VK_ENG_VIEW };

typedef struct vk_eng_obj {
    u8       kind;
    u8       lazy;                   /* COLOR: no image yet (vk_eng_color_back) */
    VkFormat fmt;
    u32      bpp;                    /* bytes per texel, 0 for depth     */
    u32      w, h;                   /* the image's own size                */
    u32      lw, lh;                 /* the guest's: w,h / APH_RES_SCALE for
                                        targets and their snapshots         */
    float    sc;                     /* DEPTH and its snapshots: the scale it is drawn
                                        at when not the scene's (a shadow map's), else 0 */
    vk_image im;                     /* a VIEW owns only im.view            */
    u32      block;                  /* bytes per 4x4 block, 0 = not BC     */
    u32      surface, remap, rsx_fmt;/* VIEW: what it is a view of          */
    u8       cube;                   /* TEXTURE: six layers, a CUBE view   */
    u32      views;                  /* COLOR: its first VIEW, 0 = none     */
    u32      next_view;              /* VIEW: the next view of its surface  */
    u32      spare;                  /* DEPTH: the snapshot at the other size it is read at */
    u32      zalias;                 /* DEPTH: its depth read in place (vk_eng_zdirect), 0 = none */
    u32      zsrc;                   /* TEXTURE: the DEPTH it reads in place; owns only im.view */
    VkImage  zimg;                   /* TEXTURE (zsrc): that depth's image the view was made of */
    u8       zcopy_ok;               /* DEPTH: `surface` holds its depth as of the last snapshot request */
    u8       pclr;                   /* COLOR, DEPTH: a clear waits for the next pass (vk_pclr_flush) */
    /* DEPTH: whether its stencil matters (vk_sten_use). 0: every texel holds sten_val as far as any
     * reader can tell -- passes neither load nor store the stencil, and the first draw that tests
     * or writes it gets sten_val back first through a waiting clear. */
    u8       sten_live, sten_val;
    u8       st_unread;              /* pass stats: a pass stored it and nothing has read it since */
    VkImageAspectFlags pasp;         /* the waiting clear's aspects, */
    VkClearValue pcv;                /* and its value */
    u32      use_epoch;              /* TEXTURE: the last batch (s_bt.epoch) a draw sampled it in */
    u32      mat[3];                 /* TEXTURE: its material maps (vk_eng_texture_maps), 0 = none */
    /* COLOR, DEPTH, by aspect (colour or depth, stencil): outside the dirty extent, which
     * passes and transfers have written since, the image holds full_cv (full_ok) -- what
     * lets a clear ride a pass that covers only part of the image (vk_pclr_fits). */
    u8       full_ok[2];
    u32      dirty_w[2], dirty_h[2];
    VkClearValue full_cv;
} vk_eng_obj;

static vk_eng_obj s_eobj[VK_ENG_MAX_OBJ];
/* RSX_ENG_STATS: calls that return something the engine waits on. */
static unsigned long long s_sync_calls[11];


/* Defined with the E2 pipeline state further down. */
static void vk_eng_drop_framebuffers(void);
static void vk_eng_drop_framebuffers_using(u32 handle);
static void vk_eng2_shutdown(void* user);

static struct {
    u32 rt[RSX_BE_MAX_COLOR_TARGETS], nrt, depth;
} s_eng_bound;

static VkFormat vk_eng_format(rsx_be_format f, u32* bpp)
{
    switch (f) {
    case RSX_BE_FMT_R8:            *bpp = 1;  return VK_FORMAT_R8_UNORM;
    case RSX_BE_FMT_R8G8:          *bpp = 2;  return VK_FORMAT_R8G8_UNORM;
    case RSX_BE_FMT_R8G8B8A8:      *bpp = 4;  return VK_FORMAT_R8G8B8A8_UNORM;
    case RSX_BE_FMT_R16:           *bpp = 2;  return VK_FORMAT_R16_UNORM;
    case RSX_BE_FMT_R16G16:        *bpp = 4;  return VK_FORMAT_R16G16_UNORM;
    case RSX_BE_FMT_R16G16F:       *bpp = 4;  return VK_FORMAT_R16G16_SFLOAT;
    case RSX_BE_FMT_R16G16B16A16F: *bpp = 8;  return VK_FORMAT_R16G16B16A16_SFLOAT;
    case RSX_BE_FMT_R32F:          *bpp = 4;  return VK_FORMAT_R32_SFLOAT;
    case RSX_BE_FMT_R32G32B32A32F: *bpp = 16; return VK_FORMAT_R32G32B32A32_SFLOAT;
    case RSX_BE_FMT_BC1:           *bpp = 8;  return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;  /* per block */
    case RSX_BE_FMT_BC2:           *bpp = 16; return VK_FORMAT_BC2_UNORM_BLOCK;
    case RSX_BE_FMT_BC3:           *bpp = 16; return VK_FORMAT_BC3_UNORM_BLOCK;
    case RSX_BE_FMT_BC5:           *bpp = 16; return VK_FORMAT_BC5_UNORM_BLOCK;
    case RSX_BE_FMT_BC7:           *bpp = 16; return VK_FORMAT_BC7_UNORM_BLOCK;
    case RSX_BE_FMT_ASTC_4X4:      *bpp = 16; return VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
    case RSX_BE_FMT_BC4:           *bpp = 8;  return VK_FORMAT_BC4_UNORM_BLOCK;
    default:                       *bpp = 0;  return VK_FORMAT_UNDEFINED;
    }
}

static u32 vk_eng_alloc(void)
{
    s_eobj_gen++;
    /* Round-robin from the last allocation: snapshots and texture refreshes
     * allocate every frame, and a scan from 1 walked the whole live table. */
    static u32 next = 1;
    for (u32 k = 0; k < VK_ENG_MAX_OBJ - 1u; k++) {
        const u32 i = 1u + (next - 1u + k) % (VK_ENG_MAX_OBJ - 1u);
        if (s_eobj[i].kind == VK_ENG_FREE) { next = i + 1u; return i; }
    }
    VK_LOG("engine: object table full (%d)\n", VK_ENG_MAX_OBJ);
    return 0;
}

static int vk_eng_color_back(vk_eng_obj* o);
/* Getting a colour target means using it: this is what gives it its image. */
static vk_eng_obj* vk_eng_get(u32 handle, int kind)
{
    if (!handle || handle >= VK_ENG_MAX_OBJ) return NULL;
    vk_eng_obj* o = &s_eobj[handle];
    if (o->kind != kind) return NULL;
    if (o->lazy && vk_eng_color_back(o)) return NULL;
    return o;
}

/* ---- Clears into render passes ---------------------------------------------
 * On a tile-based GPU (every Apple GPU) a clear recorded on its own is a pass of
 * its own: it writes the whole target out to memory, and the next pass drawing
 * into the target reads it all back in. So a clear of a colour or depth target
 * waits here (RSX_RP_CLEAR=0: recorded at once, as before) and reaches the GPU
 * the cheapest way that keeps its meaning, a clear of the whole image:
 *  - the next pass on the target, if that pass covers the whole image, clears
 *    it as it begins (load op CLEAR): no memory traffic for it at all;
 *  - a pass already open on the target and covering it clears it with
 *    vkCmdClearAttachments, and stays open;
 *  - before anything else that may touch it -- a transfer or snapshot
 *    (vk_begin), a draw sampling it, a pass covering only part of it, the end
 *    of the command batch -- it is recorded on its own (vk_pclr_flush).
 * A released target's waiting clear goes with it. */
#define VK_PCLR_MAX 32u
static u32 s_pclr[VK_PCLR_MAX], s_npclr;   /* handles; a stale or repeated one has pclr 0 */
static int vk_rp_clear_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("RSX_RP_CLEAR"); on = !(e && e[0] == '0'); }
    return on && s_bt.ready;
}
static u64 vk_area(const vk_eng_obj* o) { return (u64)o->w * o->h; }
/* Pass stats: `o` is about to be overwritten whole (cleared, released) -- was its last
 * store read? */
static void vk_st_overwritten(vk_eng_obj* o)
{
    if (o->st_unread && s_ts_ns > 0.0) rsx_gpu_dead_store(o->kind == VK_ENG_DEPTH, vk_area(o));
    o->st_unread = 0;
}
static void vk_st_read(vk_eng_obj* o) { if (o) o->st_unread = 0; }

/* Partial passes. A clear covers the whole image, a pass only its area: A Crack in
 * Time draws its 960x704 scene with a 1280x720 depth buffer, and clears that buffer's
 * stencil twice a frame between passes. Such a clear may still ride a pass when the
 * image outside the area already holds the cleared value: since the image's last
 * whole clear to that value, nothing wrote outside the area (vk_eng_obj full_ok /
 * dirty). Aspect slot k: 0 colour or depth, 1 stencil. */
static VkImageAspectFlags vk_aspect_of(const vk_eng_obj* o, u32 k)
{
    return k ? VK_IMAGE_ASPECT_STENCIL_BIT : o->kind == VK_ENG_COLOR ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
}
static int vk_cv_same(const vk_eng_obj* o, u32 k, const VkClearValue* a, const VkClearValue* b)
{
    if (o->kind == VK_ENG_COLOR) return !memcmp(a->color.float32, b->color.float32, sizeof a->color.float32);
    return k ? a->depthStencil.stencil == b->depthStencil.stencil : a->depthStencil.depth == b->depthStencil.depth;
}
static int vk_pclr_fits(const vk_eng_obj* o, u32 w, u32 h)
{
    if (o->w == w && o->h == h) return 1;
    if (w > o->w || h > o->h) return 0;
    for (u32 k = 0; k < 2; k++) {
        if (!(o->pasp & vk_aspect_of(o, k))) continue;
        if (!o->full_ok[k] || o->dirty_w[k] > w || o->dirty_h[k] > h || !vk_cv_same(o, k, &o->full_cv, &o->pcv))
            return 0;
    }
    return 1;
}
/* The waiting clear reached the GPU over w x h of the image. */
static void vk_pclr_cleared(vk_eng_obj* o, u32 w, u32 h)
{
    if (w != o->w || h != o->h) return;            /* partial: the rest already held it */
    for (u32 k = 0; k < 2; k++) {
        if (!(o->pasp & vk_aspect_of(o, k))) continue;
        o->full_ok[k] = 1; o->dirty_w[k] = o->dirty_h[k] = 0;
        if (o->kind == VK_ENG_COLOR) o->full_cv.color = o->pcv.color;
        else if (k) o->full_cv.depthStencil.stencil = o->pcv.depthStencil.stencil;
        else o->full_cv.depthStencil.depth = o->pcv.depthStencil.depth;
    }
}
/* A pass drew w x h of it, or (w = 0) a transfer wrote it anywhere. */
static void vk_dirty(vk_eng_obj* o, u32 w, u32 h)
{
    if (!o) return;
    for (u32 k = 0; k < 2; k++) {
        if (!w) { o->full_ok[k] = 0; continue; }
        if (w > o->dirty_w[k]) o->dirty_w[k] = w;
        if (h > o->dirty_h[k]) o->dirty_h[k] = h;
    }
}

/* Record the waiting clears on their own (only `only`'s, when not 0), leaving any
 * open pass first. */
static void vk_pclr_flush(u32 only, u32 why)
{
    u32 keep = 0;
    int out = 0;
    for (u32 i = 0; i < s_npclr; i++) {
        const u32 hd = s_pclr[i];
        vk_eng_obj* o = &s_eobj[hd];
        if (!o->pclr) continue;
        if (only && hd != only) { s_pclr[keep++] = hd; continue; }
        if (!out) {
            if (vk_bt_open()) { s_pclr[keep++] = hd; continue; }   /* kept: tried again later */
            vk_bt_end_pass_at(why); vk_full_barrier(); out = 1;
        }
        const VkImageSubresourceRange r = { o->pasp, 0, 1, 0, 1 };
        if (o->kind == VK_ENG_COLOR) {
            vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
            pvkCmdClearColorImage(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL, &o->pcv.color, 1, &r);
        } else {
            vk_barrier_image(o->im.img, s_vk.eng_depth_aspect, VK_IMAGE_LAYOUT_GENERAL);
            pvkCmdClearDepthStencilImage(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL, &o->pcv.depthStencil, 1, &r);
        }
        o->pclr = 0;
        vk_pclr_cleared(o, o->w, o->h);
        if (s_ts_ns > 0.0) rsx_gpu_clear(2, vk_area(o));
        if (s_ptrace) VK_LOG("[pass-trace] clear #%u %ux%u on its own (L%u)%c", hd, o->w, o->h, why, 10);
    }
    s_npclr = keep;
}

/* `hd` now has a clear waiting (its value and aspects already in pcv / pasp).
 * -1: no batch to record into; the caller clears at once. */
static int vk_pclr_add(u32 hd)
{
    vk_eng_obj* o = &s_eobj[hd];
    if (o->pclr) return 0;
    if (s_npclr == VK_PCLR_MAX) {
        u32 k = 0;
        for (u32 i = 0; i < s_npclr; i++) if (s_eobj[s_pclr[i]].pclr) s_pclr[k++] = s_pclr[i];
        s_npclr = k;
    }
    if (s_npclr == VK_PCLR_MAX) {
        if (vk_bt_open()) return -1;
        vk_pclr_flush(0, __LINE__);
    }
    o->pclr = 1;
    s_pclr[s_npclr++] = hd;
    return 0;
}

/* The next engine pass's targets (vk_eng_draw fills it for vk_eng_draw_batched). */
static struct {
    u32 n, fi, zonly;
    u32 zfree;   /* the depth is the scratch depth only because the draw ignores depth */
    u32 att[RSX_BE_MAX_COLOR_TARGETS + 1];   /* colour targets, then depth (0: scratch) */
} s_nx;
static int s_bt_sten_dc;   /* the open pass neither loads nor stores its depth's stencil (vk_sten_use) */

/* Depth-free passes that split a pass: draws that ignore depth opened a pass on the
 * depth-free image, and the next pass is the same colour targets with their depth (a
 * sky, then the scene), so the colour is stored and loaded again in between. Such a
 * set of colour targets is remembered and keeps its depth-ignoring draws on its own
 * depth from then on. A stale entry (a handle reused) only gives up the depth-free
 * pass for that set. */
static u32 s_zfree_veto[64];
static u32 s_zfree_prev_key;   /* the last pass's colour targets, when it was depth-free */
static u32 vk_zfree_key(const u32* att, u32 n)
{
    u32 k = (n + 1u) * 0x9E3779B1u;
    for (u32 i = 0; i < n; i++) k = (k ^ att[i]) * 0x85EBCA6Bu;
    return k | 1u;
}
static int vk_zfree_vetoed(const u32* att, u32 n) { const u32 k = vk_zfree_key(att, n); return s_zfree_veto[k & 63u] == k; }
/* At each pass's begin (s_nx): learn the split above. */
static void vk_zfree_learn(void)
{
    const u32 k = s_nx.zonly ? 0u : vk_zfree_key(s_nx.att, s_nx.n);
    if (s_zfree_prev_key && !s_nx.zfree && s_nx.att[s_nx.n] && k == s_zfree_prev_key) s_zfree_veto[k & 63u] = k;
    s_zfree_prev_key = s_nx.zfree ? k : 0u;
}

/* The waiting clears of an open pass's targets, if it covers each of them whole:
 * cleared in the pass. 0 (nothing recorded) when one of them is not covered. */
static int vk_pclr_in_pass(u32 w, u32 h)
{
    VkClearAttachment ca[RSX_BE_MAX_COLOR_TARGETS + 1];
    u32 nca = 0;
    for (u32 i = 0; i <= s_nx.n; i++) {
        if (i < s_nx.n && s_nx.zonly) continue;
        vk_eng_obj* o = s_nx.att[i] ? &s_eobj[s_nx.att[i]] : NULL;
        if (!o || !o->pclr) continue;
        if (!vk_pclr_fits(o, w, h)) return 0;
        ca[nca++] = (VkClearAttachment){ .aspectMask = o->pasp, .colorAttachment = i < s_nx.n ? i : 0,
                                         .clearValue = o->pcv };
    }
    if (!nca) return 1;
    const VkClearRect rect = { { { 0, 0 }, { w, h } }, 0, 1 };
    VkClearRect rects[RSX_BE_MAX_COLOR_TARGETS + 1];
    for (u32 k = 0; k < nca; k++) rects[k] = rect;
    pvkCmdClearAttachments(s_vk.cmd, nca, ca, nca, rects);
    for (u32 i = 0; i <= s_nx.n; i++) {
        vk_eng_obj* o = s_nx.att[i] ? &s_eobj[s_nx.att[i]] : NULL;
        if (!o || !o->pclr || (i < s_nx.n && s_nx.zonly)) continue;
        o->pclr = 0;
        vk_pclr_cleared(o, w, h);
        vk_dirty(o, w, h);   /* the open pass goes on drawing over w x h after the clear */
        if (s_ts_ns > 0.0) rsx_gpu_clear(1, (u64)w * h);
        if (s_ptrace) VK_LOG("[pass-trace] clear #%u %ux%u in the open pass%c", s_nx.att[i], o->w, o->h, 10);
    }
    return 1;
}

/* For a pass about to begin (none open) at w x h: the waiting clears it takes as
 * its load op, their values in cv; the mask has bit i for colour i, bit 4 depth,
 * bit 5 stencil. A target it does not cover whole is cleared on its own first. */
static u32 vk_pclr_take(u32 w, u32 h, VkClearValue* cv)
{
    u32 mask = 0;
    for (u32 i = 0; i <= s_nx.n; i++) {
        if (i < s_nx.n && s_nx.zonly) continue;
        const u32 hd = s_nx.att[i];
        vk_eng_obj* o = hd ? &s_eobj[hd] : NULL;
        if (!o || !o->pclr) continue;
        if (!vk_pclr_fits(o, w, h)) { vk_pclr_flush(hd, __LINE__); continue; }
        cv[i] = o->pcv;
        if (i < s_nx.n) mask |= 1u << i;
        else mask |= ((o->pasp & VK_IMAGE_ASPECT_DEPTH_BIT) ? 16u : 0u) | ((o->pasp & VK_IMAGE_ASPECT_STENCIL_BIT) ? 32u : 0u);
    }
    return mask;
}
/* The clears of vk_pclr_take's mask: done by the pass's load op (`folded`), or else
 * recorded on their own now. */
static void vk_pclr_taken(u32 mask, int folded, u32 w, u32 h)
{
    for (u32 i = 0; i <= s_nx.n; i++) {
        const int c = i < s_nx.n ? (int)((mask >> i) & 1u) : (mask & 48u) != 0;
        const u32 hd = s_nx.att[i];
        if (!c || !hd || !s_eobj[hd].pclr) continue;
        if (!folded) { vk_pclr_flush(hd, __LINE__); continue; }
        vk_eng_obj* o = &s_eobj[hd];
        o->pclr = 0;
        vk_pclr_cleared(o, w, h);
        if (s_ts_ns > 0.0) rsx_gpu_clear(0, (u64)w * h);
        if (s_ptrace) VK_LOG("[pass-trace] clear #%u %ux%u as the pass's load%c", hd, o->w, o->h, 10);
    }
}

/* Pass stats for the engine pass just opened: its load kinds, and its loads count as reads. */
static void vk_pass_began(u32 w, u32 h, u32 cmask)
{
    u32 flags = 0;
    const u32 cl = (1u << s_nx.n) - 1u;
    if (!s_nx.zonly) flags |= ((cmask & cl) != cl ? 1u : 0u) | ((cmask & cl) ? 2u : 0u);
    flags |= (cmask & 16u) ? 8u : 4u;
    for (u32 i = 0; i <= s_nx.n; i++) {
        if (i < s_nx.n && s_nx.zonly) continue;
        const int cleared = i < s_nx.n ? (int)((cmask >> i) & 1u) : (int)((cmask >> 4) & 1u);
        if (s_nx.att[i] && !cleared) vk_st_read(&s_eobj[s_nx.att[i]]);
    }
    rsx_gpu_pass_begin((uint64_t)(uintptr_t)s_bt.fb, (uint64_t)w * h, flags);
    if (s_ptrace) {
        char b[256]; int k = 0;
        for (u32 i = 0; i <= s_nx.n && k < 200; i++) {
            const vk_eng_obj* o = s_nx.att[i] ? &s_eobj[s_nx.att[i]] : NULL;
            k += snprintf(b + k, sizeof b - (size_t)k, " %s#%u(%ux%u)", i < s_nx.n ? "c" : "d", s_nx.att[i],
                          o ? o->w : 0u, o ? o->h : 0u);
        }
        VK_LOG("[pass-trace] pass %ux%u%s%s clear-mask %x%c", w, h, b, s_nx.zonly ? " depth-only" : "", cmask, 10);
    }
}

static void vk_pass_ended(u32 why)
{
    rsx_gpu_pass_end((uint64_t)(uintptr_t)s_bt.fb, why, (uint64_t)s_bt.w * s_bt.h);
    for (u32 i = 0; i <= s_bt.natt && i <= RSX_BE_MAX_COLOR_TARGETS; i++) {
        const u32 hd = s_bt.att[i];
        if (hd && hd < VK_ENG_MAX_OBJ && (s_eobj[hd].kind == VK_ENG_COLOR || s_eobj[hd].kind == VK_ENG_DEPTH))
            s_eobj[hd].st_unread = 1;
    }
    s_bt.natt = 0;
    memset(s_bt.att, 0, sizeof s_bt.att);
    if (s_ptrace) VK_LOG("[pass-trace] end L%u%c", why, 10);
}

/* RSX_PASS_TRACE=1: called at each present with timing on. */
static void vk_ptrace_frame(void)
{
    static int on = -1, done;
    if (on < 0) { const char* e = getenv("RSX_PASS_TRACE"); on = e && e[0] == '1'; }
    s_ptrace = 0;
    if (!on || done >= 8 || ++s_ptrace_frame % 1800u) return;
    s_ptrace = 1; done++;
    VK_LOG("[pass-trace] frame %llu%c", s_ptrace_frame, 10);
}

/* Copy `rows` rows of `w` texels from host memory into one level / layer of
 * an image that is in GENERAL. */
static int vk_eng_upload_rows(VkImage img, u32 layer, u32 mip, u32 w, u32 h,
                              size_t tight, u32 rows, const void* src, u32 row_bytes)
{
    if (tight > row_bytes) tight = row_bytes;
    const VkDeviceSize bytes = (VkDeviceSize)tight * rows;
    /* Its callers write textures, new targets and scratch images: never a target with a
     * clear waiting for its pass, so those keep waiting. */
    const VkCommandBuffer pre = s_upload_pre;   /* hoisted ahead of the batch (vk_bt_pre) */
    s_upload_pre = VK_NULL_HANDLE;
    int rc = 0;
    if (!pre) {
        s_pclr_keep = 1;
        rc = vk_begin();
        s_pclr_keep = 0;
        if (rc) return rc;
    }
    /* Staging from the batch arena when it fits (no allocation per upload);
     * a dedicated buffer otherwise, released with the batch. */
    vk_buffer st = {0};
    VkBuffer src_buf = VK_NULL_HANDLE; VkDeviceSize src_off = 0;
    u8* dst = s_bt.ready ? (u8*)vk_bt_alloc(bytes, 16, &src_off) : NULL;
    if (dst) {
        src_buf = s_bt.s[s_bt.cur].arena.buf;
    } else {
        if (vk_create_host_buffer(&st, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT) || !st.coherent) {
            vk_destroy_buffer(&st); return -1; }
        dst = (u8*)st.ptr; src_buf = st.buf; src_off = 0;
    }
    for (u32 y = 0; y < rows; y++)
        memcpy(dst + (size_t)y * tight, (const u8*)src + (size_t)y * row_bytes, tight);
    VkBufferImageCopy region = {
        .bufferOffset = src_off,
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1 },
        .imageExtent = { w, h, 1 },
    };
    const VkCommandBuffer main_cmd = s_vk.cmd;
    if (pre) { s_vk.cmd = pre; vk_full_barrier(); }      /* ordered as vk_begin orders it */
    pvkCmdCopyBufferToImage(s_vk.cmd, src_buf, img, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    s_vk.cmd = main_cmd;
    rc = vk_defer();
    if (st.buf) vk_destroy_buffer(&st);
    return rc;
}

static int vk_eng_upload(VkImage img, u32 layer, u32 mip, u32 w, u32 h, u32 bpp,
                         const void* src, u32 row_bytes)
{
    return vk_eng_upload_rows(img, layer, mip, w, h, (size_t)w * bpp, h, src, row_bytes);
}

/* NV4097 TEXTURE_CONTROL1 crossbar as a Vulkan component mapping: the shared
 * rsx_texture_component_remap() gives, in A,R,G,B order, which uploaded
 * channel (0..3 = R,G,B,A) or constant each output takes -- the table the
 * Metal backend's swizzle_sel reads. */
static VkComponentSwizzle vk_remap_sel(u8 sel)
{
    switch (sel) {
    case 0: return VK_COMPONENT_SWIZZLE_R;
    case 1: return VK_COMPONENT_SWIZZLE_G;
    case 2: return VK_COMPONENT_SWIZZLE_B;
    case 3: return VK_COMPONENT_SWIZZLE_A;
    case RSX_REMAP_ONE: return VK_COMPONENT_SWIZZLE_ONE;
    default: return VK_COMPONENT_SWIZZLE_ZERO;
    }
}
static VkComponentMapping vk_remap(u32 remap, u32 rsx_fmt)
{
    u8 sel[4];
    rsx_texture_component_remap(remap, rsx_fmt & 0x9Fu, sel);
    VkComponentMapping m = { vk_remap_sel(sel[1]), vk_remap_sel(sel[2]),
                             vk_remap_sel(sel[3]), vk_remap_sel(sel[0]) };
    return m;
}
static int vk_eng_make_view_ex(VkImage img, VkFormat fmt, u32 levels, VkComponentMapping map,
                               int cube, VkImageView* out)
{
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img,
        .viewType = cube ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt, .components = map,
        .subresourceRange = { fmt == s_vk.eng_depth_format ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT,
                              0, levels ? levels : 1, 0, cube ? 6u : 1u },
    };
    return (s_vkc[4]++, pvkCreateImageView(s_vk.device, &vci, NULL, out)) == VK_SUCCESS ? 0 : -1;
}
static int vk_eng_make_view(VkImage img, VkFormat fmt, u32 levels, VkComponentMapping map,
                            VkImageView* out)
{
    return vk_eng_make_view_ex(img, fmt, levels, map, 0, out);
}

/* Depth read in place (RSX_ZDIRECT=0 turns it off): a depth snapshot of the whole target
 * is a view of the depth image itself rather than a copy into an R32F texture through a
 * buffer, which cost two transfers and a pass break each (6 a frame in A Crack in Time,
 * 0.6 ms of 6 at 1x). Only where the depth format can be sampled with linear filtering;
 * every depth image is then made sampled. A draw that samples it with that depth
 * attached gets the copy instead (vk_eng_zfeedback). */
static int vk_zdirect_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("RSX_ZDIRECT");
        const VkFormat f = s_vk.eng_depth_format;
        VkFormatProperties fp = { 0 };
        if (!(e && e[0] == '0') && s_vk.phys && (f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D32_SFLOAT_S8_UINT))
            pvkGetPhysicalDeviceFormatProperties(s_vk.phys, f, &fp);
        const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        on = (fp.optimalTilingFeatures & need) == need;
    }
    return on;
}
/* The view of depth `hd` that reads it in place, as an R32F snapshot reads (depth in R,
 * G and B): a TEXTURE object owning only the view, one per depth target, made on first
 * use and remade when the target's image changes. 0 if it cannot be made. */
static u32 vk_eng_zalias(u32 hd)
{
    vk_eng_obj* z = vk_eng_get(hd, VK_ENG_DEPTH);
    if (!z || !z->im.img || !vk_zdirect_on()) return 0;
    vk_eng_obj* a = z->zalias ? vk_eng_get(z->zalias, VK_ENG_TEXTURE) : NULL;
    if (a && a->zsrc != hd) { a = NULL; z->zalias = 0; }   /* its slot went to something else */
    /* Current while it views this target's image as it is now; a demote or a resize
     * swaps the image under the same handle. */
    if (a && a->zimg == z->im.img && a->w == z->w && a->h == z->h) return z->zalias;
    VkImageView v = VK_NULL_HANDLE;
    const VkComponentMapping rrr1 = { VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R,
                                      VK_COMPONENT_SWIZZLE_ONE };
    if (vk_eng_make_view_ex(z->im.img, z->fmt, 1, rrr1, 0, &v)) {
        static int said;
        if (!said++) VK_LOG("engine: no in-place depth view (format %d): depth snapshots copy%c", (int)z->fmt, 10);
        return 0;
    }
    u32 ah = a ? z->zalias : vk_eng_alloc();
    if (!ah) { pvkDestroyImageView(s_vk.device, v, NULL); return 0; }
    z = vk_eng_get(hd, VK_ENG_DEPTH);
    a = &s_eobj[ah];
    if (a->im.view) { vk_image old = { 0 }; old.view = a->im.view; vk_destroy_image(&old); }
    memset(a, 0, sizeof *a);
    a->kind = VK_ENG_TEXTURE; a->fmt = VK_FORMAT_R32_SFLOAT; a->bpp = 4;
    a->w = z->w; a->h = z->h; a->lw = z->lw; a->lh = z->lh; a->sc = z->sc;
    a->im.view = v;                          /* the image stays the depth target's */
    a->zsrc = hd; a->zimg = z->im.img;
    s_eobj_gen++;                            /* a new view under a held handle: cached sets go */
    z->zalias = ah;
    return ah;
}

/* The "nothing bound" cube: every cube slot of the descriptor set needs a
 * valid CUBE view whether or not the program samples it. */
static int vk_make_dummy_cube(void)
{
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
        .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = { 1, 1, 1 }, .mipLevels = 1, .arrayLayers = 6,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED };
    vk_image* d = &s_vk.dummy_cube;
    VkMemoryRequirements req; u32 type;
    if ((s_vkc[0]++, pvkCreateImage(s_vk.device, &ici, NULL, &d->img)) != VK_SUCCESS) return -1;
    pvkGetImageMemoryRequirements(s_vk.device, d->img, &req);
    if (vk_find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &type) &&
        vk_find_memory_type(req.memoryTypeBits, 0, &type)) return -1;
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                 .allocationSize = req.size, .memoryTypeIndex = type };
    if ((s_vkc[1]++, vk_alloc_mem(&mai, &d->mem)) != VK_SUCCESS ||
        pvkBindImageMemory(s_vk.device, d->img, d->mem, 0) != VK_SUCCESS) return -1;
    VkComponentMapping id = { VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                              VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY };
    if (vk_eng_make_view_ex(d->img, VK_FORMAT_R8G8B8A8_UNORM, 1, id, 1, &d->view)) return -1;
    if (vk_begin()) return -1;
    vk_barrier_image(d->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
    if (vk_submit_and_wait()) return -1;
    extern void ph_eng_unbound_texel(u8 out[4]);
    u8 unbound[4]; ph_eng_unbound_texel(unbound);   /* as eng_unbound */
    for (u32 f = 0; f < 6; f++)
        if (vk_eng_upload_rows(d->img, f, 0, 1, 1, 4, 1, unbound, 4)) return -1;
    return 0;
}

/* depth_reads_whole: a snapshot of a whole depth target at its own size is read in
 * place (vk_eng_depth_snapshot_sized), so the engine takes one at the drawn size as the
 * whole target and scales its readers to the drawn area instead of having it copied.
 * Settled in vk_eng_init, before a proxy's backend thread starts. */
static int s_zwhole;
static int vk_eng_depth_reads_whole(void* user) { (void)user; return s_zwhole; }

static int vk_eng_init(void* user, u32 width, u32 height)
{
    (void)user; (void)width; (void)height;
    memset(s_eobj, 0, sizeof s_eobj);
    memset(&s_eng_bound, 0, sizeof s_eng_bound);
    s_zwhole = s_vk.device && s_bt.ready && vk_zdirect_on();
    if (s_zwhole) VK_LOG("engine: depth snapshots read the whole depth in place (RSX_ZDIRECT=0: copy)%c", 10);
    return s_vk.device ? 0 : -1;
}

/* What a colour or depth target's image has made: its views, its snapshot, its depth's
 * in-place view and spare (the engine asks for each again when it wants one). */
static void vk_eng_release(void* user, u32 handle);
static void vk_fx_unbind(u32 handle);
static void vk_eng_release_deps(void* user, u32 handle)
{
    rsx_fx_released(handle);   /* the frame inputs drop what it held */
    vk_fx_unbind(handle);
    if (s_eobj[handle].kind == VK_ENG_COLOR)
        for (u32 i = s_eobj[handle].views; i && i < VK_ENG_MAX_OBJ; ) {
            const u32 next = s_eobj[i].next_view;
            if (s_eobj[i].kind == VK_ENG_VIEW && s_eobj[i].surface == handle) {
                vk_eng_drop_framebuffers_using(i);
                vk_destroy_image(&s_eobj[i].im);
                memset(&s_eobj[i], 0, sizeof s_eobj[i]);
            }
            i = next;
        }
    if ((s_eobj[handle].kind == VK_ENG_DEPTH || s_eobj[handle].kind == VK_ENG_COLOR) &&
        s_eobj[handle].surface) {          /* its snapshot texture */
        const u32 snap = s_eobj[handle].surface;
        s_eobj[handle].surface = 0;
        if (vk_eng_get(snap, VK_ENG_TEXTURE)) vk_eng_release(user, snap);
    }
    if (s_eobj[handle].kind == VK_ENG_DEPTH && s_eobj[handle].zalias) {
        const u32 al = s_eobj[handle].zalias;
        s_eobj[handle].zalias = 0;
        if (vk_eng_get(al, VK_ENG_TEXTURE) && s_eobj[al].zsrc == handle) vk_eng_release(user, al);
    }
    if (s_eobj[handle].kind == VK_ENG_DEPTH && s_eobj[handle].spare) {
        const u32 sp = s_eobj[handle].spare;
        s_eobj[handle].spare = 0;
        if (vk_eng_get(sp, VK_ENG_TEXTURE)) vk_eng_release(user, sp);
    }
    if (s_eobj[handle].kind == VK_ENG_COLOR) s_eobj[handle].views = 0;
}

static void vk_eng_release(void* user, u32 handle)
{
    (void)user;
    if (!handle || handle >= VK_ENG_MAX_OBJ || s_eobj[handle].kind == VK_ENG_FREE) return;
    vk_st_overwritten(&s_eobj[handle]);      /* a waiting clear goes with it (pclr, cleared below) */
    vk_eng_release_deps(user, handle);
    if (s_eobj[handle].kind == VK_ENG_VIEW) {   /* unlink from its surface */
        vk_eng_obj* c = &s_eobj[s_eobj[handle].surface];
        if (c->kind == VK_ENG_COLOR)
            for (u32* l = &c->views; *l; l = &s_eobj[*l].next_view)
                if (*l == handle) { *l = s_eobj[handle].next_view; break; }
    }
    if (s_eobj[handle].kind == VK_ENG_TEXTURE && s_eobj[handle].zsrc) {   /* an in-place view */
        vk_eng_obj* d = vk_eng_get(s_eobj[handle].zsrc, VK_ENG_DEPTH);
        if (d && d->zalias == handle) d->zalias = 0;
    }
    if (s_eobj[handle].kind == VK_ENG_COLOR || s_eobj[handle].kind == VK_ENG_DEPTH ||
        s_eobj[handle].kind == VK_ENG_VIEW)
        vk_eng_drop_framebuffers_using(handle);
    { vk_eng_obj* o = &s_eobj[handle];           /* a render target's image waits for the next of its size */
      if (!o->lazy && !((o->kind == VK_ENG_COLOR || o->kind == VK_ENG_DEPTH) &&
            vk_rbin_park((u32)o->kind, o->fmt, o->w, o->h, o->kind == VK_ENG_DEPTH ? 8u : o->bpp, &o->im)))
          vk_destroy_image(&o->im);              /* idle: submissions are waited on */ }
    memset(&s_eobj[handle], 0, sizeof s_eobj[handle]);
}

static void vk_eng_shutdown(void* user)
{
    vk_eng2_shutdown(user);
    for (u32 i = 1; i < VK_ENG_MAX_OBJ; i++) vk_eng_release(user, i);
    vk_rbin_flush();
}

static void vk_eng_submit_and_wait(void* user, u32 reason)
{
    s_sync_calls[0]++;
    (void)user; (void)reason;      /* every submission has already completed */
}

/* ---- APH_RES_SCALE: internal resolution ------------------------------
 * Every colour and depth target -- and the copies made of them for sampling
 * -- is created this many times the size the guest asked for, and viewports,
 * scissors, blits and copies into them are scaled to match; the guest keeps
 * seeing its own sizes (lw/lh) everywhere. 2 renders A Crack in Time's
 * 960x704 scene at 1920x1408, shadow maps and effects buffers included;
 * 0.5..0.75 is for weak GPUs. Textures read with normalised coordinates
 * need nothing; WPOS in guest shaders is divided back (fp_alpha.yw). */
static float s_rs = 1.0f;
/* Each axis's own: a game drawing a wider (or taller) view than its frame for
 * the aspect setting gets targets that much wider (or taller), so the picture
 * is not stretched out of the 16:9 frame's pixels (rsx_view_target_axes).
 * s_rs stays the uniform scale shadow maps are drawn at. */
static float s_rsx = 1.0f, s_rsy = 1.0f;
static inline u32 vk_rsx(u32 v) { return s_rsx == 1.0f ? v : (u32)((float)v * s_rsx + 0.5f); }
static inline u32 vk_rsy(u32 v) { return s_rsy == 1.0f ? v : (u32)((float)v * s_rsy + 0.5f); }
static inline u32 vk_lw(const vk_eng_obj* o) { return o->lw ? o->lw : o->w; }
static inline u32 vk_lh(const vk_eng_obj* o) { return o->lh ? o->lh : o->h; }
/* APH_SHADOW_RES: shadow maps -- small power-of-two depth targets -- are
 * drawn at their own, higher scale (rsx_depth_target_scale; default twice the
 * scene's on a dedicated card, 2048 pixels a side at most), so their texels are a quarter the
 * area on the ground. A depth-only pass draws into one with a scratch colour
 * image of its size in place of its own colour target (vk_eng_draw); one that
 * a pass also draws colour into goes back to the scene's scale for good
 * (vk_eng_depth_demote). vk_osx/vk_osy are vk_rsx/vk_rsy for any target: its own scale. */
extern float rsx_depth_target_scale(u32 w, u32 h);
static unsigned long long s_zhi_made, s_zhi_demoted;
static inline u32 vk_osx(const vk_eng_obj* o, u32 v)
{
    return o->sc > 0.0f ? (u32)((float)v * o->sc + 0.5f) : vk_rsx(v);
}
static inline u32 vk_osy(const vk_eng_obj* o, u32 v)
{
    return o->sc > 0.0f ? (u32)((float)v * o->sc + 0.5f) : vk_rsy(v);
}

/* Guest bytes seeding a scaled target: uploaded at the guest's size into a
 * temporary image, then stretched over the target. */
static void vk_eng_seed_scaled(vk_eng_obj* o, u32 w, u32 h, u32 bpp, const void* seed, u32 row_bytes)
{
    vk_image tmp = {0};
    if (vk_create_image(&tmp, o->fmt, w, h, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT) || vk_begin()) { vk_destroy_image(&tmp); return; }
    vk_barrier_image(tmp.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
    if (vk_defer()) { vk_destroy_image(&tmp); return; }
    vk_eng_upload(tmp.img, 0, 0, w, h, bpp, seed, row_bytes);
    if (!vk_begin()) {
        vk_barrier_image(tmp.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
        vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
        VkImageBlit b = {
            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .srcOffsets = { { 0, 0, 0 }, { (int32_t)w, (int32_t)h, 1 } },
            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .dstOffsets = { { 0, 0, 0 }, { (int32_t)o->w, (int32_t)o->h, 1 } } };
        pvkCmdBlitImage(s_vk.cmd, tmp.img, VK_IMAGE_LAYOUT_GENERAL, o->im.img, VK_IMAGE_LAYOUT_GENERAL,
                        1, &b, VK_FILTER_LINEAR);
        vk_defer();
    }
    vk_destroy_image(&tmp);   /* deferred until the GPU is done with it */
}

static int vk_eng_rt_fi(VkFormat f);
/* A colour target's image, at its first use: UNDEFINED -> GENERAL, transparent
 * black so the contents are defined. 0 if it has one now. */
static int vk_eng_color_back(vk_eng_obj* o)
{
    o->lazy = 0;
    if (!vk_rbin_take(VK_ENG_COLOR, o->fmt, o->w, o->h, &o->im)) {
        s_img_why[0]++;
        if (vk_create_image(&o->im, o->fmt, o->w, o->h,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT)) {
            vk_destroy_image(&o->im); o->lazy = 1; return -1;
        }
    }
    if (vk_begin()) return -1;
    vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
    VkClearColorValue zero = { .float32 = { 0.0f, 0.0f, 0.0f, 0.0f } };
    VkImageSubresourceRange r = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    pvkCmdClearColorImage(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &r);
    return vk_defer() ? -1 : 0;
}

static u32 vk_eng_color_target_create(void* user, rsx_be_format fmt, u32 w, u32 h,
                                      const void* seed, u32 seed_row_bytes)
{
    s_sync_calls[2]++;
    (void)user;
    u32 bpp;
    const VkFormat vf = vk_eng_format(fmt, &bpp);
    /* The formats with a render pass (vk_eng_rt_fi): RGBA8 and RGBA16F. */
    if (vk_eng_rt_fi(vf) < 0 || !w || !h || w > 4096u || h > 4096u) {
        VK_LOG("engine: colour target format %d %ux%u not supported yet\n", (int)fmt, w, h);
        return 0;
    }
    const u32 hd = vk_eng_alloc();
    if (!hd) return 0;
    vk_eng_obj* o = &s_eobj[hd];
    const u32 pw = vk_rsx(w), ph = vk_rsy(h);
    o->kind = VK_ENG_COLOR; o->fmt = vf; o->bpp = bpp; o->w = pw; o->h = ph; o->lw = w; o->lh = h;
    /* No image until something uses it. Every shadow map has a colour target at its
     * address that its depth-only passes never touch (vk_eng_zonly_color stands in): 64 MB
     * allocated and cleared at 4x for a 1024x1024 map, for nothing, as often as the
     * game's shadow pool moves the map. */
    o->lazy = 1;
    if (!(seed && seed_row_bytes)) return hd;
    if (vk_eng_color_back(o)) { vk_eng_release(user, hd); return 0; }
    vk_dirty(o, 0, 0);                   /* the seed, not the zero clear */
    {
        if (pw == w && ph == h) vk_eng_upload(o->im.img, 0, 0, w, h, bpp, seed, seed_row_bytes);
        else vk_eng_seed_scaled(o, w, h, bpp, seed, seed_row_bytes);
    }
    return hd;
}

static u32 vk_eng_depth_target_create(void* user, u32 w, u32 h)
{
    s_sync_calls[4]++;
    (void)user;
    if (!w || !h || w > 4096u || h > 4096u) return 0;
    const u32 hd = vk_eng_alloc();
    if (!hd) return 0;
    vk_eng_obj* o = &s_eobj[hd];
    extern int rsx_depth_target_is_map(u32 w, u32 h);
    const float zsc = rsx_depth_target_is_map(w, h) ? rsx_depth_target_scale(w, h) : 0.0f;
    const u32 pw = zsc > 0.0f ? (u32)((float)w * zsc + 0.5f) : vk_rsx(w);
    const u32 ph = zsc > 0.0f ? (u32)((float)h * zsc + 0.5f) : vk_rsy(h);
    if (!vk_rbin_take(VK_ENG_DEPTH, s_vk.eng_depth_format, pw, ph, &o->im)) {
        s_img_why[1]++;
        if (vk_create_image(&o->im, s_vk.eng_depth_format, pw, ph,
                            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | (vk_zdirect_on() ? VK_IMAGE_USAGE_SAMPLED_BIT : 0) |
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                            s_vk.eng_depth_aspect)) {
            vk_destroy_image(&o->im); return 0;
        }
    }
    o->kind = VK_ENG_DEPTH; o->fmt = s_vk.eng_depth_format; o->w = pw; o->h = ph; o->lw = w; o->lh = h;
    o->sc = zsc;
    if (zsc > 0.0f) s_zhi_made++;
    /* Far plane, for the reason the display depth starts there: with the first
     * pass that draws into it when it can (vk_pclr_take). */
    if (vk_begin()) { vk_eng_release(user, hd); return 0; }
    vk_barrier_image(o->im.img, s_vk.eng_depth_aspect, VK_IMAGE_LAYOUT_UNDEFINED);
    if (vk_rp_clear_on()) {
        o->pcv.depthStencil = (VkClearDepthStencilValue){ 1.0f, 0 };
        o->pasp = s_vk.eng_depth_aspect;
        if (!vk_pclr_add(hd)) return hd;
    }
    VkClearDepthStencilValue far_plane = { 1.0f, 0 };
    VkImageSubresourceRange r = { s_vk.eng_depth_aspect, 0, 1, 0, 1 };
    pvkCmdClearDepthStencilImage(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL, &far_plane, 1, &r);
    if (vk_defer()) { vk_eng_release(user, hd); return 0; }
    return hd;
}

/* How much wider (k[0]) and taller (k[1]) than the guest's frame a game that widens its
 * view for the aspect setting (it called rsx_view_set_widens(1)) wants its targets: the
 * setting's shape in the window's (rsx_view_target_axes). APH_ASPECT_TARGETS=0 keeps
 * the frame's shape (the picture is then stretched from it). */
static void vk_target_axes(float k[2])
{
    k[0] = k[1] = 1.0f;
    const char* t = getenv("APH_ASPECT_TARGETS");
    if (t && *t == '0') return;
    int ww = 0, wh = 0;
    if (s_vk.window) SDL_Vulkan_GetDrawableSize(s_vk.window, &ww, &wh);
    rsx_host_options o; rsx_host_ui_options(&o);
    rsx_view_target_axes(o.aspect, (u32)ww, (u32)wh, s_vk.guest_w, s_vk.guest_h, k);
}

/* ---- The aspect setting's targets, changed while running -------------------
 * A widening game's colour and depth targets are drawn wider or taller than the
 * guest's (s_rsx / s_rsy). When the setting or the window's shape changes, the
 * picture keeps its pixels in the old shape until the targets follow: at a
 * present, once the wanted shape has held for half a second (a window being
 * dragged settles first), every scene-scaled target gets an image of the new
 * size (colour on first use, depth at once, at the far plane), what was made
 * from the old image goes (views, snapshots: the engine asks for them again), and
 * so does the display image. The frame drawn next fills them, as every frame
 * does; shadow maps keep their own scale. When (and RSX_RESHAPE_TEST, which
 * forces a shape for a headless check in gpu-replay) is Rust: rsx::reshape. */
static int vk_reshape_depth(vk_eng_obj* o, u32 hd)
{
    if (!vk_rbin_take(VK_ENG_DEPTH, o->fmt, o->w, o->h, &o->im) &&
        vk_create_image(&o->im, o->fmt, o->w, o->h,
                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | (vk_zdirect_on() ? VK_IMAGE_USAGE_SAMPLED_BIT : 0) |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                        s_vk.eng_depth_aspect)) {
        vk_destroy_image(&o->im); return -1;
    }
    (void)hd;
    if (vk_begin()) return -1;
    vk_barrier_image(o->im.img, s_vk.eng_depth_aspect, VK_IMAGE_LAYOUT_UNDEFINED);
    VkClearDepthStencilValue far_plane = { 1.0f, 0 };
    VkImageSubresourceRange r = { s_vk.eng_depth_aspect, 0, 1, 0, 1 };
    pvkCmdClearDepthStencilImage(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL, &far_plane, 1, &r);
    return vk_defer();
}

static void vk_reshape(float sx, float sy)
{
    if (s_bt.recording) return;
    pvkDeviceWaitIdle(s_vk.device);
    const float ox = s_rsx, oy = s_rsy;
    s_rsx = sx; s_rsy = sy;
    extern float g_rsx_res_scale_x, g_rsx_res_scale_y;
    g_rsx_res_scale_x = sx; g_rsx_res_scale_y = sy;
    vk_eng_drop_framebuffers();
    u32 n = 0, failed = 0;
    for (u32 hd = 1; hd < VK_ENG_MAX_OBJ; hd++) {
        vk_eng_obj* o = &s_eobj[hd];
        if (!((o->kind == VK_ENG_COLOR || o->kind == VK_ENG_DEPTH) && o->sc <= 0.0f && o->lw && o->lh)) continue;
        vk_st_overwritten(o);
        vk_eng_release_deps(NULL, hd);
        if (!o->lazy) vk_destroy_image(&o->im);
        o->w = vk_rsx(o->lw); o->h = vk_rsy(o->lh);
        o->pclr = 0; o->pasp = 0; o->zcopy_ok = 0; o->sten_live = 0; o->sten_val = 0; o->st_unread = 0;
        o->full_ok[0] = o->full_ok[1] = 0;
        o->dirty_w[0] = o->dirty_w[1] = o->dirty_h[0] = o->dirty_h[1] = 0;
        n++;
        if (o->kind == VK_ENG_COLOR) { o->lazy = 1; continue; }
        if (vk_reshape_depth(o, hd)) failed++;
    }
    /* The display image (and the fixed-function path's depth and framebuffer, made again on use). */
    if (s_vk.framebuffer) { pvkDestroyFramebuffer(s_vk.device, s_vk.framebuffer, NULL); s_vk.framebuffer = VK_NULL_HANDLE; }
    vk_destroy_image(&s_vk.depth);
    vk_destroy_buffer(&s_vk.readback);
    vk_destroy_image(&s_vk.color);
    s_vk.width = vk_rsx(s_vk.guest_w); s_vk.height = vk_rsy(s_vk.guest_h);
    if (vk_create_image(&s_vk.color, VK_FORMAT_R8G8B8A8_UNORM, s_vk.width, s_vk.height,
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT) == 0 && vk_begin() == 0) {
        vk_barrier_image(s_vk.color.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
        VkClearColorValue black = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } };
        VkImageSubresourceRange cr = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        pvkCmdClearColorImage(s_vk.cmd, s_vk.color.img, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &cr);
        if (vk_defer()) failed++;
    } else failed++;
    VK_LOG("aspect: targets x%.3f x%.3f -> x%.3f x%.3f (%u targets, display image %ux%u)%s\n",
           (double)ox, (double)oy, (double)sx, (double)sy, n, s_vk.width, s_vk.height,
           failed ? ", some images could not be made" : "");
}

static void vk_reshape_check(void)   /* when: rsx::reshape (Rust) */
{
    float k[2] = { 1.0f, 1.0f }, s[2];
    const int step = rsx_reshape_tick(rsx_view_widens(), k);
    if (!step) return;
    if (step == 1) vk_target_axes(k);
    if (rsx_reshape_decide(k, s_rs, s_vk.guest_w, s_vk.guest_h, s_vk.width, s_vk.height, s))
        vk_reshape(s[0], s[1]);
}

static void vk_eng_bind_targets(void* user, const u32* surfaces, u32 count, u32 depth)
{
    (void)user;
    if (count > RSX_BE_MAX_COLOR_TARGETS) count = RSX_BE_MAX_COLOR_TARGETS;
    for (u32 i = 0; i < RSX_BE_MAX_COLOR_TARGETS; i++)
        s_eng_bound.rt[i] = (i < count && surfaces) ? surfaces[i] : 0;
    s_eng_bound.nrt = count;
    s_eng_bound.depth = depth;
}

static void vk_eng_clear_color(void* user, u32 surface, const float rgba[4])
{
    (void)user;
    /* The debug hook reports the last colour asked for, as Metal's does. */
    s_vk.clear_argb = ((u32)(rgba[3] * 255.0f + 0.5f) << 24) |
                      ((u32)(rgba[0] * 255.0f + 0.5f) << 16) |
                      ((u32)(rgba[1] * 255.0f + 0.5f) <<  8) |
                       (u32)(rgba[2] * 255.0f + 0.5f);
    vk_eng_obj* o = vk_eng_get(surface, VK_ENG_COLOR);
    if (!o) return;
    vk_st_overwritten(o);
    if (vk_rp_clear_on()) {             /* waits for a pass (vk_pclr_flush) */
        memcpy(o->pcv.color.float32, rgba, sizeof o->pcv.color.float32);
        o->pasp = VK_IMAGE_ASPECT_COLOR_BIT;
        if (!vk_pclr_add(surface)) {
            if (s_ptrace) VK_LOG("[pass-trace] clear #%u %ux%u waits%c", surface, o->w, o->h, 10);
            return;
        }
    }
    if (vk_begin()) return;
    VkClearColorValue v;
    memcpy(v.float32, rgba, sizeof v.float32);
    VkImageSubresourceRange r = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    pvkCmdClearColorImage(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL, &v, 1, &r);
    if (s_ts_ns > 0.0) rsx_gpu_clear(2, vk_area(o));
    vk_defer();
}

/* Stencil kept only where a draw uses it (RSX_STENCIL_SKIP=0: every pass loads and stores it).
 * A Crack in Time tests stencil in about 13 draws a frame on two depth targets and clears it to 0
 * several times a frame, while every pass on every depth target moved it in and out of memory.
 * Its texels are known from the last clear until a draw tests or writes them, so passes in
 * between leave it alone, and that draw first gets the cleared value back. */
static int vk_sten_skip_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("RSX_STENCIL_SKIP"); on = !(e && e[0] == '0')
                  && (s_vk.eng_depth_aspect & VK_IMAGE_ASPECT_STENCIL_BIT); }
    return on;
}
/* A draw that tests or writes the stencil of depth target `hd`: its stencil matters from now
 * on. If it was left alone, its value comes back first: as a clear waiting for the next pass
 * (vk_pclr_take folds it into the load op when it fits), or at once when no batch records. */
static void vk_sten_use(u32 hd)
{
    vk_eng_obj* o = hd ? vk_eng_get(hd, VK_ENG_DEPTH) : NULL;
    if (!o || o->sten_live || !vk_sten_skip_on()) return;
    o->sten_live = 1;
    o->pcv.depthStencil.stencil = o->sten_val;
    o->pasp = (o->pclr ? o->pasp : 0) | VK_IMAGE_ASPECT_STENCIL_BIT;   /* a done clear leaves its aspects */
    if (o->pclr || !vk_pclr_add(hd)) return;
    o->pasp &= ~(VkImageAspectFlags)VK_IMAGE_ASPECT_STENCIL_BIT;
    if (vk_begin()) return;
    VkClearDepthStencilValue d = { 0.0f, o->sten_val };
    VkImageSubresourceRange r = { VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1 };
    vk_barrier_image(o->im.img, s_vk.eng_depth_aspect, VK_IMAGE_LAYOUT_GENERAL);
    pvkCmdClearDepthStencilImage(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL, &d, 1, &r);
    vk_defer();
}
static void vk_eng_clear_depth_stencil(void* user, u32 depth, u32 flags,
                                       float depth_value, u8 stencil)
{
    (void)user;
    rsx_fx_depth_written(depth);
    vk_eng_obj* o = vk_eng_get(depth, VK_ENG_DEPTH);
    VkImageAspectFlags clr = 0;
    if (flags & RSX_BE_CLEAR_DEPTH) clr |= VK_IMAGE_ASPECT_DEPTH_BIT;
    if ((flags & RSX_BE_CLEAR_STENCIL) && (s_vk.eng_depth_aspect & VK_IMAGE_ASPECT_STENCIL_BIT))
        clr |= VK_IMAGE_ASPECT_STENCIL_BIT;
    if (!o || !clr) return;
    /* A whole-image stencil clear only sets what its texels hold (vk_sten_use brings the
     * value back before anything reads it); a waiting stencil clear is superseded. */
    if ((clr & VK_IMAGE_ASPECT_STENCIL_BIT) && vk_sten_skip_on()) {
        o->sten_val = stencil; o->sten_live = 0;
        clr &= ~(VkImageAspectFlags)VK_IMAGE_ASPECT_STENCIL_BIT;
        if (o->pclr) { o->pasp &= ~(VkImageAspectFlags)VK_IMAGE_ASPECT_STENCIL_BIT; if (!o->pasp) o->pclr = 0; }
        if (!clr) return;
    }
    /* The scene depth a history pass reads, before a clear takes it (vk_taa_zkeep). */
    if ((clr & VK_IMAGE_ASPECT_DEPTH_BIT) && s_taa.on && depth == s_taa.zkey && s_taa.zframe == s_taa.frame) {
        vk_taa_zkeep();
        s_taa.zdraws = 0; s_taa.zvw = s_taa.zvh = 0;
        if (!(o = vk_eng_get(depth, VK_ENG_DEPTH))) return;
    }
    if (clr & VK_IMAGE_ASPECT_DEPTH_BIT) vk_st_overwritten(o);
    if (vk_rp_clear_on()) {             /* waits for a pass, merged with one waiting already */
        const VkImageAspectFlags had = o->pclr ? o->pasp : 0;
        if (clr & VK_IMAGE_ASPECT_DEPTH_BIT) o->pcv.depthStencil.depth = depth_value;
        if (clr & VK_IMAGE_ASPECT_STENCIL_BIT) o->pcv.depthStencil.stencil = stencil;
        o->pasp = had | clr;
        if (!vk_pclr_add(depth)) {
            if (s_ptrace) VK_LOG("[pass-trace] clear #%u %ux%u (aspects %x) waits%c", depth, o->w, o->h, (unsigned)o->pasp, 10);
            return;
        }
    }
    if (vk_begin()) return;
    VkClearDepthStencilValue d = { depth_value, stencil };
    VkImageSubresourceRange r = { clr, 0, 1, 0, 1 };
    vk_barrier_image(o->im.img, s_vk.eng_depth_aspect, VK_IMAGE_LAYOUT_GENERAL);
    pvkCmdClearDepthStencilImage(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL, &d, 1, &r);
    if (s_ts_ns > 0.0) rsx_gpu_clear(2, vk_area(o));
    vk_defer();
}

/* The named surface becomes the frame: blit it onto the display image, then
 * the existing present does the readback, the PPM dump and the window. */
static void vk_eng_present(void* user, u32 surface)
{
    (void)user;
    rsx_fx_presented();
    /* A frame's history stores (rsx_history_out) before next frame's reads of them, and its
     * reads before next frame's stores into the other image. */
    if (s_taa.wrote && !vk_begin_only(0)) { vk_full_barrier(); (void)vk_defer(); }
    s_taa.wrote = 0;
    vk_vel_presented();
    /* Jitter while the frame just drawn read its history; off a frame after it stops (and
     * before any frame has read one: read_frame 0 is unset, as frame counts from 1). */
    s_taa.frame++;
    s_geo_frame++;
    s_taa.on = s_taa.read_frame && s_taa.read_frame + 1u == s_taa.frame;
    if (s_taa.on) { float j[2]; rsx_fx_jitter(s_taa.frame, j); s_taa.jx = j[0]; s_taa.jy = j[1]; }
    else s_taa.jx = s_taa.jy = 0.0f;
    vk_eng_obj* o = vk_eng_get(surface, VK_ENG_COLOR);
    extern unsigned long long ps3_qpc_us(void);
    const unsigned long long b0 = ps3_qpc_us();
    vk_rbin_age(b0);
#if VK_RT
    if (s_rt.ok && s_rt.late_k && (s_rt_tl_sem || s_rt.native) && (s_bt.recording || !vk_bt_open())) {
        /* PH_RT_LATE: the frame's one trace, after its work; it zeroes the half the frame read,
         * where the next one files, and the next frame's work waits for it on the GPU. */
        const uint64_t v = s_rt.tl_val + 1, half = vk_rt_half();
        int gi = 0;
        if (s_rt.gi_buf) {   /* GI's prepare, after the light shaders' depth stores */
            vk_bt_end_pass();
            vk_full_barrier();
            gi = ph_rt_gi_prepare((void*)s_vk.cmd);
        }
        const int native_gpu = s_rt.native && ph_rt_vk_native_gpu();
        int traced;
        if (native_gpu) {   /* native with ray query: recorded behind the frame's work, in its submit */
            vk_bt_end_pass();
            ph_rt_vk_clear((s_rt.late_half ? 0u : half) * 4u, half * 4u);
            traced = ph_rt_vk_trace_cmd((void*)s_vk.cmd);
            vk_bt_submit(0, VK_NULL_HANDLE, VK_NULL_HANDLE);
        } else {
            if (s_rt.native) {
                vk_bt_submit(1, VK_NULL_HANDLE, VK_NULL_HANDLE);   /* native: traced on the CPU, after the GPU */
            } else {
                s_rt_tl_sig = v;
                vk_bt_submit(0, VK_NULL_HANDLE, VK_NULL_HANDLE);
                s_rt.tl_val = v;
            }
            ph_rt_vk_clear((s_rt.late_half ? 0u : half) * 4u, half * 4u);
            traced = s_rt.native ? ph_rt_vk_trace(0, 0) : ph_rt_vk_trace(v, v + 1);
        }
        if (traced && !s_rt.native) { s_rt.tl_val = v + 1; s_rt_tl_wait = v + 1; }
        s_rt.late_half ^= 1u;
        if (gi && traced && !vk_bt_open()) {   /* its denoiser first in the next submit, which waits for the rays (none traced: no new samples) */
            vk_full_barrier();
            ph_rt_gi_denoise((void*)s_vk.cmd);
            vk_full_barrier();
        }
    }
    s_rt.late_k = 0;
    if (vk_rt_late_keyed()) ph_rt_late_end();
    if (s_rt.ok) vk_rt_grow();
    if (s_rt.gi_want_w) {   /* GI at a larger target's size: between frames (vk_rt_gi_start) */
        const u32 gw = s_rt.gi_want_w, gh = s_rt.gi_want_h;
        s_rt.gi_want_w = s_rt.gi_want_h = 0;
        if (s_rt.ok && s_rt.cap_verts >= VK_RT_CAP_VERTS) vk_rt_gi_start(gw, gh);
    }
    /* Ray-traced shadows: the next frame captures afresh. */
    if (s_rt.ok) { ph_rt_lights(s_rt_lights[0], s_rt_lights[1]); ph_rt_end_frame(); }
    s_rt_lights[0] = s_rt_lights[1] = 0;
#endif
    /* Twice a second, how close the card is: past 88% of its budget new shadow
     * maps stay at the scene's scale; past 95% the engine evicts too. Waiting
     * for an allocation to fail meant a GPU wait for every one that did. */
    { static unsigned long long last, last_ev; unsigned u, bd;
      extern volatile int g_rsx_vram_tight;
      if (b0 - last >= 500000ull && !vk_vram_mb(&u, &bd) && bd) { last = b0;
          const int was = g_rsx_vram_tight;
          if ((unsigned long long)u * 100u > (unsigned long long)bd * 88u) g_rsx_vram_tight = 1;
          else if ((unsigned long long)u * 100u < (unsigned long long)bd * 78u) g_rsx_vram_tight = 0;
          if (was != g_rsx_vram_tight) VK_LOG("video memory %u MB of %u MB budget: shadow maps %s%c", u, bd,
                                              g_rsx_vram_tight ? "at the scene's scale for now" : "back to their own scale", 10);
          if ((unsigned long long)u * 100u > (unsigned long long)bd * 95u && b0 - last_ev >= 5000000ull) {
              last_ev = b0; g_rsx_vram_pressure = 1; } } }
    {   /* Once a minute: how full the GPU's memory is (vk_vram_mb). */
        static unsigned long long last; unsigned u, b;
        if (b0 - last >= 60000000ull) { last = b0;
            if (!vk_vram_mb(&u, &b)) VK_LOG("VRAM: %u MB used of %u MB budget, %u pool blocks of 16 MB, %ld allocations alive; "
                                            "render targets recycled %llu of %llu released; shadow maps at their own scale "
                                            "%llu made, %llu back to the scene's%c", u, b, s_pool_blocks, (long)s_live_allocs,
                                            s_rbin_hits, s_rbin_parked, s_zhi_made, s_zhi_demoted, 10); }
    }
    vk_st_read(o);
    if (o && !vk_begin_only(surface)) {
        vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
        vk_barrier_image(s_vk.color.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
        VkImageBlit blit = {
            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .srcOffsets = { { 0, 0, 0 }, { (int32_t)o->w, (int32_t)o->h, 1 } },
            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .dstOffsets = { { 0, 0, 0 }, { (int32_t)s_vk.width, (int32_t)s_vk.height, 1 } },
        };
        pvkCmdBlitImage(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL,
                        s_vk.color.img, VK_IMAGE_LAYOUT_GENERAL, 1, &blit,
                        (o->w == s_vk.width && o->h == s_vk.height) ? VK_FILTER_NEAREST
                                                                    : VK_FILTER_LINEAR);
        vk_defer();
    }
    s_pw_blit = ps3_qpc_us() - b0;
    const unsigned long long t0 = ps3_qpc_us();
    const int saving = SDL_AtomicGet(&s_pcache_busy);
    vk_cb_present(&s_vk, 0);
    const unsigned long long t1 = ps3_qpc_us();
    vk_pcache_save(0);
    const unsigned long long t2 = ps3_qpc_us();
    /* A present of 30 ms or more: where it went (RSX_HITCH's "present"). */
    if (t2 - t0 + s_pw_blit >= 30000ull) { static int n;
        if (n++ < 200)
            VK_LOG("[present-slow] %.1f ms: blit %.1f, ui %.1f, acquire %.1f, compose+submit %.1f, queue-present %.1f, cache save %.1f%s%c",
                   (t2 - t0 + s_pw_blit) / 1e3, s_pw_blit / 1e3, s_pw_ui / 1e3, s_pw_acq / 1e3, s_pw_sub / 1e3, s_pw_qp / 1e3, (t2 - t1) / 1e3,
                   saving ? " -- pipeline-cache save was running" : "", 10); }
}

static u32 vk_eng_zfeedback(u32 hd);
static int vk_eng_readback(void* user, u32 surface, u32 x, u32 y, u32 w, u32 h,
                           void* out, u32 out_pitch)
{
    s_sync_calls[9]++;
    (void)user;
    vk_eng_obj* o = vk_eng_get(surface, VK_ENG_COLOR);
    if (!o) o = vk_eng_get(surface, VK_ENG_TEXTURE);    /* a depth snapshot (R32F) */
    /* A snapshot read in place (vk_eng_zalias) owns only a view of the depth image:
     * read the whole-target copy of that depth instead (same layout from the origin). */
    if (o && o->zsrc) {
        const u32 c = vk_eng_zfeedback(o->zsrc);
        o = c ? vk_eng_get(c, VK_ENG_TEXTURE) : NULL;
        if (!o) return -1;
    }
    if (!o || !out || !out_pitch || !w || !h ||
        (u64)x + w > vk_lw(o) || (u64)y + h > vk_lh(o)) return -1;
    const size_t tight = (size_t)w * o->bpp;
    if (!o->bpp || out_pitch < tight) return -1;           /* rows would overlap */
    vk_st_read(o);
    vk_buffer st = {0};
    if (vk_create_host_buffer(&st, (VkDeviceSize)tight * h, VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
        vk_destroy_buffer(&st); return -1;
    }
    /* A scaled image goes back to the guest's size first: the region is
     * stretched into a temporary of w x h (averaged for colour; depth is
     * point-sampled, as an average of depths is no depth at all). */
    vk_image down = {0};
    const int scaled = o->w != vk_lw(o) || o->h != vk_lh(o);
    if (scaled && vk_create_image(&down, o->fmt, w, h, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                  VK_IMAGE_ASPECT_COLOR_BIT)) {
        vk_destroy_image(&down); vk_destroy_buffer(&st); return -1;
    }
    int rc = -1;
    if (!vk_begin()) {
        vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
        VkImage src = o->im.img;
        int32_t rx = (int32_t)x, ry = (int32_t)y;
        if (scaled) {
            vk_barrier_image(down.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
            VkImageBlit b = {
                .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                .srcOffsets = { { (int32_t)vk_osx(o, x), (int32_t)vk_osy(o, y), 0 },
                                { (int32_t)vk_osx(o, x + w), (int32_t)vk_osy(o, y + h), 1 } },
                .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                .dstOffsets = { { 0, 0, 0 }, { (int32_t)w, (int32_t)h, 1 } } };
            pvkCmdBlitImage(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL, down.img, VK_IMAGE_LAYOUT_GENERAL, 1, &b,
                            o->fmt == VK_FORMAT_R8G8B8A8_UNORM ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
            vk_full_barrier();
            src = down.img; rx = ry = 0;
        }
        VkBufferImageCopy region = {
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .imageOffset = { rx, ry, 0 }, .imageExtent = { w, h, 1 },
        };
        pvkCmdCopyImageToBuffer(s_vk.cmd, src, VK_IMAGE_LAYOUT_GENERAL, st.buf, 1, &region);
        VkBufferMemoryBarrier hb = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = st.buf, .offset = 0, .size = VK_WHOLE_SIZE,
        };
        pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                              0, 0, NULL, 1, &hb, 0, NULL);
        if (!vk_submit_and_wait() && !vk_invalidate(&st)) {
            for (u32 row = 0; row < h; row++)
                memcpy((u8*)out + (size_t)row * out_pitch, (const u8*)st.ptr + (size_t)row * tight, tight);
            rc = 0;
        }
    }
    vk_destroy_image(&down);
    vk_destroy_buffer(&st);
    return rc;
}

/* ---- E3: textures ---------------------------------------------------------
 * The engine decodes every level to host rows (rsx_texture_decode) and hands
 * them over one upload each; the crossbar is a property of the view, so it
 * becomes the image view's component mapping. Cube maps are not handled yet:
 * the pixel decompiler declares cube units as separate bindings, which the
 * shared set layout does not have, so faces == 6 reports 0 (placeholder). */
static u32 vk_eng_texture_create(void* user, rsx_be_format fmt, u32 w, u32 h,
                                 u32 mips, u32 faces, u32 remap, u32 rsx_fmt)
{
    s_sync_calls[1]++;
    (void)user;
    u32 bpp;
    const VkFormat vf = vk_eng_format(fmt, &bpp);
    const int astc = (fmt == RSX_BE_FMT_ASTC_4X4);
    const int bc = (fmt == RSX_BE_FMT_BC1 || fmt == RSX_BE_FMT_BC2 || fmt == RSX_BE_FMT_BC3 ||
                    fmt == RSX_BE_FMT_BC5 || fmt == RSX_BE_FMT_BC7 || fmt == RSX_BE_FMT_BC4);
    /* Height up to the device limit: a linear 3D texture arrives as its slices
     * stacked into one tall image (rsx_draw_engine.c eng_tex3d_ok). */
    const u32 max_h = rsx_tex_height_limit(s_vk.max_tex_h);   /* Rust, rsx::texmask */
    if (vf == VK_FORMAT_UNDEFINED || !w || !h || w > 4096u || h > max_h || (bc && !s_vk.bc_ok) ||
        (astc && !s_vk.astc_ok))
        return 0;
    const int cube = (faces == 6);
    if (cube && w != h) return 0;            /* Vulkan cube faces are square */
    if (!mips) mips = 1;
    const u32 hd = vk_eng_alloc();
    if (!hd) return 0;
    vk_eng_obj* o = &s_eobj[hd];
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0u, .imageType = VK_IMAGE_TYPE_2D,
        .format = vf, .extent = { w, h, 1 }, .mipLevels = mips, .arrayLayers = cube ? 6u : 1u,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED };
    s_img_why[2]++;
    o->im.sub = 0; o->im.mem = VK_NULL_HANDLE;
    if ((s_vkc[0]++, pvkCreateImage(s_vk.device, &ici, NULL, &o->im.img)) != VK_SUCCESS) goto fail;
    if (vk_image_memory(&o->im) ||
        vk_eng_make_view_ex(o->im.img, vf, mips, vk_remap(remap, rsx_fmt), cube, &o->im.view))
        goto fail;
    o->kind = VK_ENG_TEXTURE; o->fmt = vf; o->w = w; o->h = h; o->cube = (u8)cube;
    o->bpp = (bc || astc) ? 0 : bpp; o->block = (bc || astc) ? bpp : 0;
    /* UNDEFINED -> GENERAL for every level before the uploads arrive: ahead of the
     * batch when it can (vk_bt_pre), so its uploads can go there too. */
    { const VkCommandBuffer pre = vk_upload_hoist_on() ? vk_bt_pre() : VK_NULL_HANDLE;
      if (pre) {
          const VkCommandBuffer main_cmd = s_vk.cmd;
          s_vk.cmd = pre;
          vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
          s_vk.cmd = main_cmd;
          return hd;
      } }
    if (vk_begin()) goto fail;
    vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
    if (vk_defer()) goto fail;
    return hd;
fail:
    vk_destroy_image(&o->im);
    memset(o, 0, sizeof *o);
    return 0;
}

static void vk_eng_texture_upload(void* user, u32 texture, u32 face, u32 mip, u32 w, u32 h,
                                  const void* src, u32 row_bytes, u32 rows)
{
    (void)user;
    vk_eng_obj* o = vk_eng_get(texture, VK_ENG_TEXTURE);
    if (!o || !src || !row_bytes || !rows || face >= (o->cube ? 6u : 1u)) return;
    /* A BC row is a row of 4x4 blocks; the engine's `rows` already counts them. */
    const size_t tight = o->block ? (size_t)((w + 3u) / 4u) * o->block : (size_t)w * o->bpp;
    /* Ahead of the batch when nothing in it has sampled the texture yet (vk_bt_pre). */
    if (vk_upload_hoist_on() && !vk_bt_open() && o->use_epoch != s_bt.epoch) s_upload_pre = vk_bt_pre();
    vk_eng_upload_rows(o->im.img, face, mip, w, h, tight, rows, src, row_bytes);
}

/* A replacement's material maps (rsx_draw_backend.texture_maps), bound beside it
 * whenever it is unit 0 (VK_MAT_BINDING). Sets cached with it go (s_eobj_gen). */
static void vk_eng_texture_maps(void* user, u32 texture, const u32 maps[3])
{
    (void)user;
    vk_eng_obj* o = vk_eng_get(texture, VK_ENG_TEXTURE);
    if (!o) return;
    for (u32 i = 0; i < 3; i++) o->mat[i] = vk_eng_get(maps[i], VK_ENG_TEXTURE) ? maps[i] : 0u;
    s_eobj_gen++;
}

/* A colour target sampled with a unit's crossbar: an extra view of the same
 * image, cached by (surface, crossbar, format) and released with the target. */
static u32 vk_eng_surface_view(void* user, u32 surface, u32 remap, u32 rsx_format)
{
    s_sync_calls[3]++;
    (void)user;
    vk_eng_obj* t = vk_eng_get(surface, VK_ENG_COLOR);
    if (!t) return 0;
    /* Its own views only: a scan of the whole object table here was ~7% of
     * the RSX thread in Zolar Forest. */
    for (u32 i = t->views; i; i = s_eobj[i].next_view)
        if (s_eobj[i].remap == remap && s_eobj[i].rsx_fmt == rsx_format)
            return i;
    const u32 hd = vk_eng_alloc();
    if (!hd) return 0;
    vk_eng_obj* o = &s_eobj[hd];
    if (vk_eng_make_view(t->im.img, t->fmt, 1, vk_remap(remap, rsx_format), &o->im.view)) {
        memset(o, 0, sizeof *o); return 0;
    }
    o->kind = VK_ENG_VIEW; o->fmt = t->fmt; o->w = t->w; o->h = t->h; o->lw = t->lw; o->lh = t->lh;
    o->surface = surface; o->remap = remap; o->rsx_fmt = rsx_format;
    o->next_view = t->views; t->views = hd;
    return hd;
}
/* ---- E4: depth snapshots --------------------------------------------------
 * A depth target read as a texture, which the engine asks for only after a
 * depth-writing draw. Metal resolves it with a fullscreen pass into R32Float;
 * Vulkan can do it with two copies on the GPU, since a D32_SFLOAT depth
 * aspect copies out as 32-bit floats: depth -> buffer -> an R32_SFLOAT
 * texture. Other depth formats would need a conversion pass: they report 0.
 *
 * Each depth target keeps ONE snapshot texture (its handle in `surface`),
 * refilled on every request, so nothing accumulates however often the engine
 * invalidates and asks again; it goes when the depth target goes. */
/* A copy of a colour target as a texture (kept in the target's `surface`
 * field, like a depth target's snapshot), for a draw that samples the target
 * it writes: A Crack in Time resolves its 2x multisampled scene in place, a
 * full-screen pass that reads 0x880000 at 1920x704 and writes it at 960x704.
 * Reading the target itself is undefined; reading guest memory instead (the
 * old fallback) read black and blacked out every frame of gameplay. */
static u32 vk_eng_color_snapshot(void* user, u32 color, u32 w, u32 h)
{
    s_sync_calls[6]++;
    vk_eng_obj* c = vk_eng_get(color, VK_ENG_COLOR);
    if (!c) return 0;
    if (w > vk_lw(c)) w = vk_lw(c);
    if (h > vk_lh(c)) h = vk_lh(c);
    if (!w || !h) return 0;
    const u32 lw = w, lh = h;            /* the guest's size; w,h become the image's */
    w = vk_rsx(w); h = vk_rsy(h);
    if (w > c->w) w = c->w;
    if (h > c->h) h = c->h;
    u32 snap = c->surface;
    vk_eng_obj* t = vk_eng_get(snap, VK_ENG_TEXTURE);
    if (!t || t->w != w || t->h != h || t->fmt != c->fmt) {
        if (t) vk_eng_release(user, snap);
        c->surface = 0;
        snap = vk_eng_alloc();
        if (!snap) return 0;
        c = vk_eng_get(color, VK_ENG_COLOR);
        t = &s_eobj[snap];
        s_img_why[3]++;
        if (vk_create_image(&t->im, c->fmt, w, h,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT)) {
            vk_destroy_image(&t->im); memset(t, 0, sizeof *t); return 0;
        }
        t->kind = VK_ENG_TEXTURE; t->fmt = c->fmt; t->bpp = c->bpp; t->w = w; t->h = h;
        t->lw = lw; t->lh = lh;
        c->surface = snap;
        if (vk_begin_only(color)) return 0;
        vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
        if (vk_defer()) return 0;
    }
    t->lw = lw; t->lh = lh;
    vk_st_read(c);
    if (vk_begin_only(color)) return 0;
    vk_barrier_image(c->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    VkImageCopy rg = { .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                       .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                       .extent = { w, h, 1 } };
    pvkCmdCopyImage(s_vk.cmd, c->im.img, VK_IMAGE_LAYOUT_GENERAL, t->im.img, VK_IMAGE_LAYOUT_GENERAL, 1, &rg);
    return vk_defer() ? 0 : snap;
}

/* Both depth transfer paths record on the same graphics queue. Each
 * vk_begin orders subsequent transfers after earlier use of the buffer. */
static int vk_depth_transfer_buffer(VkDeviceSize need)
{
    vk_buffer* buf = &s_vk.depth_transfer;
    if (buf->size >= need) return 0;
    vk_destroy_buffer(buf);  /* deferred if referenced by a pending batch */
    VkDeviceSize size = 4u << 20;
    while (size < need) size *= 2;
    if (vk_create_device_buffer(buf, size,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
        vk_destroy_buffer(buf);
        return -1;
    }
    return 0;
}

/* vk_eng_zfeedback: the copy path even for a whole-target read. Counts for [gpu-time]-free
 * diagnosis: snapshots read in place, and copies made because a draw had the depth attached. */
static int s_zcopy_force;
static unsigned long long s_zdirect_n, s_zfeedback_n;
static u32 vk_eng_depth_snapshot_sized(void* user, u32 depth, u32 w, u32 h, u32 tw, u32 th)
{
    s_sync_calls[5]++;
    vk_eng_obj* z = vk_eng_get(depth, VK_ENG_DEPTH);
    if (!z) return 0;
    if (s_vk.eng_depth_format != VK_FORMAT_D32_SFLOAT && s_vk.eng_depth_format != VK_FORMAT_D32_SFLOAT_S8_UINT) {
        static int warned_fmt;
        if (!warned_fmt) { VK_LOG("engine: depth snapshots need D32_SFLOAT, this device uses %d\n",
                                  (int)s_vk.eng_depth_format); warned_fmt = 1; }
        return 0;
    }
    if (!tw || !th) { tw = w; th = h; }
    if (tw > 4096u || th > 4096u) return 0;
    if (w > vk_lw(z)) w = vk_lw(z);
    if (h > vk_lh(z)) h = vk_lh(z);
    if (w > tw) w = tw;
    if (h > th) h = th;
    if (!w || !h) return 0;
    /* From here w,h and tw,th are the images' sizes (the depth target's scale). */
    const u32 ltw = tw, lth = th;
    w = vk_osx(z, w); h = vk_osy(z, h); tw = vk_osx(z, tw); th = vk_osy(z, th);
    if (w > z->w) w = z->w;
    if (h > z->h) h = z->h;
    if (w > tw) w = tw;
    if (h > th) h = th;

    /* The whole target, read at its own size: in place (vk_eng_zalias). */
    if (!s_zcopy_force) z->zcopy_ok = 0;
    if (!s_zcopy_force && s_bt.ready && w == z->w && h == z->h && tw == w && th == h) {
        const u32 al = vk_eng_zalias(depth);
        if (!(z = vk_eng_get(depth, VK_ENG_DEPTH))) return 0;
        if (al) { vk_st_read(z); s_zdirect_n++; return al; }
    }

    u32 snap = z->surface;
    vk_eng_obj* t = vk_eng_get(snap, VK_ENG_TEXTURE);
    if (t && (t->w != tw || t->h != th)) {
        /* Read at another size than last time (a depth buffer two passes use
         * at different sizes): swap in the spare if it is that size, and keep
         * this one as the spare -- not a release and a create each time. */
        const u32 sp = z->spare;
        vk_eng_obj* st = vk_eng_get(sp, VK_ENG_TEXTURE);
        z->spare = snap;
        z->surface = 0;
        if (st && st->w == tw && st->h == th) {
            z->surface = snap = sp; t = st;
            t->lw = ltw; t->lh = lth; t->sc = z->sc;
        } else {
            if (st) vk_eng_release(user, sp);
            z = vk_eng_get(depth, VK_ENG_DEPTH);
            t = NULL;
        }
    }
    if (!t || t->w != tw || t->h != th) {
        if (t) vk_eng_release(user, snap);
        z->surface = 0;
        snap = vk_eng_alloc();
        if (!snap) return 0;
        t = &s_eobj[snap];
        s_img_why[4]++;
        if (vk_create_image(&t->im, VK_FORMAT_R32_SFLOAT, tw, th,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT)) {
            vk_destroy_image(&t->im); memset(t, 0, sizeof *t); return 0;
        }
        t->kind = VK_ENG_TEXTURE; t->fmt = VK_FORMAT_R32_SFLOAT; t->bpp = 4; t->w = tw; t->h = th;
        t->lw = ltw; t->lh = lth; t->sc = z->sc;
        /* A depth texture read without a compare gives its depth in R, G and
         * B on the RSX (the units' remap selects that one channel for all
         * three). A one-channel R32F view gave 0 in G and B: A Crack in
         * Time's light composite reads .z of the hero's shadow depth, got 0,
         * and shaded the hero's whole shadow volume uniformly -- a dark
         * square on the ground. */
        { const VkComponentMapping rrr1 = { VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R,
                                            VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_ONE };
          VkImageView v = VK_NULL_HANDLE;
          if (!vk_eng_make_view(t->im.img, VK_FORMAT_R32_SFLOAT, 1, rrr1, &v)) {
              pvkDestroyImageView(s_vk.device, t->im.view, NULL);   /* new: no GPU use yet */
              t->im.view = v;
          } }
        z = vk_eng_get(depth, VK_ENG_DEPTH);          /* same slot; reload for clarity */
        z->surface = snap;
        if (vk_begin_only(depth)) return 0;
        vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
        if (vk_defer()) return 0;
    }
    t->sc = z->sc;
    vk_st_read(z);

    if (vk_depth_transfer_buffer((VkDeviceSize)w * h * 4u)) return 0;
    const VkBuffer scratch = s_vk.depth_transfer.buf;
    int rc = vk_begin_only(depth);              /* reads the depth target, writes its snapshot */
    if (!rc) {
        vk_barrier_image(z->im.img, s_vk.eng_depth_aspect, VK_IMAGE_LAYOUT_GENERAL);
        vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
        if (w < tw || h < th) {                    /* outside the drawn area: far plane */
            const VkClearColorValue far_ = { .float32 = { 1.0f, 1.0f, 1.0f, 1.0f } };
            const VkImageSubresourceRange cr = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            pvkCmdClearColorImage(s_vk.cmd, t->im.img, VK_IMAGE_LAYOUT_GENERAL, &far_, 1, &cr);
            vk_full_barrier();
        }
        VkBufferImageCopy out = { .imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 },
                                  .imageExtent = { w, h, 1 } };
        pvkCmdCopyImageToBuffer(s_vk.cmd, z->im.img, VK_IMAGE_LAYOUT_GENERAL, scratch, 1, &out);
        VkBufferMemoryBarrier bb = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = scratch, .offset = 0, .size = VK_WHOLE_SIZE };
        pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                              0, 0, NULL, 1, &bb, 0, NULL);
        VkBufferImageCopy in = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                                 .imageExtent = { w, h, 1 } };
        pvkCmdCopyBufferToImage(s_vk.cmd, scratch, t->im.img, VK_IMAGE_LAYOUT_GENERAL, 1, &in);
        rc = vk_defer();
        /* Only a copy of the whole target serves a feedback read (vk_eng_zfeedback). */
        if (!rc && w == z->w && h == z->h && tw == w && th == h) z->zcopy_ok = 1;
    }
    /* RSX_VK_ZSNAP_DUMP=<dir>[,<skip>]: after <skip> snapshots (default
     * 20000), the next one of each guest size at the image's own resolution,
     * as z_<guest>_<image>.pgm (0 = near, 255 = far) -- what a
     * shadow map holds at APH_SHADOW_RES. 16 files at most. */
    { static const char* dir = (const char*)-1; static long skip; static unsigned long long calls;
      static u32 done[16][2]; static u32 ndone;
      if (dir == (const char*)-1) { dir = getenv("RSX_VK_ZSNAP_DUMP");
                                    const char* c = dir ? strchr(dir, ',') : NULL; skip = c ? atol(c + 1) : 20000; }
      if (!rc && dir && ++calls > (unsigned long long)skip && ndone < 16) {
          int seen = 0;
          for (u32 i = 0; i < ndone; i++) if (done[i][0] == ltw && done[i][1] == lth) seen = 1;
          vk_buffer hb = {0};
          if (!seen && !vk_create_host_buffer(&hb, (VkDeviceSize)w * h * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT) && !vk_begin()) {
              const VkBufferImageCopy rb = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                                             .imageExtent = { w, h, 1 } };
              pvkCmdCopyImageToBuffer(s_vk.cmd, t->im.img, VK_IMAGE_LAYOUT_GENERAL, hb.buf, 1, &rb);
              vk_full_barrier();
              if (!vk_submit_and_wait() && !vk_invalidate(&hb)) {
                  char path[600], d[512]; snprintf(d, sizeof d, "%s", dir);
                  { char* c = strchr(d, ','); if (c) *c = 0; }
                  snprintf(path, sizeof path, "%s/z_%ux%u_%ux%u.pgm", d, ltw, lth, w, h);
                  FILE* f = fopen(path, "wb");
                  if (f) { fprintf(f, "P5 %u %u 255%c", w, h, 10);
                           const float* px = (const float*)hb.ptr;
                           for (u64 i = 0; i < (u64)w * h; i++) { const float v = px[i] < 0 ? 0 : px[i] > 1 ? 1 : px[i];
                                                                   fputc((int)(v * 255.0f + 0.5f), f); }
                           fclose(f); }
                  done[ndone][0] = ltw; done[ndone][1] = lth; ndone++;
              }
          }
          vk_destroy_buffer(&hb);
      } }
    return rc ? 0 : snap;
}
static u32 vk_eng_depth_snapshot(void* user, u32 depth, u32 w, u32 h)
{
    return vk_eng_depth_snapshot_sized(user, depth, w, h, w, h);
}

/* A draw samples depth `hd` in place (vk_eng_zalias) while `hd` is its own depth
 * attachment: a feedback loop, so it reads a copy instead, the R32F snapshot as before,
 * made once per snapshot request (the engine asks again after every write to it). */
static u32 vk_eng_zfeedback(u32 hd)
{
    vk_eng_obj* z = vk_eng_get(hd, VK_ENG_DEPTH);
    if (!z) return 0;
    if (z->zcopy_ok && vk_eng_get(z->surface, VK_ENG_TEXTURE)) return z->surface;
    const u32 lw = vk_lw(z), lh = vk_lh(z);
    s_zcopy_force = 1;
    const u32 c = vk_eng_depth_snapshot_sized(NULL, hd, lw, lh, lw, lh);
    s_zcopy_force = 0;
    if (c && !(++s_zfeedback_n & (s_zfeedback_n - 1)))   /* 1st, 2nd, 4th, 8th, ... */
        VK_LOG("engine: depth %ux%u read through a copy (%llu copies, %llu in place)%c", lw, lh, s_zfeedback_n, s_zdirect_n, 10);
    return c;
}

/* A scaled depth copy where the depth format cannot be blitted -- every Radeon
 * reports no BLIT for D32_SFLOAT_S8_UINT, and the copy was skipped there. That
 * copy is the depth of A Crack in Time's half-res effects pass, which then ran
 * against an empty depth buffer: fire, smoke and sparks drawn through every
 * wall, smoke cut into bands (GitHub #3, #4, #6, all on AMD). Done instead with
 * operations every Vulkan driver must support: depth aspect -> buffer -> an
 * R32F image, a nearest blit of that to the new size (R32F blits are
 * mandatory), and back through the buffer into the destination's depth aspect.
 * Scratch images and buffer grow on demand; ordered by full barriers. */
static int vk_eng_depth_blit_ok(void)
{
    if (!s_vk.depth_can_blit) {
        VkFormatProperties fp;
        pvkGetPhysicalDeviceFormatProperties(s_vk.phys, s_vk.eng_depth_format, &fp);
        const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
        s_vk.depth_can_blit = (fp.optimalTilingFeatures & need) == need ? 1 : -1;
        if (s_vk.depth_can_blit < 0)
            VK_LOG("engine: depth format %d cannot be blitted; scaled depth copies go through R32F%c",
                   (int)s_vk.eng_depth_format, 10);
    }
    return s_vk.depth_can_blit > 0;
}

static int vk_depth_transfer_image(vk_transfer_image* stage, u32 width, u32 height)
{
    if (stage->width >= width && stage->height >= height) return 0;
    vk_destroy_image(&stage->image);
    stage->width = stage->height = 0;
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (vk_create_image(&stage->image, VK_FORMAT_R32_SFLOAT, width, height,
                        usage, VK_IMAGE_ASPECT_COLOR_BIT)) {
        vk_destroy_image(&stage->image);
        return -1;
    }
    stage->width = width;
    stage->height = height;
    return 0;
}

static int vk_eng_blit_depth_staged(vk_eng_obj* s, u32 sx, u32 sy, u32 sw, u32 sh,
                                    vk_eng_obj* d, u32 dx, u32 dy, u32 dw, u32 dh)
{
    if (vk_depth_transfer_image(&s_vk.depth_src, sw, sh) ||
        vk_depth_transfer_image(&s_vk.depth_dst, dw, dh)) return 0;
    const VkDeviceSize src_pixels = (VkDeviceSize)sw * sh;
    const VkDeviceSize dst_pixels = (VkDeviceSize)dw * dh;
    if (vk_depth_transfer_buffer((src_pixels > dst_pixels ? src_pixels : dst_pixels) * 4u)) return 0;
    const VkBuffer scratch = s_vk.depth_transfer.buf;
    const VkImage a = s_vk.depth_src.image.img, b = s_vk.depth_dst.image.img;
    if (vk_begin()) return 0;
    vk_dirty(d, 0, 0);   /* after the begin, whose flush of d's waiting clear marks it all clear */
    vk_barrier_image(s->im.img, s_vk.eng_depth_aspect, VK_IMAGE_LAYOUT_GENERAL);
    vk_barrier_image(d->im.img, s_vk.eng_depth_aspect, VK_IMAGE_LAYOUT_GENERAL);
    vk_barrier_image(a, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
    vk_barrier_image(b, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
    const VkBufferImageCopy c1 = { .imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 },
                                   .imageOffset = { (int32_t)sx, (int32_t)sy, 0 }, .imageExtent = { sw, sh, 1 } };
    pvkCmdCopyImageToBuffer(s_vk.cmd, s->im.img, VK_IMAGE_LAYOUT_GENERAL, scratch, 1, &c1);
    vk_full_barrier();
    const VkBufferImageCopy c2 = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                                   .imageExtent = { sw, sh, 1 } };
    pvkCmdCopyBufferToImage(s_vk.cmd, scratch, a, VK_IMAGE_LAYOUT_GENERAL, 1, &c2);
    vk_full_barrier();
    const VkImageBlit bl = {
        .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .srcOffsets = { { 0, 0, 0 }, { (int32_t)sw, (int32_t)sh, 1 } },
        .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .dstOffsets = { { 0, 0, 0 }, { (int32_t)dw, (int32_t)dh, 1 } } };
    pvkCmdBlitImage(s_vk.cmd, a, VK_IMAGE_LAYOUT_GENERAL, b, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_NEAREST);
    vk_full_barrier();
    const VkBufferImageCopy c3 = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                                   .imageExtent = { dw, dh, 1 } };
    pvkCmdCopyImageToBuffer(s_vk.cmd, b, VK_IMAGE_LAYOUT_GENERAL, scratch, 1, &c3);
    vk_full_barrier();
    const VkBufferImageCopy c4 = { .imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 },
                                   .imageOffset = { (int32_t)dx, (int32_t)dy, 0 }, .imageExtent = { dw, dh, 1 } };
    pvkCmdCopyBufferToImage(s_vk.cmd, scratch, d->im.img, VK_IMAGE_LAYOUT_GENERAL, 1, &c4);
    { static unsigned long long n; if (!n++) VK_LOG("engine: scaled depth copy through R32F (%ux%u -> %ux%u)%c", sw, sh, dw, dh, 10); }
    return vk_defer() ? 0 : 1;
}

/* NV3089 scaled-image blit between GPU targets, nearest-filtered as the RSX
 * point-samples. A Crack in Time builds the depth buffer of its half-res
 * effects pass this way (960x704 depth -> 512x352): done in guest memory only,
 * that pass ran against an empty depth buffer. */
static int vk_eng_blit(void* user, u32 src, u32 sx, u32 sy, u32 sw, u32 sh,
                       u32 dst, u32 dx, u32 dy, u32 dw, u32 dh)
{
    s_sync_calls[10]++;
    (void)user;
    rsx_fx_depth_written(dst);
    vk_eng_obj* s = vk_eng_get(src, VK_ENG_DEPTH);
    vk_eng_obj* d = s ? vk_eng_get(dst, VK_ENG_DEPTH) : NULL;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    static int fails;
    #define VK_BLIT_FAIL(why) do { if (fails < 12) { fails++; VK_LOG("engine: blit %u -> %u failed: %s (src %u,%u %ux%u of %ux%u, dst %u,%u %ux%u of %ux%u)%c", \
        src, dst, why, sx, sy, sw, sh, s ? vk_lw(s) : 0u, s ? vk_lh(s) : 0u, dx, dy, dw, dh, d ? vk_lw(d) : 0u, d ? vk_lh(d) : 0u, 10); } return 0; } while (0)
    if (!s || !d) {
        const vk_eng_obj* ds = s; (void)ds;
        s = vk_eng_get(src, VK_ENG_COLOR);
        d = s ? vk_eng_get(dst, VK_ENG_COLOR) : NULL;
        aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        if (!s) VK_BLIT_FAIL("source is neither a depth nor a colour target");
        if (!d) VK_BLIT_FAIL("destination is not a target of the same kind");
        if (s->fmt != d->fmt) VK_BLIT_FAIL("formats differ");
    }
    if (!sw || !sh || !dw || !dh || sx + sw > vk_lw(s) || sy + sh > vk_lh(s) ||
        dx + dw > vk_lw(d) || dy + dh > vk_lh(d)) VK_BLIT_FAIL("rectangle outside a target");
    /* Guest rectangles to image rectangles (each at its own target's scale). */
    { const u32 sx1 = vk_osx(s, sx + sw), sy1 = vk_osy(s, sy + sh), dx1 = vk_osx(d, dx + dw), dy1 = vk_osy(d, dy + dh);
      sx = vk_osx(s, sx); sy = vk_osy(s, sy); dx = vk_osx(d, dx); dy = vk_osy(d, dy);
      sw = sx1 - sx; sh = sy1 - sy; dw = dx1 - dx; dh = dy1 - dy; }
    vk_st_read(s); vk_st_read(d);
    if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT && !vk_eng_depth_blit_ok())
        return vk_eng_blit_depth_staged(s, sx, sy, sw, sh, d, dx, dy, dw, dh);
    if (vk_begin()) return 0;
    vk_dirty(d, 0, 0);   /* after the begin, whose flush of d's waiting clear marks it all clear */
    const VkImageAspectFlags bar = (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) ? s_vk.eng_depth_aspect : aspect;
    vk_barrier_image(s->im.img, bar, VK_IMAGE_LAYOUT_GENERAL);
    vk_barrier_image(d->im.img, bar, VK_IMAGE_LAYOUT_GENERAL);
    VkImageBlit b = {
        .srcSubresource = { aspect, 0, 0, 1 },
        .srcOffsets = { { (int32_t)sx, (int32_t)sy, 0 }, { (int32_t)(sx + sw), (int32_t)(sy + sh), 1 } },
        .dstSubresource = { aspect, 0, 0, 1 },
        .dstOffsets = { { (int32_t)dx, (int32_t)dy, 0 }, { (int32_t)(dx + dw), (int32_t)(dy + dh), 1 } },
    };
    pvkCmdBlitImage(s_vk.cmd, s->im.img, VK_IMAGE_LAYOUT_GENERAL, d->im.img, VK_IMAGE_LAYOUT_GENERAL,
                    1, &b, VK_FILTER_NEAREST);
    return vk_defer() ? 0 : 1;
}

/* ---- E2: pipelines and draws ---------------------------------------------
 * A pipeline handle carries the two translated modules and the render state
 * the engine keyed it on. Topology is not part of that key (Metal sets it on
 * the encoder), but Vulkan 1.0 bakes it into the pipeline, so each handle
 * builds its VkPipeline per topology on first use.
 *
 * Bindings are the translator's contract (rsx_shader_spirv.h), and the set
 * layout, pipeline layout, descriptor set and constant UBO are the ones the
 * vtable guest path already creates. Vertex inputs are the engine's compact
 * layout: slot n is a float4 at n*16, at location n, as Metal reads it.
 * Known gaps, stated rather than guessed: vertex-texture units (their
 * samplers s0..s3 would alias the pixel samplers' binding), FP16 and other
 * non-RGBA8 colour targets, depth-only passes, and stencil (the depth format
 * has no stencil aspect yet, so the test is inert). */
/* As many as the engine will ask for (ENG_MAX_PIPELINES). At 512 a level
 * filled the table and every later pipeline failed without a word -- in A
 * Crack in Time the resolve and composite passes, so the scene was rendered
 * into its 960x704 target and the display stayed black. */
#define VK_ENG_MAX_PIPE   (2 * (8192 + 256))   /* the engine retires its own at 8192 (ENG_MAX_PIPELINES), 256 for its
                                                  * helpers', and as many again for texture-mode specialisations */
#define VK_TM_MAX_SPEC    8192                 /* at most this many specialisations alive (vk_tm_pick) */
#define VK_TM_PER_PIPE    4                    /* and per pipeline: a unit read with and without sRGB, say */
#define VK_ENG_TOPOLOGIES 5
#define VK_ENG_FB_CACHE   64

typedef struct vk_eng_pipe {
    int                 used;
    VkShaderModule      vs, fs;
    u64                 vs_hash, fs_hash;   /* their SPIR-V (vk_spv_hash), for pipelinelist.bin */
    u32                 vs_words, fs_words;
    rsx_be_render_state rs;
    u32                 nslots, stride, rt_count;
    u32                 rt_fi;              /* colour format: vk_eng_rt_fi */
    u32                 wpos;               /* its pixel program reads WPOS (baked at the scene's scale) */
    u32                 vneed;              /* vk_vp_xf_first: the bytes of the reordered constant block its VS reads; 0 = the block as given */
    u32                 fx;                 /* VK_FX_*: the frame inputs its pixel program declares */
    u32                 keep;               /* RSX_KEEP_UNIT_<n>: n + 1, the unit whose texture later programs read as rsx_kept_tex */
    u32                 fxp;                /* bytes of rsx_fx_params after its fp_texp (rsx_draw_engine_set_fx_params) */
    u32                 fxh;                /* 1: it reads rsx_fx_half, the half-resolution passes' result (vk_fh_draw) */
    /* Ray-traced shadows (vk_rt_*): its vertex program captures (a scene draw);
     * its pixel program traces, with rt_req (index + 1) its request pass. */
    u32                 rt_cap, rt_trace, rt_req;
    u32                 rt_gx;              /* reads and writes the GI exchange only: set 1 and mode 3, no late bit */
    u32                 rt_plain;           /* a capturing pipeline's twin with the game's own vertex program, 1-based */
    /* Per-object motion (rsx::velocity): a scene pipeline's velocity twin (1-based), and on the
     * twin, the constants its vertex program reads (vel_top) and vel_twin = 1. vel_reader: its
     * pixel program reads rsx_velocity (a blur pass). */
    u32                 vel, vel_top, vel_twin, vel_reader;
    VkPipeline          variant[VK_ENG_TOPOLOGIES];
    /* vk_eng_variant's background builds: 0 none, 1 queued or building,
     * 2 done (ready holds it, or NULL when it failed). */
    SDL_atomic_t        pend[VK_ENG_TOPOLOGIES];
    VkPipeline          ready[VK_ENG_TOPOLOGIES];
    u32                 skipped[VK_ENG_TOPOLOGIES], build_ms[VK_ENG_TOPOLOGIES];
    /* Its programs translated on a background builder when the
     * SPIR-V cache did not have them (vk_eng_pipeline_create): 0 the modules
     * are ready, 1 translating (its draws are skipped), 2 translated (the
     * render thread finishes it: vk_eng_mods_ready), 3 failed. text: both
     * programs' HLSL until then; prog: its program-list record, written once
     * the SPIR-V hashes are known. */
    SDL_atomic_t        mods;
    char*               text[2];
    void*               prog;
    u32                 mods_ms;
    /* Texture-mode specialisations (rsx::fp_texmode, vk_tm_pick). A pipeline whose
     * fragment program passes fetches through rsx_texmode (tm_units, a unit mask)
     * keeps its fragment HLSL (tm_src) until it has VK_TM_PER_PIPE of them; a
     * specialisation is a slot of its own (tm_slot, index + 1) for draws whose units
     * classify as its tm_class, and shares the vertex module of the pipeline it came
     * from (tm_parent, index + 1). */
    char*               tm_src;
    u32                 tm_units, tm_parent;
    u32                 tm_slot[VK_TM_PER_PIPE];
    u8                  tm_class[VK_TM_PER_PIPE][16];
} vk_eng_pipe;

static vk_eng_pipe s_epipe[VK_ENG_MAX_PIPE];

/* rsx::fp_texmode (crates/runtime/src/rsx/fp_texmode.rs). */
extern uint32_t rsx_fp_texmode_units(const char* text);
extern void rsx_fp_texmode_classify(const float* texp, uint32_t units, uint32_t unorm, uint8_t out[16]);
extern int rsx_fp_texmode_specialize(const char* text, const uint8_t cls[16], char* out, uint32_t cap);
/* RSX_FP_TEXMODE_SPEC=0: draws always use the dynamic texture modes' program. Needs
 * the background builders (APH_ASYNC_PIPELINES=1, the default): a specialisation is
 * translated and built there while its draws keep the dynamic program. */
static int vk_tm_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("RSX_FP_TEXMODE_SPEC"); on = !(e && *e == '0'); }
    return on;
}
static u32 s_tm_alive;   /* specialisations in s_epipe */
/* Set while a draw looks up its specialisation: an optional pipeline, so with
 * background builders it is never waited for or made on the render thread. */
static int s_tm_nowait;
/* The background pipeline builder (vk_eng_variant). */
#define VK_AP_QUEUE 1024
#define VK_AP_MAX_THREADS 8
#define VK_AP_TRANSLATE 0xFFu      /* a queue entry that translates a pipeline's programs */
static struct {
    /* th: the first builder (non-NULL while the builders run); more: the rest
     * (APH_ASYNC_PIPELINE_THREADS, default 2: gameplay keeps the other cores). Each has its own cache. */
    SDL_Thread* th; SDL_Thread* more[VK_AP_MAX_THREADS]; u32 nth;
    VkPipelineCache caches[VK_AP_MAX_THREADS];
    u32 translated, translate_logged;
    SDL_mutex* mu; SDL_cond* cv; int stop, off;
    struct { u32 pipe, topo; VkRenderPass rp; } q[VK_AP_QUEUE];
    u32 head, tail;
    u32 built, logged, merged;
    SDL_atomic_t active;   /* builds queued or running */
    /* Its own pipeline cache: the driver locks a cache for a whole compile,
     * and the render thread's quick "is it cached" check on the main one
     * waited out every background compile (first test: 195 and 591 ms
     * stalls matching two compiles). Merged into the main one before that
     * is saved (vk_pcache_save). One per builder (caches). */
} s_ap;

/* Finished pipeline objects outlive their creation caches. Merge the
 * private caches only when their data will be saved. */
static void vk_prewarm_release_caches(int merge_into_main)
{
    if (!SDL_AtomicCAS(&s_pw_merge, 1, 2)) return;
    if (merge_into_main) {
        VkPipelineCache sources[VK_PW_MAX_WORKERS];
        u32 n = 0;
        for (u32 i = 0; i < VK_PW_MAX_WORKERS; i++) if (s_pw_cache[i]) sources[n++] = s_pw_cache[i];
        if (n && pvkMergePipelineCaches(s_vk.device, s_g.pcache, n, sources) == VK_SUCCESS)
            s_g.pcache_dirty++;
    }
    for (u32 i = 0; i < VK_PW_MAX_WORKERS; i++) if (s_pw_cache[i]) {
        pvkDestroyPipelineCache(s_vk.device, s_pw_cache[i], NULL);
        s_pw_cache[i] = VK_NULL_HANDLE;
    }
}

/* Save background builder pipelines after prewarm finishes using the cache. */
static void vk_ap_merge(void)
{
    if (!s_ap.nth || !s_ap.caches[0] || s_ap.merged == s_ap.built || SDL_AtomicGet(&s_pw_running)) return;
    if (pvkMergePipelineCaches(s_vk.device, s_g.pcache, s_ap.nth, s_ap.caches) == VK_SUCCESS) s_ap.merged = s_ap.built;
}

static struct {
    VkRenderPass rp[2][RSX_BE_MAX_COLOR_TARGETS + 1];   /* by colour format, colour count */
    VkRenderPass rp_zonly[2];                            /* by colour format: vk_eng_make_render_pass */
    struct { u32 key[RSX_BE_MAX_COLOR_TARGETS + 1]; VkFramebuffer fb; } fb[VK_ENG_FB_CACHE];
    u32          fb_count;
    vk_image     scratch_depth;                          /* when no zeta is bound */
    u32          scratch_w, scratch_h;
    vk_image     zfree_depth;                            /* draws that ignore depth (vk_eng_zfree_depth) */
    u32          zfree_w, zfree_h;
    u32          pipeline;
    u32          vs_bytes, ps_bytes;
    u32          tex[RSX_BE_MAX_TEXTURES];
    rsx_be_sampler_desc samp[RSX_BE_MAX_TEXTURES];
    u32          tex_mask;
    float        vp[4];
    u32          sc[4];
    int          have_vp, have_sc;
    u32          stencil_ref;
    vk_buffer    indices;
    u32          warned;
    u8*          vs_shadow;   /* (unused: see vs_src) */
    const u8*    vs_src;      /* batched mode: the engine's constant block, copied
                               * into the arena per draw. The engine's buffers
                               * persist and are rebound whenever they change, so
                               * a pointer saves a 7.5 KB copy per draw. */
    u8*          ps_shadow;
    /* Reuse between consecutive draws of one command buffer: a constant
     * block, the descriptor set, the bound pipeline and dynamic state stay
     * as they were unless something changed (all of it per draw was ~15% of
     * the RSX thread in Zolar Forest). */
    int          vs_dirty, ps_dirty, tex_dirty;
    u32          reuse_epoch, last_obj_gen;
    VkDeviceSize last_uvo, last_upo;
    u32          last_vsb, last_psb;
    u32          last_vlay;   /* the VS block at last_uvo: 0 as given, else that many bytes of the reordered block (vk_vp_xf_first) */
    VkDescriptorSet last_set, bound_set;
    VkDeviceSize bound_uvo, bound_upo;
    VkPipeline   last_pipe;
    u32          dyn_epoch, dyn_w, dyn_h, dyn_ref, dyn_have_vp, dyn_have_sc;
    float        dbias_units, dbias_factor, dyn_dbu, dyn_dbf;   /* polygon offset */
    float        blend_c[4], dyn_blend_c[4];   /* SET_BLEND_COLOR, for the pipelines that use it */
    int          blend_c_on;           /* the draw's pipeline blends with it (vk_rs_blend_const) */
    float        dyn_vp[4];
    float        jx, jy, dyn_jx, dyn_jy;   /* this draw's viewport jitter (vk_taa_jitter) */
    u32          dyn_sc[4];
    float        fb_sc, dyn_fbsc;      /* the draw's targets' scale (s_rs, or a shadow map's) */
    u32          zrt[2];               /* by colour format: the colour image a depth-only
                                          pass into a shadow map draws with (vk_eng_draw) */
} s_e2;

/* A released engine object's number can go to another object: a frame input bound to it is
 * unbound (bound again when a draw wants it). */
static void vk_fx_unbind(u32 handle)
{
    if (handle && s_taa.tex == handle) s_taa.tex = 0;
    if (handle && s_taa.out == handle) s_taa.out = 0;
    if (handle && s_fx.hout == handle) s_fx.hout = 0;
    if (handle && s_fx.hgain == handle) s_fx.hgain = 0;
    if (handle && s_hdrg.img == handle) { s_hdrg.img = 0; s_hdrg.fresh = 0; s_hdrg.view = VK_NULL_HANDLE; }
    if (handle && s_taa.ztex == handle) s_taa.ztex = 0;
    if (!handle || (s_fx.depth != handle && s_fx.color != handle && s_fx.kept != handle && s_fx.hist != handle &&
                    s_fx.kept2 != handle)) return;
    if (s_fx.hist == handle) s_fx.hist = 0;
    if (s_fx.depth == handle) s_fx.depth = 0;
    if (s_fx.color == handle) s_fx.color = 0;
    if (s_fx.kept == handle) s_fx.kept = 0;
    if (s_fx.kept2 == handle) s_fx.kept2 = 0;
    s_e2.tex_dirty = 1;
}

/* One sampler per distinct guest sampler state (filters, wraps, LOD range,
 * border class), found by hash. v62 kept 64 and gave every state after the
 * 64th the null backend's nearest + repeat sampler, so the longer a session
 * ran -- a heavy fight brings new effects -- the more textures came out as
 * hard-edged texel squares tiled past their edges: the owner's "boxes over
 * enemies and explosions". Vulkan allows 4000 samplers (NVIDIA's limit). */
#define VK_ENG_SAMP_CACHE 1024
#define VK_ENG_SAMP_HASH  2048
static struct { u64 key; VkSampler s; } s_esamp[VK_ENG_SAMP_CACHE];
static u32 s_esamp_count;
static u16 s_esamp_hash[VK_ENG_SAMP_HASH];   /* s_esamp index + 1; 0 = empty */
static u32 vk_esamp_slot(u64 key)
{
    u64 h = key * 0x9E3779B97F4A7C15ull;
    return (u32)(h >> 53) & (VK_ENG_SAMP_HASH - 1u);
}

/* The texture-filter options (anisotropy, trilinear) for the samplers built
 * from here on: the cached ones are retired -- destroyed once the GPU is done
 * with the batches that may use them -- and descriptor sets rebuilt. The
 * settings menu changes these live. */
static void vk_apply_filter_options(const rsx_host_options* o)
{
    const float a = (o->aniso >= 2 && s_vk.max_aniso >= 2.0f) ? (float)o->aniso : 0.0f;
    s_vk.aniso = a > s_vk.max_aniso ? s_vk.max_aniso : a;
    s_vk.trilinear = o->trilinear;
    for (u32 i = 0; i < s_esamp_count; i++)
        if (!vk_bt_push(6, (uint64_t)(uintptr_t)s_esamp[i].s, 0, 0))
            pvkDestroySampler(s_vk.device, s_esamp[i].s, NULL);
    s_esamp_count = 0;
    memset(s_esamp_hash, 0, sizeof s_esamp_hash);
    s_e2.tex_dirty = 1;
    VK_LOG("texture filtering: anisotropic %.0fx, trilinear %s\n", (double)s_vk.aniso, s_vk.trilinear ? "on" : "off");
}

/* Only the framebuffers with `handle` among their attachments. Releasing a
 * target dropped every framebuffer -- and the open render pass -- and A
 * Crack in Time releases a few a frame (depth-as-colour targets and depth
 * snapshots follow the size a depth buffer is used at), so ~20 framebuffers
 * were rebuilt every frame in Axiom City. */
static void vk_eng_drop_framebuffers_using(u32 handle)
{
    u32 keep = 0;
    for (u32 i = 0; i < s_e2.fb_count; i++) {
        int uses = 0;
        for (u32 k = 0; k <= RSX_BE_MAX_COLOR_TARGETS; k++) if (s_e2.fb[i].key[k] == handle) uses = 1;
        if (!uses) { if (keep != i) s_e2.fb[keep] = s_e2.fb[i]; keep++; continue; }
        if (s_e2.fb[i].fb == s_bt.fb) {               /* the open pass draws into it */
            if (s_bt.recording) vk_bt_end_pass();
            s_bt.fb = VK_NULL_HANDLE;
        }
        if (s_e2.fb[i].fb && !vk_bt_defer_framebuffer(s_e2.fb[i].fb))
            pvkDestroyFramebuffer(s_vk.device, s_e2.fb[i].fb, NULL);
    }
    s_e2.fb_count = keep;
}

static void vk_eng_drop_framebuffers(void)
{
    if (s_bt.recording) vk_bt_end_pass();      /* the open pass may be using one */
    for (u32 i = 0; i < s_e2.fb_count; i++)
        if (s_e2.fb[i].fb && !vk_bt_defer_framebuffer(s_e2.fb[i].fb))
            pvkDestroyFramebuffer(s_vk.device, s_e2.fb[i].fb, NULL);
    s_e2.fb_count = 0;
    s_bt.fb = VK_NULL_HANDLE;
}

/* Colour target formats with a render pass of their own: 0 RGBA8, 1 RGBA16F
 * (SET_SURFACE_FORMAT 0xB -- A Crack in Time draws its pause-menu backdrop
 * into a 240x176 one; without it the menu opened on the magenta "missing
 * texture" for a frame). -1 for any other. */
static int vk_eng_rt_fi(VkFormat f)
{
    return f == VK_FORMAT_R8G8B8A8_UNORM ? 0 : f == VK_FORMAT_R16G16B16A16_SFLOAT ? 1 : -1;
}

/* The render pass for `n` colour attachments of format `fi` plus depth,
 * LOAD/STORE in GENERAL like the vtable path's: clears are separate
 * operations. */
/* zonly: the colour attachments are neither loaded nor stored -- a depth-only
 * pass into a shadow map with the scratch colour image (vk_eng_zonly_color),
 * which nothing reads, so no pass moves its pixels in or out of memory.
 * Compatible with the LOAD/STORE pass (load and store ops do not count), so
 * the same pipelines and framebuffers serve both. */
/* cmask: the attachments it clears as it begins instead of loading (bit i colour
 * i, bit 4 depth, bit 5 stencil; vk_pclr_take), also compatible. Bit 7: the depth
 * attachment's stencil matters to nobody (vk_eng_obj sten_live 0): neither loaded nor stored. */
static VkRenderPass vk_eng_make_render_pass(u32 n, u32 fi, int zonly, u32 cmask)
{
    VkAttachmentDescription att[RSX_BE_MAX_COLOR_TARGETS + 1];
    VkAttachmentReference   cref[RSX_BE_MAX_COLOR_TARGETS];
    for (u32 i = 0; i <= n; i++) {
        const int discard = zonly && i < n;
        const int clear = i < n ? (int)((cmask >> i) & 1u) : (int)((cmask >> 4) & 1u);
        att[i] = (VkAttachmentDescription){
            .format = (i < n) ? (fi ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM) : s_vk.eng_depth_format,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = discard ? VK_ATTACHMENT_LOAD_OP_DONT_CARE
                    : clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = discard ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = (i == n && (cmask & 32u)) ? VK_ATTACHMENT_LOAD_OP_CLEAR
                           : (i == n && (cmask & 128u)) ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD,
            .stencilStoreOp = (i == n && (cmask & 128u) && !(cmask & 32u)) ? VK_ATTACHMENT_STORE_OP_DONT_CARE
                                                                            : VK_ATTACHMENT_STORE_OP_STORE,
            .initialLayout = VK_IMAGE_LAYOUT_GENERAL, .finalLayout = VK_IMAGE_LAYOUT_GENERAL };
        /* cmask bit 6: the depth attachment is the scratch depth, which no pass
         * hands on to another: it starts at the far plane and is not stored. */
        if (i == n && (cmask & 64u))
            att[i] = (VkAttachmentDescription){
            .format = s_vk.eng_depth_format, .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_GENERAL, .finalLayout = VK_IMAGE_LAYOUT_GENERAL };
        if (i < n) cref[i] = (VkAttachmentReference){ i, VK_IMAGE_LAYOUT_GENERAL };
    }
    VkAttachmentReference dref = { n, VK_IMAGE_LAYOUT_GENERAL };
    VkSubpassDescription sub = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                                 .colorAttachmentCount = n, .pColorAttachments = cref,
                                 .pDepthStencilAttachment = &dref };
    VkRenderPassCreateInfo rci = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                                   .attachmentCount = n + 1, .pAttachments = att,
                                   .subpassCount = 1, .pSubpasses = &sub };
    VkRenderPass rp = VK_NULL_HANDLE;
    if (pvkCreateRenderPass(s_vk.device, &rci, NULL, &rp) != VK_SUCCESS) rp = VK_NULL_HANDLE;
    return rp;
}

static VkRenderPass vk_eng_render_pass(u32 n, u32 fi)
{
    if (n < 1 || n > RSX_BE_MAX_COLOR_TARGETS || fi > 1) return VK_NULL_HANDLE;
    if (!s_e2.rp[fi][n]) s_e2.rp[fi][n] = vk_eng_make_render_pass(n, fi, 0, 0);
    return s_e2.rp[fi][n];
}
static VkRenderPass vk_eng_render_pass_zonly(u32 fi)
{
    if (fi > 1) return VK_NULL_HANDLE;
    if (!s_e2.rp_zonly[fi]) s_e2.rp_zonly[fi] = vk_eng_make_render_pass(1, fi, 1, 0);
    return s_e2.rp_zonly[fi];
}
/* RSX_ZFREE=0: draws that neither test depth nor stencil keep the bound zeta as
 * their pass's depth, and the scratch depth is loaded and stored like any other. */
static int vk_zfree_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("RSX_ZFREE"); on = !(e && e[0] == '0'); }
    return on;
}

/* The pass of vk_eng_render_pass (or _zonly) that clears the cmask attachments as it
 * begins; made on first use. VK_NULL_HANDLE if it cannot be made. */
static VkRenderPass s_rp_clr[2][RSX_BE_MAX_COLOR_TARGETS + 1][2][256];
static VkRenderPass vk_eng_render_pass_clearing(u32 n, u32 fi, u32 zonly, u32 cmask)
{
    if (n < 1 || n > RSX_BE_MAX_COLOR_TARGETS || fi > 1 || cmask >= 256u) return VK_NULL_HANDLE;
    VkRenderPass* p = &s_rp_clr[fi][n][zonly ? 1 : 0][cmask];
    if (!*p) *p = vk_eng_make_render_pass(n, fi, zonly ? 1 : 0, cmask);
    return *p;
}

/* Tables carried from the Metal backend, itself copied from the D3D12 live
 * draw engine a title has shipped on. */
static VkBlendFactor vk_gcm_blend_factor(u32 f)
{
    switch (f) {
    case 0x0000: return VK_BLEND_FACTOR_ZERO;
    case 0x0001: return VK_BLEND_FACTOR_ONE;
    case 0x0300: return VK_BLEND_FACTOR_SRC_COLOR;
    case 0x0301: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 0x0302: return VK_BLEND_FACTOR_SRC_ALPHA;
    case 0x0303: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 0x0304: return VK_BLEND_FACTOR_DST_ALPHA;
    case 0x0305: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 0x0306: return VK_BLEND_FACTOR_DST_COLOR;
    case 0x0307: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case 0x0308: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case 0x8001: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case 0x8002: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case 0x8003: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case 0x8004: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    default:     return VK_BLEND_FACTOR_ONE;
    }
}
static VkBlendOp vk_gcm_blend_op(u32 e)
{
    switch (e) {
    case 0x8007: return VK_BLEND_OP_MIN;
    case 0x8008: return VK_BLEND_OP_MAX;
    case 0x800A: return VK_BLEND_OP_SUBTRACT;
    case 0x800B: return VK_BLEND_OP_REVERSE_SUBTRACT;
    default:     return VK_BLEND_OP_ADD;                  /* FUNC_ADD 0x8006 */
    }
}
static VkCompareOp vk_gcm_compare(u32 f)
{
    return (f >= 0x0200u && f <= 0x0206u) ? (VkCompareOp)(f - 0x0200u) : VK_COMPARE_OP_ALWAYS;
}
static VkStencilOp vk_gcm_stencil_op(u32 op)
{
    switch (op) {
    case 0x0000: return VK_STENCIL_OP_ZERO;
    case 0x1E01: return VK_STENCIL_OP_REPLACE;
    case 0x1E02: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
    case 0x1E03: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
    case 0x150A: return VK_STENCIL_OP_INVERT;
    case 0x8507: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
    case 0x8508: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
    default:     return VK_STENCIL_OP_KEEP;               /* GL_KEEP 0x1E00 */
    }
}
static VkStencilOpState vk_gcm_stencil_face(u32 func, u32 fail, u32 zfail, u32 zpass,
                                            u32 cmp_mask, u32 write_mask)
{
    VkStencilOpState s = { .failOp = vk_gcm_stencil_op(fail), .passOp = vk_gcm_stencil_op(zpass),
                           .depthFailOp = vk_gcm_stencil_op(zfail),
                           .compareOp = vk_gcm_compare(func),
                           .compareMask = cmp_mask & 0xFFu, .writeMask = write_mask & 0xFFu,
                           .reference = 0 };                /* dynamic */
    return s;
}

/* RSX_ENG_STATS: shader translations / engine pipeline variants built, and
 * the render-thread time they took. */
static unsigned long long s_vkt_spv, s_vkt_spv_us, s_vkt_var, s_vkt_var_us;

/* A SPIR-V program's name in pipelinelist.bin: FNV-1a over its words. */
static u64 vk_spv_hash(const u32* w, u32 n)
{
    u64 h = 1469598103934665603ull ^ n;
    for (u32 i = 0; i < n; i++) { h ^= w[i]; h *= 1099511628211ull; }
    return h;
}

static int vk_eng_translate(const char* hlsl, int stage, VkShaderModule* out, u64* hash, u32* nwords)
{
    u32 words = 0;
    const unsigned long long _t0 = ps3_qpc_us();
    s_vkt_spv++;
    const int bad = rsx_hlsl_to_spirv(hlsl, stage, s_g.spv, VK_SPV_WORDS, &words, s_g.log, sizeof s_g.log) || !words;
    s_vkt_spv_us += ps3_qpc_us() - _t0;
    if (bad) {
        VK_LOG("engine: %s translation failed: %s\n",
               stage == RSX_SHADER_STAGE_VERTEX ? "vertex" : "fragment", s_g.log);
        return -1;
    }
    VkShaderModuleCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize = (size_t)words * 4u, .pCode = s_g.spv };
    *hash = vk_spv_hash(s_g.spv, words);
    *nwords = words;
    return pvkCreateShaderModule(s_vk.device, &ci, NULL, out) == VK_SUCCESS ? 0 : -1;
}

/* ---- programlist.bin: what each pipeline's shader text was generated from ----
 * RSX_PROGRAM_LIST=<file> (main.cpp: programlist.bin next to the exe): each new program pair the engine
 * builds a pipeline from -- its rsx_prog_inputs and both programs' bytes, with
 * the SPIR-V hashes the text translated to then -- appended once
 * ("RSXPRG01", then records { u32 bytes, vk_prog_hdr, vp bytes, fp bytes,
 * u32 check }). The shader prepare regenerates the text from these with the
 * current translator: where a program's SPIR-V changed (a shader-text change
 * in a new build), pipelinelist.bin is remapped to the new programs before its
 * variants are built, so the cache follows the text instead of missing it. */
#define VK_PROG_MAX_BYTES (64u << 20)
static const char kProgMagic[8] = { 'R', 'S', 'X', 'P', 'R', 'G', '0', '2' };

typedef struct vk_prog_hdr {
    u64 key;                  /* vk_fnv1a64 of inputs + bytes: one record per program pair */
    u64 vs_hash, fs_hash;     /* their SPIR-V when recorded (vk_spv_hash) */
    u32 vs_words, fs_words;
    rsx_prog_inputs in;
} vk_prog_hdr;

static struct {
    FILE* f;
    u64*  seen;
    u32   cap, n;
    long  bytes;
} s_pg;

static int vk_pg_seen(u64 k)
{
    if (2u * (s_pg.n + 1u) > s_pg.cap) {
        const u32 cap = s_pg.cap ? s_pg.cap * 2u : 4096u;
        u64* t = (u64*)calloc(cap, sizeof *t);
        if (!t) return 1;
        for (u32 i = 0; i < s_pg.cap; i++) {
            if (!s_pg.seen[i]) continue;
            u32 j = (u32)(s_pg.seen[i] ^ (s_pg.seen[i] >> 32)) & (cap - 1u);
            while (t[j]) j = (j + 1u) & (cap - 1u);
            t[j] = s_pg.seen[i];
        }
        free(s_pg.seen); s_pg.seen = t; s_pg.cap = cap;
    }
    u32 j = (u32)(k ^ (k >> 32)) & (s_pg.cap - 1u);
    while (s_pg.seen[j]) { if (s_pg.seen[j] == k) return 1; j = (j + 1u) & (s_pg.cap - 1u); }
    s_pg.seen[j] = k; s_pg.n++;
    return 0;
}

static u64 vk_prog_key(const rsx_prog_inputs* in, const u8* vp, const u8* fp)
{
    u64 k = vk_fnv1a64(in, sizeof *in, 1469598103934665603ull);
    if (vp && in->vp_bytes) k = vk_fnv1a64(vp, in->vp_bytes, k);
    if (fp && in->fp_bytes) k = vk_fnv1a64(fp, in->fp_bytes, k);
    return k ? k : 1u;
}

/* One record from f at its current position: 1 read, 0 end, -1 torn. *vp / *fp point
 * into buf (cap bytes). */
static int vk_prog_read(FILE* f, vk_prog_hdr* h, u8* buf, u32 cap, const u8** vp, const u8** fp)
{
    u32 len = 0;
    if (fread(&len, 4, 1, f) != 1) return 0;
    if (len < sizeof *h + 4u || len - sizeof *h - 4u > cap) return -1;
    if (fread(h, sizeof *h, 1, f) != 1) return -1;
    const u32 nb = len - (u32)sizeof *h - 4u;
    u32 check = 0;
    if ((nb && fread(buf, 1, nb, f) != nb) || fread(&check, 4, 1, f) != 1) return -1;
    if (h->in.vp_bytes + h->in.fp_bytes != nb) return -1;
    u32 c = vk_fnv1a32((const u8*)h, (u32)sizeof *h);
    for (u32 i = 0; i < nb; i++) { c ^= buf[i]; c *= 16777619u; }
    if (c != check) return -1;
    *vp = buf; *fp = buf + h->in.vp_bytes;
    return 1;
}

static void vk_prog_write(FILE* f, const vk_prog_hdr* h, const u8* vp, const u8* fp)
{
    const u32 nb = h->in.vp_bytes + h->in.fp_bytes;
    const u32 len = (u32)sizeof *h + nb + 4u;
    u32 c = vk_fnv1a32((const u8*)h, (u32)sizeof *h);
    for (u32 i = 0; i < h->in.vp_bytes; i++) { c ^= vp[i]; c *= 16777619u; }
    for (u32 i = 0; i < h->in.fp_bytes; i++) { c ^= fp[i]; c *= 16777619u; }
    fwrite(&len, 4, 1, f);
    fwrite(h, sizeof *h, 1, f);
    if (h->in.vp_bytes) fwrite(vp, 1, h->in.vp_bytes, f);
    if (h->in.fp_bytes) fwrite(fp, 1, h->in.fp_bytes, f);
    fwrite(&c, 4, 1, f);
}

/* vk_pcache_init: index the file (a torn tail is cut off) and keep it open to append. */
static void vk_prog_open(void)
{
    const char* path = vk_prog_list_path();
    if (!path || !*path) return;
    u8* buf = (u8*)malloc(256u * 1024u);
    long good = 8;
    int fresh = 1;
    FILE* f = buf ? fopen(path, "rb") : NULL;
    if (f) {
        char m[8];
        if (fread(m, 1, 8, f) == 8 && !memcmp(m, kProgMagic, 8)) {
            fresh = 0;
            vk_prog_hdr h; const u8* vp; const u8* fp;
            for (;;) {
                const int r = vk_prog_read(f, &h, buf, 256u * 1024u, &vp, &fp);
                if (r <= 0) break;
                vk_pg_seen(h.key);
                good = ftell(f);
            }
        }
        fclose(f);
    }
    free(buf);
    if (fresh) {
        s_pg.f = fopen(path, "wb");
        if (s_pg.f) { fwrite(kProgMagic, 1, 8, s_pg.f); fflush(s_pg.f); }
        good = 8;
    } else {
        s_pg.f = fopen(path, "r+b");                       /* cut a torn tail: append after the last good record */
        if (s_pg.f) fseek(s_pg.f, good, SEEK_SET);
    }
    s_pg.bytes = good;
    VK_LOG("program list: %s, %u programs%s\n", path, s_pg.n, s_pg.f ? "" : " (cannot write)");
}

static void vk_prog_close(void)
{
    if (s_pg.f) fclose(s_pg.f);
    free(s_pg.seen);
    memset(&s_pg, 0, sizeof s_pg);
}

/* vk_eng_pipeline_create: the engine's inputs for P's record, taken while
 * they are current (the record is written once the SPIR-V hashes are known,
 * vk_prog_commit). NULL when there is nothing to record. */
static void* vk_prog_snap(void)
{
    const rsx_prog_inputs* in = rsx_draw_engine_cur_prog;
    if (!s_pg.f || !in || in->version != RSX_PROG_INPUTS_VERSION) return NULL;
    const u8* vp = rsx_draw_engine_cur_vp;
    const u8* fp = rsx_draw_engine_cur_fp;
    if (!in->fixed && (!vp || !fp)) return NULL;
    const u64 k = vk_prog_key(in, vp, fp);
    if (vk_pg_seen(k)) return NULL;
    const long add = (long)(sizeof(vk_prog_hdr) + 8u + in->vp_bytes + in->fp_bytes);
    if (s_pg.bytes + add > (long)VK_PROG_MAX_BYTES) return NULL;
    vk_prog_hdr* h = (vk_prog_hdr*)calloc(1, sizeof *h + in->vp_bytes + in->fp_bytes);
    if (!h) return NULL;
    h->key = k;
    h->in = *in;
    if (vp) memcpy((u8*)(h + 1), vp, in->vp_bytes);
    if (fp) memcpy((u8*)(h + 1) + in->vp_bytes, fp, in->fp_bytes);
    s_pg.bytes += add;   /* counted now: records still being translated count against the cap too */
    return h;
}

/* P's record, with its programs' SPIR-V hashes: written and freed. */
static void vk_prog_commit(vk_eng_pipe* P)
{
    vk_prog_hdr* hp = (vk_prog_hdr*)P->prog;
    P->prog = NULL;
    if (!hp) return;
    if (!s_pg.f) { free(hp); return; }
    vk_prog_hdr h = *hp;
    const u8* vp = (const u8*)(hp + 1);
    const u8* fp = vp + h.in.vp_bytes;
    h.vs_hash = P->vs_hash; h.vs_words = P->vs_words;
    h.fs_hash = P->fs_hash; h.fs_words = P->fs_words;
    vk_prog_write(s_pg.f, &h, vp, fp);
    free(hp);
    if (fflush(s_pg.f) != 0) {
        VK_LOG("program list: write failed; no more programs recorded this run%c", 10);
        fclose(s_pg.f); s_pg.f = NULL;
    }
}

/* The vertex constant block is 512 constants then the viewport transform
 * (8,224 bytes), and every change put all of it into the batch arena: ~80% of
 * the arena's bytes, though most programs read a few dozen constants. A
 * program's text puts the transform first instead, so the constants it reads
 * are a prefix of the block: the draw uploads that prefix (vk_eng_draw_batched)
 * and the arena holds a fraction. A program indexing constants by an address
 * register may read any of them and takes the whole block. Rewrites vs (a
 * copy) and returns the bytes it reads, or 0 when the text does not declare
 * the block this way (it then keeps the engine's layout). Batched mode only:
 * the direct path binds the engine's block as it is. */
#define VK_VP_BLOCK ((512u + 2u) * 16u)
static u32 vk_vp_xf_first(char* vs)
{
    static const char decl[] = "    float4 vp_c[512];\n    float4 vp_posscale;\n    float4 vp_posoffset;\n";
    static const char xf1st[] = "    float4 vp_posscale;\n    float4 vp_posoffset;\n    float4 vp_c[512];\n";
    char* d = strstr(vs, decl);
    if (!d || strstr(d + 1, decl)) return 0;
    memcpy(d, xf1st, sizeof xf1st - 1);
    const char* own = d + (sizeof xf1st - 1) - (sizeof "vp_c[512];\n" - 1);   /* the declaration */
    u32 top = 0;   /* one past the highest constant read */
    for (const char* p = vs; (p = strstr(p, "vp_c[")) != NULL; p += 5) {
        if (p == own) continue;
        if (p[5] < '0' || p[5] > '9') return VK_VP_BLOCK;          /* relative: any of them */
        const unsigned long i = strtoul(p + 5, NULL, 10);
        if (i >= 512u) return VK_VP_BLOCK;
        if (i + 1u > top) top = (u32)i + 1u;
    }
    return 32u + top * 16u;
}

/* Whether draws move the viewport transform first (vk_vp_xf_first): they do once the
 * batching is ready, which every run has unless PS3RECOMP_VK_SYNC. The pipeline list's
 * regenerate pass runs before that init, so it asks this instead of s_bt.ready: without
 * the same rewrite every vertex text it regenerated differed from the draws' (owner's
 * boots, 176 of 176 programs "changed" at any scale) and each boot pre-warmed twice. */
static int vk_vp_xf_wanted(void) { return s_bt.ready || !vk_env_on("PS3RECOMP_VK_SYNC"); }

static int vk_ap_mode(void);
static int vk_ap_skips(void);
static int vk_ap_queue(u32 pipe_index, u32 t, VkRenderPass rp);
static u32 vk_eng_pipeline_create_text(void* user, const char* vs_hlsl, const char* ps_hlsl,
                                       const rsx_be_render_state* rs, const rsx_vertex_layout_plan* layout,
                                       u32 vertex_stride, rsx_be_format rt_fmt, u32 rt_count, u32 vneed)
{
    (void)user;
    /* Same gate as Metal: no guest programs, no engine pipelines. */
    if (!s_g.on || !vs_hlsl || !ps_hlsl || !rs || !layout || !vertex_stride) return 0;
    /* Vertex textures declare t16..t19 / s0..s3 bindings the shared set
     * layout does not have; a pipeline reading an undeclared descriptor
     * faults some drivers outright (llvmpipe). Drop those draws instead. */
    if (strstr(vs_hlsl, "rsx_vtex")) {
        if (!(s_e2.warned & 64u)) { VK_LOG("engine: vertex textures not supported yet; draws dropped\n"); s_e2.warned |= 64u; }
        return 0;
    }
    if (rt_fmt != RSX_BE_FMT_R8G8B8A8 && rt_fmt != RSX_BE_FMT_R16G16B16A16F) {
        if (!(s_e2.warned & 1u)) { VK_LOG("engine: colour format %d not supported yet\n", (int)rt_fmt); s_e2.warned |= 1u; }
        return 0;
    }
    if (!rt_count) rt_count = 1;
    if (rt_count > RSX_BE_MAX_COLOR_TARGETS) rt_count = RSX_BE_MAX_COLOR_TARGETS;
    u32 slot = VK_ENG_MAX_PIPE;
    for (u32 i = 0; i < VK_ENG_MAX_PIPE; i++) if (!s_epipe[i].used) { slot = i; break; }
    if (slot == VK_ENG_MAX_PIPE) {
        if (!(s_e2.warned & 128u)) { VK_LOG("engine: pipeline table full (%d); draws dropped%c", VK_ENG_MAX_PIPE, 10); s_e2.warned |= 128u; }
        return 0;
    }
    vk_eng_pipe* P = &s_epipe[slot];
    memset(P, 0, sizeof *P);
    rsx_skeys_kick();   /* new programs may have come into memory: the shader-key scan looks soon */
    /* A program the SPIR-V cache lacks would be translated here, on
     * the render thread (glslang, several ms each, and a new area or a new
     * internal resolution brings dozens at once). Skipping draws, the
     * translation goes to the background builders instead and P's draws are
     * skipped until it is done (vk_eng_mods_ready). */
    int queued = 0;
    if (vk_ap_skips() && !s_ap.off) {
        u32 nv = 0, nf = 0;
        const int miss = rsx_hlsl_to_spirv_cached(vs_hlsl, RSX_SHADER_STAGE_VERTEX, s_g.spv, VK_SPV_WORDS, &nv) ||
                         rsx_hlsl_to_spirv_cached(ps_hlsl, RSX_SHADER_STAGE_FRAGMENT, s_g.spv, VK_SPV_WORDS, &nf);
        if (miss) {
            P->text[0] = strdup(vs_hlsl);
            P->text[1] = strdup(ps_hlsl);
            P->prog = vk_prog_snap();
            if (P->text[0] && P->text[1] && vk_ap_queue(slot, VK_AP_TRANSLATE, VK_NULL_HANDLE)) queued = 1;
            else { free(P->text[0]); free(P->text[1]); P->text[0] = P->text[1] = NULL; }
        }
    }
    if (!queued) {
        if (vk_eng_translate(vs_hlsl, RSX_SHADER_STAGE_VERTEX, &P->vs, &P->vs_hash, &P->vs_words)) { free(P->prog); P->prog = NULL; return 0; }
        if (vk_eng_translate(ps_hlsl, RSX_SHADER_STAGE_FRAGMENT, &P->fs, &P->fs_hash, &P->fs_words)) {
            pvkDestroyShaderModule(s_vk.device, P->vs, NULL); free(P->prog); memset(P, 0, sizeof *P); return 0;
        }
    }
    P->rs = *rs;
    P->nslots = layout->count;
    P->stride = vertex_stride;
    P->rt_count = rt_count;
    P->rt_fi = rt_fmt == RSX_BE_FMT_R16G16B16A16F ? 1u : 0u;
    P->wpos = strstr(ps_hlsl, "input.position") != NULL;
    P->vneed = vneed;
    P->fx = rsx_fx_program_inputs(ps_hlsl, s_vk.fx_lights_ok, RSX_MAX_TEXTURES, &P->keep);
    P->fxp = strstr(ps_hlsl, "rsx_fx_params") ? RSX_FX_PARAMS * 16u : 0u;
    P->fxh = rsx_fx_half_reads(ps_hlsl) ? 1u : 0u;
    if (vk_tm_on() && strstr(ps_hlsl, "rsx_texmode(")) {
        P->tm_units = rsx_fp_texmode_units(ps_hlsl);
        if (P->tm_units && !(P->tm_src = strdup(ps_hlsl))) P->tm_units = 0;
    }
    P->used = 1;
    if (!queued) { if (!P->prog) P->prog = vk_prog_snap(); vk_prog_commit(P); }
    return slot + 1u;
}
static u32 vk_eng_pipeline_create(void* user, const char* vs_hlsl, const char* ps_hlsl,
                                  const rsx_be_render_state* rs, const rsx_vertex_layout_plan* layout,
                                  u32 vertex_stride, rsx_be_format rt_fmt, u32 rt_count)
{
    s_sync_calls[7]++;
    char* vsx = (s_bt.ready && vs_hlsl) ? strdup(vs_hlsl) : NULL;
    const u32 vneed = vsx ? vk_vp_xf_first(vsx) : 0;
    const char* vs = vneed ? vsx : vs_hlsl;
#if VK_RT
    /* Ray-traced shadows: an opaque, depth-writing scene draw with no alpha
     * test or discard captures its triangles while the effect is on (the
     * game's geometry pass blends ONE, ZERO: opaque); a pixel program that
     * files rays (ph_rt_req) gets its request pass too. */
    char* capv = NULL;
    const char* vs_plain = vs;
    const u32 rt_class = (s_rt.ok && vs && ps_hlsl && rs) ? ph_rt_ps_class(ps_hlsl) : 0u;
    const int rt_trace = rt_class == 1u;
    if (s_rt.ok && vs && ps_hlsl && rs && !rt_trace && ph_rt_enabled() && rs->depth_test && rs->depth_write &&
        (!rs->blend_enable || (rs->sf_rgb == 1u && rs->df_rgb == 0u)) && rs->color_mask && !rs->alpha_test_enable &&
        !strstr(ps_hlsl, "discard") && !strstr(ps_hlsl, "clip(")) {
        const size_t n = strlen(vs) + ph_rt_patch_vs_growth();   /* world capture adds over 4 KiB */
        capv = (char*)malloc(n);
        if (capv && ph_rt_patch_vs(vs, capv, (u32)n)) vs = capv;
        else { free(capv); capv = NULL; }
    }
#endif
    const u32 h = vk_eng_pipeline_create_text(user, vs, ps_hlsl, rs, layout,
                                              vertex_stride, rt_fmt, rt_count, vneed);
#if VK_RT
    if (h) {
        s_epipe[h - 1].rt_cap = capv != NULL;
        s_epipe[h - 1].rt_gx = rt_class == 2u;
        /* Its twin without the capture, for draws of kept scenery that need none (ph_rt_capture
         * returns 2): a vertex program that can write a buffer made the game's draws about 2.5
         * times slower on Apple GPUs (the scene passes 3.3 -> 8.5 ms a frame on grcap2 at 2x). */
        if (capv) s_epipe[h - 1].rt_plain = vk_eng_pipeline_create_text(user, vs_plain, ps_hlsl, rs, layout,
                                                                        vertex_stride, rt_fmt, rt_count, vneed);
        if (rt_trace) {
            /* The request pass: the same coverage, nothing written to the targets. */
            rsx_be_render_state q = *rs;
            q.color_mask = 0; q.color_mask_mrt = 0; q.blend_enable = 0; q.blend_mrt = 0;
            q.depth_write = 0; q.s_write_mask = 0;
            const u32 r = vk_eng_pipeline_create_text(user, vs, ps_hlsl, &q, layout,
                                                      vertex_stride, rt_fmt, rt_count, vneed);
            s_epipe[h - 1].rt_trace = 1;
            s_epipe[h - 1].rt_req = r;
        }
    }
    free(capv);
#endif
    if (h) {
        vk_eng_pipe* P = &s_epipe[h - 1];
        P->vel_reader = ps_hlsl && strstr(ps_hlsl, "rsx_velocity") != NULL;
        /* Per-object motion (rsx::velocity): an opaque, depth-writing scene pipeline gets a twin
         * that runs its vertex program on last frame's constants too and writes where each
         * pixel moved. Only with the constant block reordered (vneed: batched mode), and only
         * while motion blur asks (pipelines made before that draw without; the pipeline list
         * pre-warm runs with the look the game boots in). */
        if (s_vel.ok && s_vk.fx_lights_ok && vneed && rsx_velocity_wanted() && !P->vel_reader && !P->rt_trace &&
            rs->depth_test && rs->depth_write && rs->color_mask &&
            /* The buffer keeps the nearest fragment by its depth (smaller is nearer). */
            (vk_gcm_compare(rs->depth_func) == VK_COMPARE_OP_LESS ||
             vk_gcm_compare(rs->depth_func) == VK_COMPARE_OP_LESS_OR_EQUAL) &&
            (!rs->blend_enable || (rs->sf_rgb == 1u && rs->df_rgb == 0u))) {
            char* vv = rsx_velocity_patch_vs(vsx);
            char* pv = rsx_velocity_patch_ps(ps_hlsl);
            const u32 t = (vv && pv) ? vk_eng_pipeline_create_text(user, vv, pv, rs, layout, vertex_stride,
                                                                   rt_fmt, rt_count, VK_VP_BLOCK) : 0u;
            if (t) {
                s_epipe[t - 1].vel_twin = 1;
                s_epipe[t - 1].vel_top = rsx_velocity_constants_read(vsx);
                s_epipe[h - 1].vel = t;
            }
            rsx_velocity_free(vv);
            rsx_velocity_free(pv);
        }
    }
    free(vsx);
    return h;
}

static void vk_eng_pipeline_release(void* user, u32 pipeline)
{
    (void)user;
    if (!pipeline || pipeline > VK_ENG_MAX_PIPE || !s_epipe[pipeline - 1].used) return;
    vk_eng_pipe* P = &s_epipe[pipeline - 1];
    if (P->rt_req) { const u32 r = P->rt_req; P->rt_req = 0; vk_eng_pipeline_release(user, r); }
    if (P->rt_plain) { const u32 r = P->rt_plain; P->rt_plain = 0; vk_eng_pipeline_release(user, r); }
    if (P->vel) { const u32 r = P->vel; P->vel = 0; vk_eng_pipeline_release(user, r); }
    /* Its specialisations go first (they use its vertex module); a specialisation
     * leaves its pipeline's list, and the vertex module to it. */
    for (u32 i = 0; i < VK_TM_PER_PIPE; i++)
        if (P->tm_slot[i]) { const u32 q = P->tm_slot[i]; P->tm_slot[i] = 0; vk_eng_pipeline_release(user, q); }
    free(P->tm_src); P->tm_src = NULL;
    if (P->tm_parent) {
        vk_eng_pipe* O = &s_epipe[P->tm_parent - 1];
        for (u32 i = 0; i < VK_TM_PER_PIPE; i++) if (O->tm_slot[i] == pipeline) O->tm_slot[i] = 0;
        s_tm_alive--;
    }
    /* A background build of one of its variants uses its shader modules:
     * wait for it (rare: the engine retires pipelines it has not used for a
     * while). A finished one was never drawn with: destroyed now. Its
     * programs' translation likewise. */
    while (SDL_AtomicGet(&P->mods) == 1 && s_ap.th) SDL_Delay(1);
    SDL_MemoryBarrierAcquire();
    free(P->text[0]); free(P->text[1]); free(P->prog);
    for (u32 t = 0; t < VK_ENG_TOPOLOGIES; t++) {
        while (SDL_AtomicGet(&P->pend[t]) == 1 && s_ap.th) SDL_Delay(1);
        if (SDL_AtomicGet(&P->pend[t]) == 2) { SDL_MemoryBarrierAcquire(); if (P->ready[t]) pvkDestroyPipeline(s_vk.device, P->ready[t], NULL); }
    }
    /* The engine retires pipelines while it runs (its table is LRU): a batch
     * still in flight may draw with one, so it goes once that batch is done.
     * Shader modules are not referenced by command buffers. */
    for (u32 t = 0; t < VK_ENG_TOPOLOGIES; t++)
        if (P->variant[t] && !vk_bt_push(7, (uint64_t)(uintptr_t)P->variant[t], 0, 0))
            pvkDestroyPipeline(s_vk.device, P->variant[t], NULL);
    s_e2.last_pipe = VK_NULL_HANDLE;
    if (P->vs && !P->tm_parent) pvkDestroyShaderModule(s_vk.device, P->vs, NULL);
    if (P->fs) pvkDestroyShaderModule(s_vk.device, P->fs, NULL);
    memset(P, 0, sizeof *P);
    if (s_e2.pipeline == pipeline) s_e2.pipeline = 0;
}

/* The specialisation of P for this draw's texture modes (rsx::fp_texmode): the
 * units' classes come from the fp_texp block, the last 16 float4s of the fragment
 * constants a dynamic-modes program reads. NULL when no unit has a class, when P
 * has as many specialisations as it keeps, all for other classes, or when one
 * can't be had; a new
 * one is queued for translation here, and the caller uses it only once its pipeline
 * is built. */
static vk_eng_pipe* vk_tm_pick(vk_eng_pipe* P)
{
    if (!s_bt.ready || !s_e2.ps_shadow || s_e2.ps_bytes < 17u * 16u + P->fxp) return NULL;
    /* Units whose bound texture holds values in [0, 1]: their sRGB curve needs no
     * branch for values above 1. */
    u32 unorm = 0;
    for (u32 u = 0; u < 16u; u++) {
        const u32 t = (P->tm_units >> u) & 1u ? s_e2.tex[u] : 0u;
        if (!t || t >= VK_ENG_MAX_OBJ) continue;
        switch (s_eobj[t].fmt) {
        case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
        case VK_FORMAT_BC2_UNORM_BLOCK: case VK_FORMAT_BC3_UNORM_BLOCK: unorm |= 1u << u; break;
        default: break;
        }
    }
    u8 cl[16];
    rsx_fp_texmode_classify((const float*)(s_e2.ps_shadow + s_e2.ps_bytes - 256u - P->fxp), P->tm_units, unorm, cl);
    u32 any = 0;
    for (u32 u = 0; u < 16u; u++) any |= cl[u];
    if (!any) return NULL;
    u32 freei = VK_TM_PER_PIPE;
    for (u32 i = 0; i < VK_TM_PER_PIPE; i++) {
        if (!P->tm_slot[i]) { if (freei == VK_TM_PER_PIPE) freei = i; continue; }
        if (!memcmp(P->tm_class[i], cl, sizeof cl)) {   /* (one whose translation failed stays unused) */
            vk_eng_pipe* Q = &s_epipe[P->tm_slot[i] - 1];
            return SDL_AtomicGet(&Q->mods) == 3 ? NULL : Q;
        }
    }
    if (freei == VK_TM_PER_PIPE || !P->tm_src || SDL_AtomicGet(&P->mods) != 0 || s_tm_alive >= VK_TM_MAX_SPEC)
        return NULL;   /* (P's own modules first: the specialisation shares its vertex module) */
    /* Optional work: queued only while the builders are idle, never ahead of a
     * pipeline some draw is waiting for or skipping. */
    if (vk_ap_mode() != 0 && SDL_AtomicGet(&s_ap.active) > 0) return NULL;
    u32 slot = VK_ENG_MAX_PIPE;
    for (u32 i = 0; i < VK_ENG_MAX_PIPE; i++) if (!s_epipe[i].used) { slot = i; break; }
    if (slot == VK_ENG_MAX_PIPE) return NULL;
    u32 cap = (u32)strlen(P->tm_src) + 4096u;
    char* text = (char*)malloc(cap);
    int n = text ? rsx_fp_texmode_specialize(P->tm_src, cl, text, cap) : -1;
    if (n >= 0 && (u32)n >= cap) {   /* more helpers than the slack: once more, at its length */
        free(text);
        cap = (u32)n + 1u;
        text = (char*)malloc(cap);
        n = text ? rsx_fp_texmode_specialize(P->tm_src, cl, text, cap) : -1;
    }
    if (n < 0 || (u32)n >= cap) {
        free(text);
        /* Nothing to rewrite, or not the decompiler's form: never specialised. */
        if (n < 0) { free(P->tm_src); P->tm_src = NULL; }
        return NULL;
    }
    vk_eng_pipe* Q = &s_epipe[slot];
    memset(Q, 0, sizeof *Q);
    Q->vs = P->vs; Q->vs_hash = P->vs_hash; Q->vs_words = P->vs_words;
    Q->rs = P->rs; Q->nslots = P->nslots; Q->stride = P->stride;
    Q->rt_count = P->rt_count; Q->rt_fi = P->rt_fi; Q->wpos = P->wpos; Q->vneed = P->vneed; Q->fx = P->fx; Q->keep = P->keep; Q->fxp = P->fxp; Q->fxh = P->fxh;
    Q->vel_top = P->vel_top; Q->vel_twin = P->vel_twin; Q->vel_reader = P->vel_reader;
    Q->tm_parent = (u32)(P - s_epipe) + 1u;
    Q->text[1] = text;              /* text[0] NULL: the vertex module is P's (vk_ap_translate) */
    Q->used = 1;
    /* Translated on the background builders when there are any (the draws keep P
     * meanwhile; a full queue means a later draw tries again), else here, as P's
     * own programs were. */
    if (vk_ap_mode() != 0) {
        if (!vk_ap_queue(slot, VK_AP_TRANSLATE, VK_NULL_HANDLE)) { memset(Q, 0, sizeof *Q); free(text); return NULL; }
    } else {
        Q->text[1] = NULL;
        const int bad = vk_eng_translate(text, RSX_SHADER_STAGE_FRAGMENT, &Q->fs, &Q->fs_hash, &Q->fs_words);
        free(text);
        if (bad) { memset(Q, 0, sizeof *Q); free(P->tm_src); P->tm_src = NULL; return NULL; }
    }
    s_tm_alive++;
    P->tm_slot[freei] = slot + 1u;
    memcpy(P->tm_class[freei], cl, sizeof cl);
    u32 full = 1;
    for (u32 i = 0; i < VK_TM_PER_PIPE; i++) full &= P->tm_slot[i] != 0;
    if (full) { free(P->tm_src); P->tm_src = NULL; }   /* no room for another */
    return Q;
}

/* A game pipeline variant as the Vulkan state it is built from: every value
 * vk_vdesc_build puts into its VkGraphicsPipelineCreateInfo and no handle, so
 * it means the same to any driver -- the record pipelinelist.bin keeps. The
 * shaders are named by their SPIR-V (hash and size), as RSX_SHADER_CACHE's
 * file holds them. Change kPlistMagic when a field changes meaning. */
typedef struct vk_vdesc {
    u64 vs_hash, fs_hash;
    u32 vs_words, fs_words;
    u32 topology, nslots, stride, rt_count, rt_fi;
    u32 cull, front_face, depth_bias, depth_clamp;
    u32 depth_test, depth_write, depth_cmp, stencil_test;
    u32 stencil[2][6];        /* front, back: fail, pass, depth-fail, compare, compare mask, write mask */
    u32 blend, blend_f[6];    /* src/dst colour factor, colour op, src/dst alpha factor, alpha op */
    u32 write_mask;
    u32 check;                /* vk_fnv1a32 of everything before it */
} vk_vdesc;

static void vk_vdesc_stencil(u32 out[6], VkStencilOpState s)
{
    out[0] = s.failOp;    out[1] = s.passOp;      out[2] = s.depthFailOp;
    out[3] = s.compareOp; out[4] = s.compareMask; out[5] = s.writeMask;
}

/* What pipeline P drawing topology `topo` is built from. */
static void vk_vdesc_from(vk_vdesc* d, const vk_eng_pipe* P, VkPrimitiveTopology topo)
{
    const rsx_be_render_state* rs = &P->rs;
    memset(d, 0, sizeof *d);
    d->vs_hash = P->vs_hash; d->vs_words = P->vs_words;
    d->fs_hash = P->fs_hash; d->fs_words = P->fs_words;
    d->topology = (u32)topo;
    d->nslots = P->nslots; d->stride = P->stride;
    d->rt_count = P->rt_count; d->rt_fi = P->rt_fi;
    /* CULL_FACE FRONT 0x0404 / BACK 0x0405 / FRONT_AND_BACK 0x0408 (front, as
     * in D3D12 and Metal); FRONT_FACE CCW 0x0901 maps directly: both APIs
     * judge winding on screen, and the Y flip in the vertex stage makes this
     * screen the same one D3D's viewport produces. */
    d->cull = !rs->cull_enable ? VK_CULL_MODE_NONE
            : (rs->cull_face == 0x0404u || rs->cull_face == 0x0408u) ? VK_CULL_MODE_FRONT_BIT
                                                                     : VK_CULL_MODE_BACK_BIT;
    d->front_face = (rs->front_face == 0x0901u) ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    d->depth_bias = rs->poly_offset_fill ? 1u : 0u;              /* values: dynamic */
    /* SET_ZMIN_MAX_CONTROL's depth clamp (rs->depth_clamp, upstream 53650c7d).
     * RSX_DEPTH_CLAMP=1 clamps every draw, RSX_DEPTH_CLAMP=0 none. */
    { static int force = -2;
      if (force == -2) { const char* e = getenv("RSX_DEPTH_CLAMP"); force = !e ? -1 : (*e == '0' ? 0 : 1); }
      const int on = force < 0 ? (rs->depth_clamp != 0) : force;
      d->depth_clamp = (on && s_vk.depth_clamp_ok) ? 1u : 0u; }
    d->depth_test  = rs->depth_test ? 1u : 0u;
    d->depth_write = (rs->depth_test && rs->depth_write) ? 1u : 0u;
    d->depth_cmp   = (u32)vk_gcm_compare(rs->depth_func);
    d->stencil_test = rs->stencil_enable ? 1u : 0u;
    const VkStencilOpState front = vk_gcm_stencil_face(rs->s_func, rs->s_fail, rs->s_zfail, rs->s_zpass,
                                                       rs->s_func_mask, rs->s_write_mask);
    vk_vdesc_stencil(d->stencil[0], front);
    vk_vdesc_stencil(d->stencil[1], rs->stencil_two_sided
        ? vk_gcm_stencil_face(rs->bs_func, rs->bs_fail, rs->bs_zfail, rs->bs_zpass,
                              rs->s_func_mask, rs->s_write_mask)
        : front);
    d->blend = rs->blend_enable ? 1u : 0u;
    d->blend_f[0] = (u32)vk_gcm_blend_factor(rs->sf_rgb);
    d->blend_f[1] = (u32)vk_gcm_blend_factor(rs->df_rgb);
    d->blend_f[2] = (u32)vk_gcm_blend_op(rs->eq_rgb);
    d->blend_f[3] = (u32)vk_gcm_blend_factor(rs->sf_a);
    d->blend_f[4] = (u32)vk_gcm_blend_factor(rs->df_a);
    d->blend_f[5] = (u32)vk_gcm_blend_op(rs->eq_a);
    /* nv40 COLOR_MASK: B [0:7], G [8:15], R [16:23], A [24:31], any bit set.
     * Every attachment takes target A's blend and mask (see rsx_draw_engine.h). */
    if ((rs->color_mask >> 16) & 0xFFu) d->write_mask |= VK_COLOR_COMPONENT_R_BIT;
    if ((rs->color_mask >>  8) & 0xFFu) d->write_mask |= VK_COLOR_COMPONENT_G_BIT;
    if ((rs->color_mask >>  0) & 0xFFu) d->write_mask |= VK_COLOR_COMPONENT_B_BIT;
    if ((rs->color_mask >> 24) & 0xFFu) d->write_mask |= VK_COLOR_COMPONENT_A_BIT;
    d->check = vk_fnv1a32((const u8*)d, (u32)offsetof(vk_vdesc, check));
}

static int vk_factor_is_const(u32 f)
{
    return f >= (u32)VK_BLEND_FACTOR_CONSTANT_COLOR && f <= (u32)VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
}
static int vk_rs_blend_const(const rsx_be_render_state* rs)
{
    return rs->blend_enable && (vk_factor_is_const((u32)vk_gcm_blend_factor(rs->sf_rgb)) || vk_factor_is_const((u32)vk_gcm_blend_factor(rs->df_rgb)) ||
                                vk_factor_is_const((u32)vk_gcm_blend_factor(rs->sf_a)) || vk_factor_is_const((u32)vk_gcm_blend_factor(rs->df_a)));
}

/* The pipeline, into the shared pipeline cache. Any thread: the cache is
 * internally synchronised for pipeline creation. */
static VkResult vk_vdesc_build(const vk_vdesc* d, VkShaderModule vs, VkShaderModule fs,
                               VkRenderPass rp, VkPipeline* out, VkPipelineCreateFlags flags, VkPipelineCache pc)
{
    VkPipelineShaderStageCreateInfo st[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main" } };
    /* RSX_PIPELINE_SALT=<n> (tests only): a specialization constant no shader
     * declares, so the driver's own shader cache (NVIDIA: DXCache) misses as
     * after a driver update; it changes nothing drawn. */
    const VkSpecializationMapEntry salt_e = { 0x7FFFu, 0, 4 };
    const VkSpecializationInfo salt_i = { 1, &salt_e, 4, &s_g.pcache_salt };
    if (s_g.pcache_salt) st[0].pSpecializationInfo = st[1].pSpecializationInfo = &salt_i;
    VkVertexInputBindingDescription vb = { 0, d->stride, VK_VERTEX_INPUT_RATE_VERTEX };
    VkVertexInputAttributeDescription va[VK_GUEST_ATTRS];
    for (u32 s = 0; s < d->nslots; s++)
        va[s] = (VkVertexInputAttributeDescription){ s, 0, VK_FORMAT_R32G32B32A32_SFLOAT, s * 16u };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vb,
        .vertexAttributeDescriptionCount = d->nslots, .pVertexAttributeDescriptions = va };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = (VkPrimitiveTopology)d->topology };
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .scissorCount = 1 };
    VkPipelineRasterizationStateCreateInfo ras = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .depthClampEnable = d->depth_clamp, .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = d->cull, .frontFace = (VkFrontFace)d->front_face,
        .depthBiasEnable = d->depth_bias, .lineWidth = 1.0f };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
    VkStencilOpState sf[2];
    for (u32 k = 0; k < 2; k++)
        sf[k] = (VkStencilOpState){ (VkStencilOp)d->stencil[k][0], (VkStencilOp)d->stencil[k][1],
                                    (VkStencilOp)d->stencil[k][2], (VkCompareOp)d->stencil[k][3],
                                    d->stencil[k][4], d->stencil[k][5], 0 };   /* reference: dynamic */
    VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = d->depth_test, .depthWriteEnable = d->depth_write,
        .depthCompareOp = (VkCompareOp)d->depth_cmp,
        .stencilTestEnable = d->stencil_test, .front = sf[0], .back = sf[1] };
    VkPipelineColorBlendAttachmentState cba[RSX_BE_MAX_COLOR_TARGETS];
    for (u32 r = 0; r < d->rt_count; r++)
        cba[r] = (VkPipelineColorBlendAttachmentState){
            .blendEnable = d->blend,
            .srcColorBlendFactor = (VkBlendFactor)d->blend_f[0],
            .dstColorBlendFactor = (VkBlendFactor)d->blend_f[1],
            .colorBlendOp = (VkBlendOp)d->blend_f[2],
            .srcAlphaBlendFactor = (VkBlendFactor)d->blend_f[3],
            .dstAlphaBlendFactor = (VkBlendFactor)d->blend_f[4],
            .alphaBlendOp = (VkBlendOp)d->blend_f[5],
            .colorWriteMask = d->write_mask };
    VkPipelineColorBlendStateCreateInfo cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = d->rt_count, .pAttachments = cba };
    /* The blend constant is dynamic only where a factor uses it: every other
     * pipeline stays as it was, and so does its entry in the players' caches. */
    VkDynamicState dyn[5] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                              VK_DYNAMIC_STATE_STENCIL_REFERENCE, VK_DYNAMIC_STATE_DEPTH_BIAS,
                              VK_DYNAMIC_STATE_BLEND_CONSTANTS };
    const int blend_c = d->blend && (vk_factor_is_const(d->blend_f[0]) || vk_factor_is_const(d->blend_f[1]) ||
                                     vk_factor_is_const(d->blend_f[3]) || vk_factor_is_const(d->blend_f[4]));
    VkPipelineDynamicStateCreateInfo dy = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = blend_c ? 5u : 4u, .pDynamicStates = dyn };
    VkGraphicsPipelineCreateInfo gci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .flags = flags,
        .stageCount = 2, .pStages = st, .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vps, .pRasterizationState = &ras, .pMultisampleState = &ms,
        .pDepthStencilState = &ds, .pColorBlendState = &cb, .pDynamicState = &dy,
        .layout = s_g.pipe_layout, .renderPass = rp, .subpass = 0 };
    return pvkCreateGraphicsPipelines(s_vk.device, pc, 1, &gci, NULL, out);
}

/* ---- pipelinelist.bin and the pipeline pre-warm ----------------------------
 * RSX_PIPELINE_LIST=<file> (main.cpp: pipelinelist.bin next to the exe): every
 * engine pipeline variant built, once each, appended as it first appears
 * ("RSXPLS01", u32 record size, u32 0, then vk_vdesc records).
 * When the pipeline cache gave nothing to start from -- missing, refused, or
 * written by another driver (vk_pcache_init) -- a low-priority thread builds
 * the listed variants again into it and destroys each pipeline right away.
 * After a graphics driver update every area otherwise stalled once, 0.2-1.7 s
 * at a time, while the new driver compiled its pipelines at first use (owner,
 * 2026-10-20; HANDOFF "Release v50"). Nothing waits for the thread: two
 * threads may create pipelines into one cache (only vkMergePipelineCaches'
 * destination needs external synchronisation), and it reads the shaders from
 * RSX_SHADER_CACHE's file on a handle of its own, not through the SPIR-V
 * cache's lock. RSX_PIPELINE_PREWARM=0: never; =1: whenever there is a list
 * (with a warm cache every build is a hit). A list over VK_PLIST_MAX records
 * keeps its newest half at the next start.
 * The u32 after the record size is 0 in a list written while CONSTANT_ALPHA
 * factors were read as ONE: its normal-pass records (ONE,ZERO; ONE,ZERO) become
 * what those draws build now, once, and the pre-warm runs that one time even with
 * a warm cache, or each would stall at first use after the update. */
#define VK_PLIST_MAX 65536u
static const char kPlistMagic[8] = { 'R', 'S', 'X', 'P', 'L', 'S', '0', '1' };

static struct {
    FILE* f;                  /* appending; NULL: no list */
    u64*  seen;               /* records' vk_vdesc_key, open addressing, 0 = empty */
    u32   cap, n;
} s_pl;

static struct {
    SDL_Thread*  thread;
    SDL_atomic_t stop;
    vk_vdesc*    recs;        /* the list as loaded; the thread frees it */
    u32          n;
} s_pw;

static u64 vk_vdesc_key(const vk_vdesc* d)
{
    const u64 k = vk_fnv1a64(d, offsetof(vk_vdesc, check), 1469598103934665603ull);
    return k ? k : 1u;
}

/* Values only vk_vdesc_from produces: a record from the file goes to the
 * driver, and its check only catches a torn write. */
static int vk_vdesc_ok(const vk_vdesc* d)
{
    if (d->check != vk_fnv1a32((const u8*)d, (u32)offsetof(vk_vdesc, check))) return 0;
    if (!d->vs_words || !d->fs_words || d->vs_words > VK_SPV_WORDS || d->fs_words > VK_SPV_WORDS) return 0;
    if (d->topology > VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP || d->nslots > VK_GUEST_ATTRS || !d->stride) return 0;
    if (d->rt_count < 1 || d->rt_count > RSX_BE_MAX_COLOR_TARGETS || d->rt_fi > 1) return 0;
    if (d->cull > VK_CULL_MODE_FRONT_AND_BACK || d->front_face > 1 || d->depth_bias > 1) return 0;
    if (d->depth_clamp > 1 || (d->depth_clamp && !s_vk.depth_clamp_ok)) return 0;
    if (d->depth_test > 1 || d->depth_write > 1 || d->depth_cmp > VK_COMPARE_OP_ALWAYS || d->stencil_test > 1) return 0;
    for (u32 k = 0; k < 2; k++) {
        for (u32 i = 0; i < 3; i++) if (d->stencil[k][i] > VK_STENCIL_OP_DECREMENT_AND_WRAP) return 0;
        if (d->stencil[k][3] > VK_COMPARE_OP_ALWAYS || d->stencil[k][4] > 0xFFu || d->stencil[k][5] > 0xFFu) return 0;
    }
    if (d->blend > 1 || d->write_mask > 0xFu) return 0;
    for (u32 i = 0; i < 6; i++)
        if (d->blend_f[i] > (i % 3u == 2u ? (u32)VK_BLEND_OP_MAX : (u32)VK_BLEND_FACTOR_SRC_ALPHA_SATURATE)) return 0;
    return 1;
}

/* 1 when the record is on the list already; otherwise it is now. */
static int vk_plist_seen(u64 k)
{
    if (2u * (s_pl.n + 1u) > s_pl.cap) {
        const u32 cap = s_pl.cap ? s_pl.cap * 2u : 4096u;
        u64* t = (u64*)calloc(cap, sizeof *t);
        if (!t) return 1;                                 /* no room: do not append */
        for (u32 i = 0; i < s_pl.cap; i++) {
            if (!s_pl.seen[i]) continue;
            u32 j = (u32)(s_pl.seen[i] ^ (s_pl.seen[i] >> 32)) & (cap - 1u);
            while (t[j]) j = (j + 1u) & (cap - 1u);
            t[j] = s_pl.seen[i];
        }
        free(s_pl.seen); s_pl.seen = t; s_pl.cap = cap;
    }
    u32 j = (u32)(k ^ (k >> 32)) & (s_pl.cap - 1u);
    while (s_pl.seen[j]) { if (s_pl.seen[j] == k) return 1; j = (j + 1u) & (s_pl.cap - 1u); }
    s_pl.seen[j] = k; s_pl.n++;
    return 0;
}

/* Render thread, after a variant was built. */
static void vk_plist_add(const vk_vdesc* d)
{
    if (!s_pl.f || s_pl.n >= 4u * VK_PLIST_MAX || vk_plist_seen(vk_vdesc_key(d))) return;
    if (fwrite(d, sizeof *d, 1, s_pl.f) != 1 || fflush(s_pl.f) != 0) {
        VK_LOG("pipeline list: write failed; no more variants recorded this run\n");
        fclose(s_pl.f); s_pl.f = NULL;
    }
}

typedef struct { u64 hash; u32 words; long off; } vk_pw_spv;   /* off: its shader-cache record, -1 none */
typedef struct { u32 words; u32 remaining; } vk_pw_word_count;

static int vk_pw_spv_cmp(const void* a, const void* b)
{
    const vk_pw_spv* x = (const vk_pw_spv*)a;
    const vk_pw_spv* y = (const vk_pw_spv*)b;
    if (x->hash != y->hash) return x->hash < y->hash ? -1 : 1;
    return x->words < y->words ? -1 : x->words > y->words;
}

static int vk_pw_word_count_cmp(const void* a, const void* b)
{
    const u32 x = ((const vk_pw_word_count*)a)->words, y = ((const vk_pw_word_count*)b)->words;
    return x < y ? -1 : x > y;
}

static u32 vk_pw_count_words(vk_pw_word_count* counts, const vk_pw_spv* sp, u32 n)
{
    for (u32 i = 0; i < n; i++) counts[i] = (vk_pw_word_count){ sp[i].words, 1 };
    qsort(counts, n, sizeof *counts, vk_pw_word_count_cmp);
    u32 unique = 0;
    for (u32 i = 0; i < n; i++) {
        if (unique && counts[i].words == counts[unique - 1].words)
            counts[unique - 1].remaining++;
        else
            counts[unique++] = counts[i];
    }
    return unique;
}

static vk_pw_spv* vk_pw_find(vk_pw_spv* v, u32 n, u64 hash, u32 words)
{
    const vk_pw_spv k = { hash, words, -1 };
    return (vk_pw_spv*)bsearch(&k, v, n, sizeof *v, vk_pw_spv_cmp);
}

/* Look up the programs in sp and record their offsets. A size with no
 * remaining programs can be skipped without reading or hashing its payload. */
static FILE* vk_pw_find_programs(vk_pw_spv* sp, u32 ns, vk_pw_word_count* wc, u32 nw, u32* buf, u32* found)
{
    /* The SPIR-V cache rewrites its file at its first use when the file is
     * torn or over its cap -- and on Windows cannot while another handle has
     * it open -- so the walk waits for that first translation. */
    for (;;) {
        RsxSpirvCacheStats cs; rsx_hlsl_to_spirv_cache_stats(&cs);
        if (cs.memory_hits + cs.disk_hits + cs.translations || vk_prepare_mode() || SDL_AtomicGet(&s_pw.stop)) break;
        SDL_Delay(20);
    }
    const char* path = getenv("RSX_SHADER_CACHE");
    FILE* f = (path && *path) ? fopen(path, "rb") : NULL;
    char magic[8];
    if (!f || fread(magic, 1, 8, f) != 8 || memcmp(magic, "RSXSPV01", 8) != 0) {
        if (f) fclose(f);
        return NULL;
    }
    /* Records { u64 key[2], u32 words, u32 check, u32 spirv[words] }
     * (rsx_shader_spirv.cpp); a torn or growing tail ends the walk. */
    for (long off = 8; *found < ns && !SDL_AtomicGet(&s_pw.stop); ) {
        u32 h[6];
        if (fread(h, 4, 6, f) != 6 || h[5] != (h[4] ^ 0x5350565Au) || !h[4]) break;
        const u32 w = h[4];
        const vk_pw_word_count key = { .words = w };
        vk_pw_word_count* count = w <= VK_SPV_WORDS ?
            (vk_pw_word_count*)bsearch(&key, wc, nw, sizeof *wc, vk_pw_word_count_cmp) : NULL;
        if (count && count->remaining) {
            if (fread(buf, 4, w, f) != w) break;
            vk_pw_spv* s = vk_pw_find(sp, ns, vk_spv_hash(buf, w), w);
            if (s && s->off < 0) {
                s->off = off;
                count->remaining--;
                (*found)++;
            }
        } else if (fseek(f, (long)w * 4L, SEEK_CUR) != 0) break;
        off += 24L + (long)w * 4L;
    }
    return f;
}

/* A module of one program's words, read back from the shader cache. */
static VkShaderModule vk_pw_module(FILE* f, const vk_pw_spv* s, u32* buf)
{
    if (fseek(f, s->off + 24L, SEEK_SET) != 0 || fread(buf, 4, s->words, f) != s->words ||
        vk_spv_hash(buf, s->words) != s->hash) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize = (size_t)s->words * 4u, .pCode = buf };
    VkShaderModule m = VK_NULL_HANDLE;
    return pvkCreateShaderModule(s_vk.device, &ci, NULL, &m) == VK_SUCCESS ? m : VK_NULL_HANDLE;
}

/* RSX_PIPELINE_PREWARM=keep (the default on macOS and Android): the pre-warm runs at
 * every start that has a list, on RSX_PIPELINE_PREWARM_THREADS threads
 * (default 2), each with a pipeline cache of its own made from the loaded
 * file, and keeps what it builds: the draw that first needs a listed variant
 * takes it from s_pwk instead of building it on the render thread (mid-play
 * that was a 20 ms-1.6 s hitch per new pipeline on Apple Silicon: MoltenVK
 * compiles the Metal library even for a pipeline-cache hit). A variant a
 * worker is building is waited for; one no worker has started is built by
 * the draw as before. The workers' caches are merged into the main one
 * (vk_ap_merge) once they are all done. */
typedef struct { u64 key; VkPipeline pipe; SDL_atomic_t st; } vk_pwk;   /* st: 0 listed, 1 building, 2 ready, 3 none, 4 taken */
static vk_pwk* s_pwk;
static u32 s_pwk_cap;
static u32 s_pwk_room;   /* RSX_PIPELINE_PREWARM_KEEP_MAX less what s_pwk holds: the most vk_pwk_more may add */
static u32 s_pwk_kmax;   /* RSX_PIPELINE_PREWARM_KEEP_MAX this run */
static int s_pw_keep;
static SDL_atomic_t s_pw_next, s_pw_built, s_pw_failed, s_pw_absent, s_pw_live;
static u32 s_pw_taken;                 /* render thread: kept pipelines its draws took */
static SDL_atomic_t s_pw_urgent;        /* the render thread is building or waiting for a pipeline */
static struct { vk_pw_spv* sp; u32 ns; unsigned long long t0; } s_pwj;

/* The variants the pre-warm thread adds for this build's programs
 * after translating their programs (vk_rg_translate), kept the same way in a
 * second table. It is filled before it is published (release), and read only
 * after (acquire), so neither table is ever written while the draws look. */
typedef struct { u32 cap; vk_pwk e[]; } vk_pwk_more;
static void* volatile s_pwk_more_p;   /* vk_pwk_more*, through SDL_AtomicSetPtr/GetPtr */

static vk_pwk* vk_pwk_probe(vk_pwk* t, u32 cap, u64 key)
{
    for (u32 j = (u32)(key ^ (key >> 32)) & (cap - 1u); t[j].key; j = (j + 1u) & (cap - 1u))
        if (t[j].key == key) return &t[j];
    return NULL;
}

static vk_pwk* vk_pwk_find(u64 key)
{
    vk_pwk* k = s_pwk ? vk_pwk_probe(s_pwk, s_pwk_cap, key) : NULL;
    if (k) return k;
    vk_pwk_more* m = (vk_pwk_more*)SDL_AtomicGetPtr((void**)&s_pwk_more_p);
    return m ? vk_pwk_probe(m->e, m->cap, key) : NULL;
}

/* Perihelion crates/runtime prewarm: the compile helpers' class while the player waits. */
void phl_compile_thread_qos(void);

/* One worker: list records by a shared index, each built once. */
static int SDLCALL vk_prewarm_worker(void* arg)
{
    const u32 wi = (u32)(uintptr_t)arg;
    ps3_thread_name("pipeline prewarm %u", wi);   /* Apple: its class; SDL's priority call there makes it EPERM */
#ifndef __APPLE__
    SDL_SetThreadPriority(SDL_THREAD_PRIORITY_LOW);
#endif
    const char* path = getenv("RSX_SHADER_CACHE");
    FILE* f = (path && *path) ? fopen(path, "rb") : NULL;
    u32* buf = (u32*)malloc(VK_SPV_WORDS * sizeof *buf);
    VkPipelineCache pc = s_pw_keep ? s_pw_cache[wi] : s_g.pcache;
    VkRenderPass rp[2][RSX_BE_MAX_COLOR_TARGETS + 1];
    memset(rp, 0, sizeof rp);
    VkShaderModule vm = VK_NULL_HANDLE, fm = VK_NULL_HANDLE;
    const vk_pw_spv* vcur = NULL;
    const vk_pw_spv* fcur = NULL;
    unsigned long long tlog = ps3_qpc_us();
    const vk_vdesc* recs = s_pw.recs;
    const u32 n = s_pw.n;
    while (f && buf && pc && !SDL_AtomicGet(&s_pw.stop) && !(wi >= s_pw_bg_nth && SDL_AtomicGet(&s_pw_fg_stop))) {
        /* A draw is waiting for a pipeline: Metal's compiler is the draw's
         * now (it takes compiles in turn, and a queue of pre-warm builds ahead
         * of the draw's held the frame for seconds). */
        while ((SDL_AtomicGet(&s_pw_urgent) > 0 || SDL_AtomicGet(&s_ap.active) > 0) && !SDL_AtomicGet(&s_pw.stop)) SDL_Delay(2);
        phl_compile_thread_qos();   /* faster while the player waits for the compile */
        const u32 i = (u32)SDL_AtomicAdd(&s_pw_next, 1);
        if (i >= n) break;
        const vk_vdesc* d = &recs[i];
        vk_pwk* k = s_pw_keep ? vk_pwk_find(vk_vdesc_key(d)) : NULL;
        if (k && !SDL_AtomicCAS(&k->st, 0, 1)) continue;       /* the render thread took it */
        const vk_pw_spv* vs = vk_pw_find(s_pwj.sp, s_pwj.ns, d->vs_hash, d->vs_words);
        const vk_pw_spv* fs = vk_pw_find(s_pwj.sp, s_pwj.ns, d->fs_hash, d->fs_words);
        VkPipeline p = VK_NULL_HANDLE;
        if (!vs || vs->off < 0 || !fs || fs->off < 0) {
            SDL_AtomicAdd(&s_pw_absent, 1);
        } else {
            if (vs != vcur) { if (vm) pvkDestroyShaderModule(s_vk.device, vm, NULL); vm = vk_pw_module(f, vs, buf); vcur = vs; }
            if (fs != fcur) { if (fm) pvkDestroyShaderModule(s_vk.device, fm, NULL); fm = vk_pw_module(f, fs, buf); fcur = fs; }
            VkRenderPass* r = &rp[d->rt_fi][d->rt_count];
            if (!*r) *r = vk_eng_make_render_pass(d->rt_count, d->rt_fi, 0, 0);
            if (!vm || !fm || !*r || vk_vdesc_build(d, vm, fm, *r, &p, 0, pc) != VK_SUCCESS) { p = VK_NULL_HANDLE; SDL_AtomicAdd(&s_pw_failed, 1); }
        }
        if (k) {
            k->pipe = p;
            SDL_MemoryBarrierRelease();
            SDL_AtomicSet(&k->st, p ? 2 : 3);
        } else if (p) pvkDestroyPipeline(s_vk.device, p, NULL);
        if (p && ((u32)SDL_AtomicAdd(&s_pw_built, 1) & 63u) == 63u && !s_pw_keep) SDL_AtomicSet(&s_pw_dirty, 1);
        const unsigned long long now = ps3_qpc_us();
        if (wi == 0 && now - tlog >= 5000000ull) {
            tlog = now;
            VK_LOG("pipeline pre-warm: %d of %u built (%.1f s)\n", SDL_AtomicGet(&s_pw_built), n, (now - s_pwj.t0) / 1e6);
        }
    }
    if (vm) pvkDestroyShaderModule(s_vk.device, vm, NULL);
    if (fm) pvkDestroyShaderModule(s_vk.device, fm, NULL);
    for (u32 fi = 0; fi < 2; fi++)
        for (u32 c = 0; c <= RSX_BE_MAX_COLOR_TARGETS; c++)
            if (rp[fi][c]) pvkDestroyRenderPass(s_vk.device, rp[fi][c], NULL);
    if (f) fclose(f);
    free(buf);
    if (SDL_AtomicAdd(&s_pw_live, -1) == 1) {                    /* the last one out */
        const int built = SDL_AtomicGet(&s_pw_built);
        VK_LOG("pipeline pre-warm: %s, %d of %u variants built in %.1f s (%d without their programs, %d failed)\n",
               SDL_AtomicGet(&s_pw.stop) ? "stopped" : "done", built, n, (ps3_qpc_us() - s_pwj.t0) / 1e6,
               SDL_AtomicGet(&s_pw_absent), SDL_AtomicGet(&s_pw_failed));
        if (built && !SDL_AtomicGet(&s_pw.stop)) vk_shaders_state("ok");
        if (s_pw_keep) SDL_AtomicSet(&s_pw_merge, 1);
        if (built) SDL_AtomicSet(&s_pw_dirty, 1);
        SDL_AtomicSet(&s_pw_running, 0);
    }
    return 0;
}

/* ---- shader keys (rsx_shader_keys.h) ---------------------------------------
 * perihelion-runtime's rsx::shader_keys finds a first play's shader programs in the memory
 * the RSX reads, from a shipped list that names them by hash, and compiles the listed
 * variants on threads of its own before they are drawn. This is its side here: the text,
 * the SPIR-V, the modules and the pipelines. A draw that first needs one of those variants
 * takes it (vk_eng_variant_make) instead of compiling it, which on a new profile was a
 * 30-100 ms frame each time a new area came into view. RSX_SHADER_KEYS=0 turns it off. */
static u64 vk_skeys_h2u(const void* h, size_t n) { u64 v = 0; memcpy(&v, h, n); return v; }
static VkShaderModule vk_skeys_mod(u64 v) { VkShaderModule m; memset(&m, 0, sizeof m); memcpy(&m, &v, sizeof m); return m; }
static VkPipeline vk_skeys_pipe(u64 v) { VkPipeline p; memset(&p, 0, sizeof p); memcpy(&p, &v, sizeof p); return p; }

static uint32_t vk_skeys_regions(uint32_t* pairs, uint32_t max)
{
    const rsx_cap_ops* o = cellGcm_capture_ops();
    return (o && o->regions) ? o->regions(pairs, max) : 0u;
}

static void vk_skeys_destroy_modules(const uint64_t modules[2])
{
    for (int s = 0; s < 2; s++)
        if (modules[s]) pvkDestroyShaderModule(s_vk.device, vk_skeys_mod(modules[s]), NULL);
}

/* The text exactly as vk_eng_pipeline_create gets it for these inputs (the vertex constant
 * block moved first in batched mode), translated: its SPIR-V is what the draw will ask for. */
static int vk_skeys_translate(const uint8_t* inputs, const uint8_t* vp, const uint8_t* fp,
                              uint64_t hash[2], uint32_t words[2], uint64_t modules[2])
{
    static const int stage[2] = { RSX_SHADER_STAGE_VERTEX, RSX_SHADER_STAGE_FRAGMENT };
    rsx_prog_inputs in;
    memcpy(&in, inputs, sizeof in);
    modules[0] = modules[1] = 0;
    if (in.version != RSX_PROG_INPUTS_VERSION || (!in.fixed && (!vp || !fp))) return -1;
    char* t[2] = { (char*)malloc(256u * 1024u), (char*)malloc(256u * 1024u) };
    u32* spv = (u32*)malloc(VK_SPV_WORDS * sizeof *spv);
    int rc = -1;
    if (t[0] && t[1] && spv) {
        int vi = 0, fi = 0; u32 nconst = 0;
        rsx_draw_engine_gen_hlsl(&in, vp, fp, t[0], 256u * 1024u, t[1], 256u * 1024u, &vi, &fi, &nconst, NULL);
        if (vi > 0 && fi > 0) {
            if (vk_vp_xf_wanted()) (void)vk_vp_xf_first(t[0]);
            rc = 0;
            for (int s = 0; s < 2 && !rc; s++) {
                u32 n = 0; char log[256];
                VkShaderModule m = VK_NULL_HANDLE;
                if (rsx_hlsl_to_spirv(t[s], stage[s], spv, VK_SPV_WORDS, &n, log, sizeof log) || !n) { rc = -1; break; }
                hash[s] = vk_spv_hash(spv, n); words[s] = n;
                VkShaderModuleCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                                .codeSize = (size_t)n * 4u, .pCode = spv };
                if (pvkCreateShaderModule(s_vk.device, &ci, NULL, &m) != VK_SUCCESS) { rc = -1; break; }
                modules[s] = vk_skeys_h2u(&m, sizeof m);
            }
            if (rc) { vk_skeys_destroy_modules(modules); modules[0] = modules[1] = 0; }
        }
    }
    free(t[0]); free(t[1]); free(spv);
    return rc;
}

static uint64_t vk_skeys_variant(const uint8_t* vd, const uint64_t hash[2], const uint32_t words[2], uint8_t* out)
{
    vk_vdesc d;
    memcpy(&d, vd, sizeof d);
    d.vs_hash = hash[0]; d.vs_words = words[0];
    d.fs_hash = hash[1]; d.fs_words = words[1];
    d.check = vk_fnv1a32((const u8*)&d, (u32)offsetof(vk_vdesc, check));
    if (!vk_vdesc_ok(&d)) return 0;
    const u64 key = vk_vdesc_key(&d);
    if (s_pw_keep && vk_pwk_find(key)) return 0;          /* the start's pre-warm has it */
    memcpy(out, &d, sizeof d);
    return key;
}

static uint64_t vk_skeys_build(const uint8_t* vd, const uint64_t modules[2])
{
    vk_vdesc d;
    memcpy(&d, vd, sizeof d);
    VkRenderPass rp = vk_eng_make_render_pass(d.rt_count, d.rt_fi, 0, 0);
    VkPipeline p = VK_NULL_HANDLE;
    if (!rp) return 0;
    if (vk_vdesc_build(&d, vk_skeys_mod(modules[0]), vk_skeys_mod(modules[1]), rp, &p, 0, s_g.pcache) != VK_SUCCESS)
        p = VK_NULL_HANDLE;
    pvkDestroyRenderPass(s_vk.device, rp, NULL);
    return p ? vk_skeys_h2u(&p, sizeof p) : 0u;
}

static void vk_skeys_destroy_pipeline(uint64_t p)
{
    if (p) pvkDestroyPipeline(s_vk.device, vk_skeys_pipe(p), NULL);
}

static int vk_skeys_busy(void)
{
    return SDL_AtomicGet(&s_pw_urgent) > 0 || SDL_AtomicGet(&s_ap.active) > 0;
}

static rsx_skeys_ops s_skeys_ops;

/* vk_pcache_init, after the start's pre-warm is set up. */
static void vk_skeys_start(void)
{
    if (vk_prepare_mode() || !vm_base || !s_g.pcache) return;
    s_skeys_ops = (rsx_skeys_ops){
        RSX_SKEYS_OPS_VERSION, (uint32_t)sizeof(rsx_prog_inputs), (uint32_t)sizeof(vk_vdesc), vm_base,
        vk_skeys_regions, vk_skeys_translate, vk_skeys_variant, vk_skeys_build,
        vk_skeys_destroy_pipeline, vk_skeys_destroy_modules, vk_skeys_busy,
    };
    rsx_skeys_start(&s_skeys_ops);
}

static void vk_rg_translate(void);
static void vk_rg_free(void);
static int SDLCALL vk_prewarm_thread(void* arg)
{
    (void)arg;
    ps3_thread_name("pipeline prewarm");   /* Apple: its class; SDL's priority call there makes it EPERM */
#ifndef __APPLE__
    SDL_SetThreadPriority(SDL_THREAD_PRIORITY_LOW);
#endif
    s_pwj.t0 = ps3_qpc_us();
    vk_rg_translate();                     /* may add variants to s_pw.recs */
    const vk_vdesc* recs = s_pw.recs;
    const u32 n = s_pw.n;
    u32 ns = 0, nw = 0, found = 0;
    vk_pw_spv* sp = (vk_pw_spv*)malloc((size_t)n * 2u * sizeof *sp);
    vk_pw_word_count* wc = (vk_pw_word_count*)malloc((size_t)n * 2u * sizeof *wc);
    u32* buf = (u32*)malloc(VK_SPV_WORDS * sizeof *buf);
    FILE* f = NULL;
    if (sp && wc && buf) {
        for (u32 i = 0; i < n; i++) {
            sp[ns++] = (vk_pw_spv){ recs[i].vs_hash, recs[i].vs_words, -1 };
            sp[ns++] = (vk_pw_spv){ recs[i].fs_hash, recs[i].fs_words, -1 };
        }
        qsort(sp, ns, sizeof *sp, vk_pw_spv_cmp);
        u32 k = 0;
        for (u32 i = 0; i < ns; i++) if (!k || vk_pw_spv_cmp(&sp[i], &sp[k - 1])) sp[k++] = sp[i];
        ns = k;
        nw = vk_pw_count_words(wc, sp, ns);
        f = vk_pw_find_programs(sp, ns, wc, nw, buf, &found);
        if (!f) VK_LOG("pipeline pre-warm: no shader cache file to read the programs from\n");
    }
    free(wc); free(buf);
    u32 nth = 1;
    if (f) {
        fclose(f);
        VK_LOG("pipeline pre-warm: %u of the %u programs found in the shader cache (%.1f s)\n",
               found, ns, (ps3_qpc_us() - s_pwj.t0) / 1e6);
        s_pwj.sp = sp; s_pwj.ns = ns;
        if (s_pw_keep) {
            const char* e = getenv("RSX_PIPELINE_PREWARM_THREADS");
            nth = e ? (u32)atoi(e) : 2u;   /* gameplay keeps the other cores; the up-front compile adds more */
            if (nth < 1) nth = 1;
            if (nth > 8) nth = 8;
            const unsigned long long t_caches = ps3_qpc_us();
            for (u32 i = 0; i < nth; i++) {
                VkPipelineCacheCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
                                                 .initialDataSize = s_pw_blob_n, .pInitialData = s_pw_blob_n ? s_pw_blob : NULL };
                if (pvkCreatePipelineCache(s_vk.device, &ci, NULL, &s_pw_cache[i]) != VK_SUCCESS) {
                    ci.initialDataSize = 0; ci.pInitialData = NULL;
                    if (pvkCreatePipelineCache(s_vk.device, &ci, NULL, &s_pw_cache[i]) != VK_SUCCESS) s_pw_cache[i] = VK_NULL_HANDLE;
                }
            }
            if (s_pw_blob_n)
                VK_LOG("pipeline pre-warm: %u worker caches from the saved %zu bytes in %.0f ms\n", nth, s_pw_blob_n,
                       (ps3_qpc_us() - t_caches) / 1e3);
            VK_LOG("pipeline pre-warm: %u variants on %u threads, kept for the draws\n", n, nth);
        }
    }
    free(s_pw_blob); s_pw_blob = NULL; s_pw_blob_n = 0;
    SDL_Thread* extra[8] = { 0 };
    s_pw_bg_nth = nth; s_pw_total = n;
    SDL_AtomicSet(&s_pw_live, (int)nth);
    if (f) {
        for (u32 i = 1; i < nth; i++) {
            extra[i] = SDL_CreateThread(vk_prewarm_worker, "pipeline-prewarm", (void*)(uintptr_t)i);
            if (!extra[i]) SDL_AtomicAdd(&s_pw_live, -1);
        }
        vk_prewarm_worker((void*)(uintptr_t)0);
        for (u32 i = 1; i < nth; i++) if (extra[i]) SDL_WaitThread(extra[i], NULL);
        /* An up-front compile's workers (rsx_vk_prewarm_fg_start) read recs and sp too:
         * the last one out clears s_pw_running. */
        while (SDL_AtomicGet(&s_pw_running)) SDL_Delay(1);
    } else {
        SDL_AtomicSet(&s_pw_running, 0);
        if (s_pw_keep) for (u32 j = 0; j < s_pwk_cap; j++) if (s_pwk[j].key) SDL_AtomicCAS(&s_pwk[j].st, 0, 3);
    }
    free(sp); s_pwj.sp = NULL; s_pwj.ns = 0;
    free(s_pw.recs); s_pw.recs = NULL;
    vk_rg_free();
    return 0;
}

/* ---- The up-front compile's shim (Perihelion crates/runtime prewarm) ------
 * The Rust driver (phl_prewarm_*) runs the boot pre-warm in the foreground:
 * more workers join the one already building the list, the progress bar reads
 * its counters, and skipping stops only the joined workers (the boot ones go
 * on in the background). Port to do: the pre-warm itself (list, workers, keep
 * tables) to Rust behind these same calls. */
static SDL_atomic_t s_pw_fg_busy[VK_PW_MAX_WORKERS];   /* worker slot taken by a joined worker */
static int SDLCALL vk_prewarm_fg_worker(void* arg)
{
    vk_prewarm_worker(arg);
    SDL_AtomicSet(&s_pw_fg_busy[(uintptr_t)arg], 0);
    return 0;
}

/* Called again on every poll while the pre-warm runs: it joins workers up to
 * `threads` in all as slots free up and once the boot pre-warm has started its
 * own (before that the list is still being read). Returns the variants listed. */
u32 rsx_vk_prewarm_fg_start(u32 threads)
{
    const u32 total = s_pw_total ? s_pw_total : s_pw.n;
    if (!SDL_AtomicGet(&s_pw_running) || !s_pw_bg_nth || SDL_AtomicGet(&s_pw_fg_stop)) return total;
    if (threads > VK_PW_MAX_WORKERS) threads = VK_PW_MAX_WORKERS;
    for (u32 i = s_pw_bg_nth; i < threads; i++) {
        if (!SDL_AtomicCAS(&s_pw_fg_busy[i], 0, 1)) continue;
        if (s_pw_keep && !s_pw_cache[i]) {
            VkPipelineCacheCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
            if (pvkCreatePipelineCache(s_vk.device, &ci, NULL, &s_pw_cache[i]) != VK_SUCCESS) { SDL_AtomicSet(&s_pw_fg_busy[i], 0); break; }
        }
        /* Join only while the pre-warm is live: the last worker out frees nothing,
         * but the pre-warm thread frees the list once none is left. */
        int live = SDL_AtomicGet(&s_pw_live);
        while (live > 0 && !SDL_AtomicCAS(&s_pw_live, live, live + 1)) live = SDL_AtomicGet(&s_pw_live);
        if (live <= 0) { SDL_AtomicSet(&s_pw_fg_busy[i], 0); break; }
        SDL_Thread* t = SDL_CreateThread(vk_prewarm_fg_worker, "pipeline-prewarm-fg", (void*)(uintptr_t)i);
        if (!t) { SDL_AtomicAdd(&s_pw_live, -1); SDL_AtomicSet(&s_pw_fg_busy[i], 0); break; }
        SDL_DetachThread(t);
    }
    return total;
}

void rsx_vk_prewarm_fg_counts(u32* built, u32* failed, u32* absent, int* running, u32* kept, u32* keep_cap)
{
    *built = (u32)SDL_AtomicGet(&s_pw_built);
    *failed = (u32)SDL_AtomicGet(&s_pw_failed);
    *absent = (u32)SDL_AtomicGet(&s_pw_absent);
    *running = SDL_AtomicGet(&s_pw_running);
    u32 k = 0;
    for (u32 j = 0; j < s_pwk_cap; j++) { const int st = SDL_AtomicGet(&s_pwk[j].st); k += st == 2 || st == 4; }
    { const vk_pwk_more* m = (const vk_pwk_more*)SDL_AtomicGetPtr((void**)&s_pwk_more_p);
      if (m) for (u32 j = 0; j < m->cap; j++) { const int st = SDL_AtomicGet((SDL_atomic_t*)&m->e[j].st); k += st == 2 || st == 4; } }
    *kept = k;
    *keep_cap = s_pwk_kmax;
}

/* Skip: the joined workers stop after their current pipeline; a later start
 * (Compile now) clears it. */
void rsx_vk_prewarm_fg_stop(void) { SDL_AtomicSet(&s_pw_fg_stop, 1); }
void rsx_vk_prewarm_fg_resume(void) { SDL_AtomicSet(&s_pw_fg_stop, 0); }

/* ---- The pre-warm for this build's and settings' programs ---------------
 * A listed variant names its programs by SPIR-V hash, and a program's SPIR-V
 * follows the text the decompilers make of it: a decompiler change or a
 * setting the text depends on gives a list recorded before it none of its
 * programs, and each one stalls or is skipped the first time it is drawn.
 * (Until WPOS read its scale from fp_alpha, every internal resolution and
 * window size did this: owner, 1.20 at 2x, 2026-11-30.) The program list
 * records what each program was made from. At start (vk_plist_open), each
 * recorded program is generated again; where its SPIR-V is not the recorded
 * one, the listed variants using it are added again with the new programs.
 * A new text the SPIR-V cache already has is mapped at once; one it lacks is
 * translated on the pre-warm thread (vk_rg_translate) before the workers
 * start, which also puts it in the shader cache for the draws. */
typedef struct { u64 oh; u32 ow; u64 nh; u32 nw; } vk_rg_map;
typedef struct { u64 oh[2]; u32 ow[2]; char* text[2]; } vk_rg_text;
static struct {
    vk_rg_map*  map;  u32 nmap, capmap;
    vk_rg_text* todo; u32 ntodo, captodo;
    u32 programs, changed, added;
} s_rg;

static void vk_rg_map_add(u64 oh, u32 ow, u64 nh, u32 nw)
{
    if (oh == nh && ow == nw) return;
    if (s_rg.nmap == s_rg.capmap) {
        const u32 cap = s_rg.capmap ? s_rg.capmap * 2u : 256u;
        vk_rg_map* t = (vk_rg_map*)realloc(s_rg.map, cap * sizeof *t);
        if (!t) return;
        s_rg.map = t; s_rg.capmap = cap;
    }
    s_rg.map[s_rg.nmap++] = (vk_rg_map){ oh, ow, nh, nw };
    s_rg.changed++;
}

static const vk_rg_map* vk_rg_find(u64 h, u32 w)
{
    for (u32 i = 0; i < s_rg.nmap; i++) if (s_rg.map[i].oh == h && s_rg.map[i].ow == w) return &s_rg.map[i];
    return NULL;
}

/* recs[0..*n) plus, for each one whose programs map to new ones, a copy that
 * uses those: appended (reallocating *recs) unless already there. */
static void vk_rg_extend(vk_vdesc** recs, u32* n)
{
    const u32 n0 = *n;
    if (!s_rg.nmap || !n0) return;
    u32 cap = 64; while (cap < 4u * n0) cap *= 2u;
    u64* seen = (u64*)calloc(cap, sizeof *seen);
    vk_vdesc* out = (vk_vdesc*)realloc(*recs, (size_t)2u * n0 * sizeof *out);
    if (out) *recs = out;
    if (!seen || !out) { free(seen); return; }
    for (u32 i = 0; i < n0; i++) {
        const u64 k = vk_vdesc_key(&out[i]);
        u32 j = (u32)(k ^ (k >> 32)) & (cap - 1u);
        while (seen[j] && seen[j] != k) j = (j + 1u) & (cap - 1u);
        seen[j] = k;
    }
    u32 m = n0;
    for (u32 i = 0; i < n0; i++) {
        vk_vdesc d = out[i];
        const vk_rg_map* a = vk_rg_find(d.vs_hash, d.vs_words);
        const vk_rg_map* b = vk_rg_find(d.fs_hash, d.fs_words);
        if (!a && !b) continue;
        if (a) { d.vs_hash = a->nh; d.vs_words = a->nw; }
        if (b) { d.fs_hash = b->nh; d.fs_words = b->nw; }
        d.check = vk_fnv1a32((const u8*)&d, (u32)offsetof(vk_vdesc, check));
        const u64 k = vk_vdesc_key(&d);
        u32 j = (u32)(k ^ (k >> 32)) & (cap - 1u);
        while (seen[j] && seen[j] != k) j = (j + 1u) & (cap - 1u);
        if (seen[j]) continue;
        seen[j] = k;
        out[m++] = d;
    }
    s_rg.added += m - n0;
    *n = m;
    free(seen);
}

static void vk_rg_scan(void)
{
    const char* path = vk_prog_list_path();
    FILE* f = (path && *path) ? fopen(path, "rb") : NULL;
    if (!f) return;
    char m[8];
    u8* buf = (u8*)malloc(256u * 1024u);
    char* t[2] = { (char*)malloc(256u * 1024u), (char*)malloc(256u * 1024u) };
    u32* spv = (u32*)malloc(VK_SPV_WORDS * sizeof *spv);
    static const int stage[2] = { RSX_SHADER_STAGE_VERTEX, RSX_SHADER_STAGE_FRAGMENT };
    if (buf && t[0] && t[1] && spv && fread(m, 1, 8, f) == 8 && !memcmp(m, kProgMagic, 8)) {
        vk_prog_hdr h; const u8* vp; const u8* fp;
        while (vk_prog_read(f, &h, buf, 256u * 1024u, &vp, &fp) > 0) {
            if (h.in.version != RSX_PROG_INPUTS_VERSION) continue;
            int vi = 0, fi = 0; u32 nconst = 0, dbz = 0;
            rsx_draw_engine_gen_hlsl(&h.in, vp, fp, t[0], 256u * 1024u, t[1], 256u * 1024u, &vi, &fi, &nconst, &dbz);
            if (vi <= 0 || fi <= 0) continue;
            /* Before the transform-first rewrite: the draw engine's text is the plain one. */
            rsx_hlsl_memo_put(rsx_hlsl_memo_key((const u8*)&h.in, (u32)sizeof h.in, vp, h.in.vp_bytes, fp, h.in.fp_bytes),
                              t[0], t[1], vi, fi, nconst, dbz);
            if (vk_vp_xf_wanted()) (void)vk_vp_xf_first(t[0]);
            s_rg.programs++;
            const u64 oh[2] = { h.vs_hash, h.fs_hash };
            const u32 ow[2] = { h.vs_words, h.fs_words };
            int miss = 0;
            for (int s = 0; s < 2; s++) {
                u32 n = 0;
                if (rsx_hlsl_to_spirv_cached(t[s], stage[s], spv, VK_SPV_WORDS, &n) || !n) miss |= 1 << s;
                else vk_rg_map_add(oh[s], ow[s], vk_spv_hash(spv, n), n);
            }
            if (!miss) continue;
            if (s_rg.ntodo == s_rg.captodo) {
                const u32 cap = s_rg.captodo ? s_rg.captodo * 2u : 64u;
                vk_rg_text* nt = (vk_rg_text*)realloc(s_rg.todo, cap * sizeof *nt);
                if (!nt) break;
                s_rg.todo = nt; s_rg.captodo = cap;
            }
            vk_rg_text* r = &s_rg.todo[s_rg.ntodo++];
            for (int s = 0; s < 2; s++) {
                r->oh[s] = oh[s]; r->ow[s] = ow[s];
                r->text[s] = (miss >> s) & 1 ? strdup(t[s]) : NULL;
            }
        }
    }
    fclose(f);
    free(buf); free(t[0]); free(t[1]); free(spv);
}

/* The pre-warm thread, before it looks its programs up: the texts the SPIR-V
 * cache lacked, translated (into the cache), and the list extended again. */
static void vk_rg_translate(void)
{
    if (!s_rg.ntodo) return;
    const unsigned long long t0 = ps3_qpc_us();
    static const int stage[2] = { RSX_SHADER_STAGE_VERTEX, RSX_SHADER_STAGE_FRAGMENT };
    u32* spv = (u32*)malloc(VK_SPV_WORDS * sizeof *spv);
    const u32 before = s_rg.nmap;
    u32 done = 0;
    char log[512];
    for (u32 i = 0; i < s_rg.ntodo; i++) {
        vk_rg_text* r = &s_rg.todo[i];
        for (int s = 0; s < 2; s++) {
            if (!r->text[s]) continue;
            u32 n = 0;
            if (spv && !SDL_AtomicGet(&s_pw.stop) &&
                !rsx_hlsl_to_spirv(r->text[s], stage[s], spv, VK_SPV_WORDS, &n, log, sizeof log) && n) {
                vk_rg_map_add(r->oh[s], r->ow[s], vk_spv_hash(spv, n), n);
                done++;
            }
            free(r->text[s]); r->text[s] = NULL;
        }
    }
    free(spv);
    free(s_rg.todo); s_rg.todo = NULL; s_rg.ntodo = s_rg.captodo = 0;
    const u32 n_before = s_pw.n;
    if (s_rg.nmap > before) vk_rg_extend(&s_pw.recs, &s_pw.n);   /* copies already there are not added twice */
    if (s_pw_keep && s_pw.n > n_before && s_pwk_room) {           /* kept for the draws too */
        /* Within the same limit as s_pwk: the newest s_pwk_room of them (the rest are
         * built and destroyed, warming the driver cache, as the older listed ones are). */
        const u32 first = s_pw.n - n_before > s_pwk_room ? s_pw.n - s_pwk_room : n_before;
        u32 cap = 64; while (cap < 2u * (s_pw.n - first)) cap *= 2u;
        vk_pwk_more* t = (vk_pwk_more*)calloc(1, sizeof *t + (size_t)cap * sizeof(vk_pwk));
        if (t) {
            t->cap = cap;
            for (u32 i = first; i < s_pw.n; i++) {
                const u64 key = vk_vdesc_key(&s_pw.recs[i]);
                if (s_pwk && vk_pwk_probe(s_pwk, s_pwk_cap, key)) continue;
                u32 j = (u32)(key ^ (key >> 32)) & (cap - 1u);
                while (t->e[j].key && t->e[j].key != key) j = (j + 1u) & (cap - 1u);
                t->e[j].key = key;
            }
            SDL_AtomicSetPtr((void**)&s_pwk_more_p, t);
        }
    }
    VK_LOG("pipeline pre-warm: %u programs translated for this build in %.1f s, %u variants added for it in all\n",
           done, (ps3_qpc_us() - t0) / 1e6, s_rg.added);
}

static void vk_rg_free(void)
{
    for (u32 i = 0; i < s_rg.ntodo; i++) { free(s_rg.todo[i].text[0]); free(s_rg.todo[i].text[1]); }
    free(s_rg.todo); free(s_rg.map);
    memset(&s_rg, 0, sizeof s_rg);
}

/* vk_pcache_init: load the list (dropping a torn tail, duplicates, and all
 * but the newest half when it is over VK_PLIST_MAX), keep it open for
 * appending, and start the pre-warm when the cache needs rebuilding. */
static void vk_plist_open(int rebuild)
{
    const char* path = getenv("RSX_PIPELINE_LIST");
    if (!path || !*path) return;
    vk_vdesc* recs = NULL;
    u32 n = 0;
    int rewrite = 1;                                         /* no usable file: start one */
    u32 upgraded = 0;
    FILE* f = fopen(path, "rb");
    if (f) {
        char magic[8]; u32 hdr[2];
        fseek(f, 0, SEEK_END); const long len = ftell(f); fseek(f, 0, SEEK_SET);
        if (len >= 16 && fread(magic, 1, 8, f) == 8 && fread(hdr, 4, 2, f) == 2 &&
            !memcmp(magic, kPlistMagic, 8) && hdr[0] == (u32)sizeof(vk_vdesc)) {
            const u32 total = (u32)((len - 16) / (long)sizeof(vk_vdesc));
            rewrite = (len - 16) % (long)sizeof(vk_vdesc) != 0 || hdr[1] == 0u;   /* a torn tail, an old list */
            recs = (vk_vdesc*)malloc((size_t)(total ? total : 1u) * sizeof *recs);
            u32 i = 0;
            for (; recs && i < total && fread(&recs[n], sizeof *recs, 1, f) == 1; i++) {
                vk_vdesc* r = &recs[n];
                if (hdr[1] == 0u && vk_vdesc_ok(r) && r->blend && r->blend_f[0] == VK_BLEND_FACTOR_ONE && r->blend_f[1] == VK_BLEND_FACTOR_ZERO &&
                    r->blend_f[3] == VK_BLEND_FACTOR_ONE && r->blend_f[4] == VK_BLEND_FACTOR_ZERO) {
                    r->blend_f[3] = VK_BLEND_FACTOR_CONSTANT_ALPHA;
                    r->check = vk_fnv1a32((const u8*)r, (u32)offsetof(vk_vdesc, check));
                    upgraded++;
                }
                if (!vk_vdesc_ok(&recs[n]) || vk_plist_seen(vk_vdesc_key(&recs[n]))) rewrite = 1;
                else n++;
            }
            if (i != total) rewrite = 1;
        }
        fclose(f);
    }
    if (n > VK_PLIST_MAX) {                                  /* keep the newest half */
        const u32 drop = n - VK_PLIST_MAX / 2u;
        memmove(recs, recs + drop, (size_t)(n - drop) * sizeof *recs);
        n -= drop;
        free(s_pl.seen); s_pl.seen = NULL; s_pl.cap = s_pl.n = 0;
        for (u32 i = 0; i < n; i++) vk_plist_seen(vk_vdesc_key(&recs[i]));
        rewrite = 1;
    }
    if (rewrite) {                                           /* publish a complete temporary file */
        char tmp[1100];
        FILE* o = vk_open_cache_tmp(path, tmp, sizeof tmp);
        int ok = o != NULL;
        if (o) {
            const u32 hdr[2] = { (u32)sizeof(vk_vdesc), 1u };
            ok = fwrite(kPlistMagic, 1, 8, o) == 8 && fwrite(hdr, 4, 2, o) == 2 &&
                 (n == 0 || fwrite(recs, sizeof *recs, n, o) == n);
            ok = vk_finish_cache_write(o, ok, tmp, path) == 0;
        }
        if (!ok) {
            VK_LOG("pipeline list: cannot write %s; variants are not recorded\n", path);
            free(recs);
            return;
        }
    }
    s_pl.f = fopen(path, "ab");
    VK_LOG("pipeline list: %s, %u variants%s\n", path, n, s_pl.f ? "" : " (cannot append)");
    if (upgraded) { VK_LOG("pipeline list: %u variants take the blend constant now%c", upgraded, 10); rebuild = 1; }
    if (vk_prepare_mode()) {                                 /* rsx_vulkan_prepare_shaders builds them */
        s_pw.recs = recs; s_pw.n = n;
        return;
    }
    const char* pw = getenv("RSX_PIPELINE_PREWARM");
#if defined(__APPLE__) || defined(__ANDROID__)   /* phone drivers compile slower still, so the stutter it saves is larger */
    if (!pw || !*pw) pw = "keep";
#endif
    /* Compiling before play (APH_COMPILE_SHADERS, the default): every platform keeps
     * what the pre-warm builds for the draws, so a warm start is cache hits up front
     * and none of them is built at draw time. */
    if ((!pw || !*pw) && phl_prewarm_setting()) pw = "keep";
    if (pw && *pw) rebuild = pw[0] != '0';
    if (rebuild && n) {                                      /* this build's programs */
        const u32 listed = n;
        vk_rg_scan();
        vk_rg_extend(&recs, &n);
        if (s_rg.programs)
            VK_LOG("pipeline list: %u recorded programs generated again, %u shader stages differ in this build, "
                   "%u more variants to pre-warm (%u to translate first)%c", s_rg.programs, s_rg.changed, n - listed, s_rg.ntodo, 10);
    }
    s_pw_keep = rebuild && n && pw && !strcmp(pw, "keep");
    if (s_pw_keep) {
        /* Kept pipelines stay alive until the renderer stops, outside the draw
         * engine's eviction: hold only the newest RSX_PIPELINE_PREWARM_KEEP_MAX
         * listed variants (default 4096; the list appends, so newest is last).
         * The older ones are still built, which warms the driver's cache, and
         * destroyed right away. */
        const char* km = getenv("RSX_PIPELINE_PREWARM_KEEP_MAX");
        const u32 kmax = km && *km ? (u32)strtoul(km, NULL, 10) : 4096u;
        const u32 from = n > kmax ? n - kmax : 0u;
        u32 cap = 64; while (cap < 2u * (n - from)) cap *= 2u;
        s_pwk = (vk_pwk*)calloc(cap, sizeof *s_pwk);
        if (!s_pwk) s_pw_keep = 0;
        else {
            s_pwk_cap = cap;
            if (from) VK_LOG("pipeline list: keeping the newest %u of %u pre-built variants%c", n - from, n, 10);
            s_pwk_room = kmax - (n - from);
            s_pwk_kmax = kmax;
            for (u32 i = from; i < n; i++) {
                const u64 key = vk_vdesc_key(&recs[i]);
                u32 j = (u32)(key ^ (key >> 32)) & (cap - 1u);
                while (s_pwk[j].key && s_pwk[j].key != key) j = (j + 1u) & (cap - 1u);
                s_pwk[j].key = key;
            }
        }
    }
    if (!s_pw_keep) { free(s_pw_blob); s_pw_blob = NULL; s_pw_blob_n = 0; }
    if (rebuild && n) {
        s_pw.recs = recs; s_pw.n = n;
        SDL_AtomicSet(&s_pw.stop, 0);
        SDL_AtomicSet(&s_pw_running, 1);
        s_pw.thread = SDL_CreateThread(vk_prewarm_thread, "pipeline-prewarm", NULL);
        if (s_pw.thread) {
            VK_LOG("pipeline pre-warm: rebuilding the %u listed variants in the background\n", n);
            return;
        }
        s_pw.recs = NULL; s_pw.n = 0; SDL_AtomicSet(&s_pw_running, 0);
    } else if (rebuild) {
        VK_LOG("pipeline pre-warm: nothing listed yet; expect shader-compile stutter the first time each area is seen\n");
    }
    free(recs);
}

/* vk_guest_shutdown: the pre-warm stops after the pipeline it is building. */
static void vk_plist_close(void)
{
    rsx_skeys_stop();                    /* its pipelines go before the device */
    if (s_pw.thread) {
        SDL_AtomicSet(&s_pw.stop, 1);
        SDL_WaitThread(s_pw.thread, NULL);
        s_pw.thread = NULL;
    }
    for (u32 j = 0; j < s_pwk_cap; j++)
        if (s_pwk[j].pipe && SDL_AtomicGet(&s_pwk[j].st) == 2) pvkDestroyPipeline(s_vk.device, s_pwk[j].pipe, NULL);
    free(s_pwk); s_pwk = NULL; s_pwk_cap = 0; s_pwk_room = 0;
    { vk_pwk_more* m = (vk_pwk_more*)SDL_AtomicGetPtr((void**)&s_pwk_more_p);
      SDL_AtomicSetPtr((void**)&s_pwk_more_p, NULL);
      if (m) for (u32 j = 0; j < m->cap; j++)
          if (m->e[j].pipe && SDL_AtomicGet(&m->e[j].st) == 2) pvkDestroyPipeline(s_vk.device, m->e[j].pipe, NULL);
      free(m); }
    for (u32 i = 0; i < VK_PW_MAX_WORKERS; i++) if (s_pw_cache[i]) { pvkDestroyPipelineCache(s_vk.device, s_pw_cache[i], NULL); s_pw_cache[i] = VK_NULL_HANDLE; }
    SDL_AtomicSet(&s_pw_merge, 0);
    free(s_pw_blob); s_pw_blob = NULL; s_pw_blob_n = 0;
    vk_rg_free();
    if (s_pl.f) fclose(s_pl.f);
    free(s_pl.seen);
    memset(&s_pl, 0, sizeof s_pl);
}


/* ---- the shader prepare (APH_PREPARE=1) --------------------------------
 * Every variant in pipelinelist.bin built again into the pipeline cache on all
 * cores at once, in the foreground, before play: what the background pre-warm
 * does on one low-priority thread while the game runs. No window: the
 * launcher reads <cache folder>/shaders.progress (vk_prep_progress_thread) for
 * its bar. */
static struct {
    SDL_atomic_t next, built, failed, absent, state;  /* state: rsx_vulkan_prepare_progress */
    const vk_pw_spv* sp;
    u32 ns;
    const char* spv_path;
} s_prep;
static u32 s_prep_total;

static int rsx_vk_regen_done(void);
static int rsx_vk_regen_total(void);

void rsx_vulkan_prepare_progress(int out[5])
{
    out[0] = SDL_AtomicGet(&s_prep.state);   /* 0 starting, 1 reading, 2 building, 3 done, 4 failed, 5 regenerating */
    if (out[0] == 5) {
        out[1] = rsx_vk_regen_done(); out[2] = rsx_vk_regen_total(); out[3] = out[4] = 0;
        return;
    }
    out[1] = SDL_AtomicGet(&s_prep.built) + SDL_AtomicGet(&s_prep.failed) + SDL_AtomicGet(&s_prep.absent);
    out[2] = (int)s_prep_total;
    out[3] = SDL_AtomicGet(&s_prep.failed);
    out[4] = SDL_AtomicGet(&s_prep.absent);
}

static int SDLCALL vk_prep_worker(void* arg)
{
    (void)arg;
    ps3_thread_name("shader prepare");
    const vk_vdesc* recs = s_pw.recs;
    const u32 n = s_pw.n;
    u32* buf = (u32*)malloc(VK_SPV_WORDS * sizeof *buf);
    FILE* f = fopen(s_prep.spv_path, "rb");
    VkRenderPass rp[2][RSX_BE_MAX_COLOR_TARGETS + 1];
    memset(rp, 0, sizeof rp);
    VkShaderModule vm = VK_NULL_HANDLE, fm = VK_NULL_HANDLE;
    const vk_pw_spv* vcur = NULL;
    const vk_pw_spv* fcur = NULL;
    for (;;) {
        const u32 i = (u32)SDL_AtomicAdd(&s_prep.next, 1);
        if (i >= n) break;
        const vk_vdesc* d = &recs[i];
        const vk_pw_spv* vs = vk_pw_find((vk_pw_spv*)s_prep.sp, s_prep.ns, d->vs_hash, d->vs_words);
        const vk_pw_spv* fs = vk_pw_find((vk_pw_spv*)s_prep.sp, s_prep.ns, d->fs_hash, d->fs_words);
        if (!vs || vs->off < 0 || !fs || fs->off < 0) { SDL_AtomicIncRef(&s_prep.absent); continue; }
        if (!buf || !f) { SDL_AtomicIncRef(&s_prep.failed); continue; }
        if (vs != vcur) {
            if (vm) pvkDestroyShaderModule(s_vk.device, vm, NULL);
            vm = vk_pw_module(f, vs, buf); vcur = vs;
        }
        if (fs != fcur) {
            if (fm) pvkDestroyShaderModule(s_vk.device, fm, NULL);
            fm = vk_pw_module(f, fs, buf); fcur = fs;
        }
        VkRenderPass* r = &rp[d->rt_fi][d->rt_count];
        if (!*r) *r = vk_eng_make_render_pass(d->rt_count, d->rt_fi, 0, 0);
        VkPipeline p = VK_NULL_HANDLE;
        if (!vm || !fm || !*r || vk_vdesc_build(d, vm, fm, *r, &p, 0, s_g.pcache) != VK_SUCCESS) {
            SDL_AtomicIncRef(&s_prep.failed); continue;
        }
        pvkDestroyPipeline(s_vk.device, p, NULL);
        SDL_AtomicIncRef(&s_prep.built);
    }
    if (vm) pvkDestroyShaderModule(s_vk.device, vm, NULL);
    if (fm) pvkDestroyShaderModule(s_vk.device, fm, NULL);
    for (u32 fi = 0; fi < 2; fi++)
        for (u32 c = 0; c <= RSX_BE_MAX_COLOR_TARGETS; c++)
            if (rp[fi][c]) pvkDestroyRenderPass(s_vk.device, rp[fi][c], NULL);
    if (f) fclose(f);
    free(buf);
    return 0;
}

/* ---- the prepare's first step: programlist.bin regenerated ------------------
 * Every recorded program pair's text made again by the current translator
 * (rsx_draw_engine_gen_hlsl) and translated (a SPIR-V cache hit when the text
 * did not change). Where a stage's SPIR-V is new, the old (hash, size) maps to
 * the new one: pipelinelist.bin's variants are remapped and both lists
 * rewritten. Single-threaded: the decompilers keep their switches in globals. */
typedef struct { u64 oh; u32 ow; u64 nh; u32 nw; } vk_spv_map;

static int vk_spv_map_cmp(const void* a, const void* b)
{
    const vk_spv_map* x = (const vk_spv_map*)a;
    const vk_spv_map* y = (const vk_spv_map*)b;
    if (x->oh != y->oh) return x->oh < y->oh ? -1 : 1;
    return x->ow < y->ow ? -1 : x->ow > y->ow;
}

static SDL_atomic_t s_regen_done, s_regen_total;
static u32 s_rg_stats[4];     /* programs, stages changed, variants remapped, failed: for shaders.stamp */
static double s_rg_secs;
static int rsx_vk_regen_done(void) { return SDL_AtomicGet(&s_regen_done); }
static int rsx_vk_regen_total(void) { return SDL_AtomicGet(&s_regen_total); }

static int vk_regen_translate(const char* hlsl, int stage, u32* spv, u64* h, u32* w, char* log)
{
    u32 n = 0;
    if (rsx_hlsl_to_spirv(hlsl, stage, spv, VK_SPV_WORDS, &n, log, 512) || !n) return -1;
    *h = vk_spv_hash(spv, n); *w = n;
    return 0;
}

/* Rewrite through a unique temporary file with `write(f, arg)` filling it; 0 ok. */
static int vk_rewrite_file(const char* path, int (*write)(FILE*, void*), void* arg)
{
    char tmp[1100];
    FILE* o = vk_open_cache_tmp(path, tmp, sizeof tmp);
    if (!o) return -1;
    const int written = write(o, arg) == 0;
    return vk_finish_cache_write(o, written, tmp, path);
}

static int vk_plist_write_all(FILE* o, void* arg)
{
    (void)arg;
    const u32 hdr[2] = { (u32)sizeof(vk_vdesc), 1u };
    if (fwrite(kPlistMagic, 1, 8, o) != 8 || fwrite(hdr, 4, 2, o) != 2) return -1;
    return (s_pw.n == 0 || fwrite(s_pw.recs, sizeof *s_pw.recs, s_pw.n, o) == s_pw.n) ? 0 : -1;
}

typedef struct { const char* src; const vk_spv_map* m; u32 nm; } vk_prog_rw;

static const vk_spv_map* vk_spv_map_find(const vk_spv_map* m, u32 n, u64 h, u32 w)
{
    const vk_spv_map k = { h, w, 0, 0 };
    return (const vk_spv_map*)bsearch(&k, m, n, sizeof *m, vk_spv_map_cmp);
}

static int vk_prog_write_all(FILE* o, void* arg)
{
    const vk_prog_rw* rw = (const vk_prog_rw*)arg;
    FILE* f = fopen(rw->src, "rb");
    u8* buf = (u8*)malloc(256u * 1024u);
    char m[8];
    int ok = f && buf && fread(m, 1, 8, f) == 8 && !memcmp(m, kProgMagic, 8) && fwrite(kProgMagic, 1, 8, o) == 8;
    if (ok) {
        vk_prog_hdr h; const u8* vp; const u8* fp;
        while (vk_prog_read(f, &h, buf, 256u * 1024u, &vp, &fp) > 0) {
            const vk_spv_map* a = vk_spv_map_find(rw->m, rw->nm, h.vs_hash, h.vs_words);
            const vk_spv_map* b = vk_spv_map_find(rw->m, rw->nm, h.fs_hash, h.fs_words);
            if (a) { h.vs_hash = a->nh; h.vs_words = a->nw; }
            if (b) { h.fs_hash = b->nh; h.fs_words = b->nw; }
            vk_prog_write(o, &h, vp, fp);
        }
    }
    if (f) fclose(f);
    free(buf);
    return ok ? 0 : -1;
}

/* Returns how many pipeline variants were remapped (0: the text did not change). */
static u32 vk_prep_regen(void)
{
    const char* path = vk_prog_list_path();
    if (!path || !*path) return 0;
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    const unsigned long long t0 = ps3_qpc_us();
    u8* buf = (u8*)malloc(256u * 1024u);
    char* vs = (char*)malloc(256u * 1024u);
    char* ps = (char*)malloc(256u * 1024u);
    u32* spv = (u32*)malloc(VK_SPV_WORDS * sizeof *spv);
    char log[512];
    vk_spv_map* map = NULL;
    u32 nmap = 0, capmap = 0, total = 0, done = 0, failed = 0, changed = 0, skipped = 0;
    char m[8];
    if (!buf || !vs || !ps || !spv || fread(m, 1, 8, f) != 8 || memcmp(m, kProgMagic, 8) != 0) goto out;
    {   /* count first, for the bar */
        vk_prog_hdr h; const u8* vp; const u8* fp;
        const long start = ftell(f);
        while (vk_prog_read(f, &h, buf, 256u * 1024u, &vp, &fp) > 0) total++;
        fseek(f, start, SEEK_SET);
        SDL_AtomicSet(&s_regen_total, (int)total);
        SDL_AtomicSet(&s_prep.state, 5);
        while (vk_prog_read(f, &h, buf, 256u * 1024u, &vp, &fp) > 0) {
            SDL_AtomicSet(&s_regen_done, (int)++done);
            if (h.in.version != RSX_PROG_INPUTS_VERSION) { skipped++; continue; }
            int vi = 0, fi = 0; u32 nconst = 0;
            rsx_draw_engine_gen_hlsl(&h.in, vp, fp, vs, 256u * 1024u, ps, 256u * 1024u, &vi, &fi, &nconst, NULL);
            if (vi > 0 && vk_vp_xf_wanted()) (void)vk_vp_xf_first(vs);
            u64 vh, fh; u32 vw, fw;
            if (vi <= 0 || fi <= 0 ||
                vk_regen_translate(vs, RSX_SHADER_STAGE_VERTEX, spv, &vh, &vw, log) ||
                vk_regen_translate(ps, RSX_SHADER_STAGE_FRAGMENT, spv, &fh, &fw, log)) { failed++; continue; }
            const u64 oh[2] = { h.vs_hash, h.fs_hash }, nh[2] = { vh, fh };
            const u32 ow[2] = { h.vs_words, h.fs_words }, nw[2] = { vw, fw };
            for (int s = 0; s < 2; s++) {
                if (oh[s] == nh[s] && ow[s] == nw[s]) continue;
                if (nmap == capmap) {
                    capmap = capmap ? capmap * 2u : 256u;
                    vk_spv_map* t = (vk_spv_map*)realloc(map, capmap * sizeof *map);
                    if (!t) goto out;
                    map = t;
                }
                map[nmap++] = (vk_spv_map){ oh[s], ow[s], nh[s], nw[s] };
                changed++;
            }
        }
    }
out:
    fclose(f);
    free(buf); free(vs); free(ps); free(spv);
    u32 remapped = 0;
    if (nmap) {
        qsort(map, nmap, sizeof *map, vk_spv_map_cmp);
        /* Remap the variants; two that now name the same programs and state are one. */
        free(s_pl.seen); s_pl.seen = NULL; s_pl.cap = s_pl.n = 0;
        u32 k = 0;
        for (u32 i = 0; i < s_pw.n; i++) {
            vk_vdesc d = s_pw.recs[i];
            const vk_spv_map* a = vk_spv_map_find(map, nmap, d.vs_hash, d.vs_words);
            const vk_spv_map* b = vk_spv_map_find(map, nmap, d.fs_hash, d.fs_words);
            if (a) { d.vs_hash = a->nh; d.vs_words = a->nw; }
            if (b) { d.fs_hash = b->nh; d.fs_words = b->nw; }
            if (a || b) { d.check = vk_fnv1a32((const u8*)&d, (u32)offsetof(vk_vdesc, check)); remapped++; }
            if (!vk_plist_seen(vk_vdesc_key(&d))) s_pw.recs[k++] = d;
        }
        s_pw.n = k;
        const char* lp = getenv("RSX_PIPELINE_LIST");
        if (s_pl.f) { fclose(s_pl.f); s_pl.f = NULL; }
        if (lp && *lp && vk_rewrite_file(lp, vk_plist_write_all, NULL) != 0)
            VK_LOG("shader prepare: cannot rewrite %s%c", lp, 10);
        vk_prog_rw rw = { path, map, nmap };
        if (s_pg.f) { fclose(s_pg.f); s_pg.f = NULL; }
        if (vk_rewrite_file(path, vk_prog_write_all, &rw) != 0)
            VK_LOG("shader prepare: cannot rewrite %s%c", path, 10);
    }
    VK_LOG("shader prepare: %u programs regenerated in %.1f s: %u shader stages changed, %u variants remapped, "
           "%u failed, %u from an older recorder\n", done, (ps3_qpc_us() - t0) / 1e6, changed, remapped, failed, skipped);
    s_rg_stats[0] = done; s_rg_stats[1] = changed; s_rg_stats[2] = remapped; s_rg_stats[3] = failed;
    s_rg_secs = (ps3_qpc_us() - t0) / 1e6;
    free(map);
    return remapped;
}

/* <cache folder>/shaders.progress, rewritten every 250 ms while the prepare
 * runs: "state done total failed absent" (rsx_vulkan_prepare_progress), one
 * line. The launcher polls it for its bar; state 3 or 4 is the last write. */
static SDL_atomic_t s_prep_pstop;
static void vk_prep_progress_write(void)
{
    char path[1100];
    if (!vk_cache_sibling(path, sizeof path, "shaders.progress")) return;
    int p[5];
    rsx_vulkan_prepare_progress(p);
    FILE* f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "%d %d %d %d %d\n", p[0], p[1], p[2], p[3], p[4]);
    fclose(f);
}
static int SDLCALL vk_prep_progress_thread(void* arg)
{
    (void)arg;
    while (!SDL_AtomicGet(&s_prep_pstop)) { vk_prep_progress_write(); SDL_Delay(250); }
    return 0;
}

/* After rsx_vulkan_backend_init with APH_PREPARE=1 (main.cpp). Writes
 * <cache folder>/shaders.stamp. Returns 0 when no variant failed. */
static int vk_prepare_shaders_run(void);
int rsx_vulkan_prepare_shaders(void)
{
    SDL_AtomicSet(&s_prep_pstop, 0);
    SDL_Thread* pth = SDL_CreateThread(vk_prep_progress_thread, "shader-prepare-progress", NULL);
    const int r = vk_prepare_shaders_run();
    SDL_AtomicSet(&s_prep_pstop, 1);
    if (pth) SDL_WaitThread(pth, NULL);
    vk_prep_progress_write();                                /* the final state */
    return r;
}

static int vk_prepare_shaders_run(void)
{
    const unsigned long long t0 = ps3_qpc_us();
    SDL_AtomicSet(&s_prep.state, 1);
    s_prep.spv_path = getenv("RSX_SHADER_CACHE");
    if (s_g.on && s_g.pcache && s_prep.spv_path && *s_prep.spv_path) {
        rsx_hlsl_to_spirv_cache_open();
        vk_prep_regen();                                     /* new text for recorded programs, lists remapped */
        SDL_AtomicSet(&s_prep.state, 1);
    }
    const u32 n = s_pw.n;
    s_prep_total = n;
    if (!s_g.on || !s_g.pcache || !s_prep.spv_path || !*s_prep.spv_path) {
        VK_LOG("shader prepare: no pipeline or shader cache to prepare%c", 10);
        SDL_AtomicSet(&s_prep.state, 4);
        return -1;
    }
    if (!n) {
        VK_LOG("shader prepare: nothing listed yet (play a while first)%c", 10);
        SDL_AtomicSet(&s_prep.state, 3);
        return 0;
    }
    rsx_hlsl_to_spirv_cache_open();                          /* a torn file is rewritten first */
    vk_pw_spv* sp = (vk_pw_spv*)malloc((size_t)n * 2u * sizeof *sp);
    vk_pw_word_count* wc = (vk_pw_word_count*)malloc((size_t)n * 2u * sizeof *wc);
    u32* buf = (u32*)malloc(VK_SPV_WORDS * sizeof *buf);
    u32 ns = 0, nw = 0, found = 0;
    FILE* f = NULL;
    if (sp && wc && buf) {
        const vk_vdesc* recs = s_pw.recs;
        for (u32 i = 0; i < n; i++) {
            sp[ns++] = (vk_pw_spv){ recs[i].vs_hash, recs[i].vs_words, -1 };
            sp[ns++] = (vk_pw_spv){ recs[i].fs_hash, recs[i].fs_words, -1 };
        }
        qsort(sp, ns, sizeof *sp, vk_pw_spv_cmp);
        u32 k = 0;
        for (u32 i = 0; i < ns; i++) if (!k || vk_pw_spv_cmp(&sp[i], &sp[k - 1])) sp[k++] = sp[i];
        ns = k;
        nw = vk_pw_count_words(wc, sp, ns);
        f = vk_pw_find_programs(sp, ns, wc, nw, buf, &found);
    }
    free(buf); free(wc);
    if (!f) {
        VK_LOG("shader prepare: cannot read the shader cache%c", 10);
        free(sp);
        SDL_AtomicSet(&s_prep.state, 4);
        return -1;
    }
    fclose(f);
    s_prep.sp = sp; s_prep.ns = ns;
    VK_LOG("shader prepare: %u variants, %u of %u programs in the shader cache (%.1f s)\n",
           n, found, ns, (ps3_qpc_us() - t0) / 1e6);
    SDL_AtomicSet(&s_prep.state, 2);
    long nc = SDL_GetCPUCount();
    const char* te = getenv("APH_PREPARE_THREADS");
    if (te && atoi(te) > 0) nc = atoi(te);
    if (nc < 1) nc = 1;
    if (nc > 16) nc = 16;
    SDL_Thread* th[16];
    int nt = 0;
    for (long i = 0; i < nc; i++) {
        th[nt] = SDL_CreateThread(vk_prep_worker, "shader-prepare", NULL);
        if (th[nt]) nt++;
    }
    if (!nt) vk_prep_worker(NULL);
    unsigned long long tlog = ps3_qpc_us();
    while (nt && (u32)SDL_AtomicGet(&s_prep.next) < n) {
        SDL_Delay(100);
        const unsigned long long now = ps3_qpc_us();
        if (now - tlog >= 5000000ull) {
            tlog = now;
            VK_LOG("shader prepare: %d of %u built (%.1f s)\n", SDL_AtomicGet(&s_prep.built), n, (now - t0) / 1e6);
        }
    }
    for (int i = 0; i < nt; i++) SDL_WaitThread(th[i], NULL);
    const int built = SDL_AtomicGet(&s_prep.built), failed = SDL_AtomicGet(&s_prep.failed),
              absent = SDL_AtomicGet(&s_prep.absent);
    const double secs = (ps3_qpc_us() - t0) / 1e6;
    VK_LOG("shader prepare: %d of %u variants built in %.1f s on %d threads (%d without their programs, %d failed)\n",
           built, n, secs, nt ? nt : 1, absent, failed);
    s_g.pcache_dirty++;
    vk_pcache_save(1);
    free(sp); s_prep.sp = NULL;
    free(s_pw.recs); s_pw.recs = NULL; s_pw.n = 0;
    /* The stamp: which driver and which build these pipelines are for. */
    char path[1100];
    if (vk_cache_sibling(path, sizeof path, "shaders.stamp")) {
        FILE* o = fopen(path, "w");
        if (o) {
            VkPhysicalDeviceProperties p;
            pvkGetPhysicalDeviceProperties(s_vk.phys, &p);
            const char* tag = getenv("APH_PREPARE_TAG");
            fprintf(o, "build=%s\nprograms=%u\nstages_changed=%u\nremapped=%u\nregen_failed=%u\nregen_seconds=%.1f\ndriver=",
                    tag ? tag : "", s_rg_stats[0], s_rg_stats[1], s_rg_stats[2], s_rg_stats[3], s_rg_secs);
            for (int i = 0; i < VK_UUID_SIZE; i++) fprintf(o, "%02x", p.pipelineCacheUUID[i]);
            fprintf(o, "\ndriver_version=%u\nvariants=%u\nbuilt=%d\nabsent=%d\nfailed=%d\nseconds=%.1f\nthreads=%d\ntime=%lld\n",
                    p.driverVersion, n, built, absent, failed, secs, nt ? nt : 1, (long long)time(NULL));
            fclose(o);
        }
    }
    vk_shaders_state("ok");
    SDL_AtomicSet(&s_prep.state, 3);
    return failed ? -1 : 0;
}

static const VkPrimitiveTopology k_vk_topo[VK_ENG_TOPOLOGIES] = {
    VK_PRIMITIVE_TOPOLOGY_POINT_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
    VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP };

/* ---- New pipelines, compiled off the render thread -------------------------
 * A variant is first asked for with FAIL_ON_PIPELINE_COMPILE_REQUIRED
 * (VK_EXT_pipeline_creation_cache_control): one the pipeline cache already
 * has is made at once, as before. One it lacks needs the driver's compiler
 * -- a single new effect or material froze the game 140-210 ms on the
 * owner's RTX 3070 Ti (v66 log) -- so it goes to this thread, and the draws
 * that need it are skipped until it is ready (that one object or effect
 * missing for a few frames instead of everything stopping). Pipelines made
 * here land in pipelinelist.bin and the pipeline cache like any other, so the
 * next run has them. APH_ASYNC_PIPELINES=0: compile on the render
 * thread, as before; also when the queue is full. */

/* A pipeline's two programs, translated and made into modules on a
 * builder (glslang is thread-safe once initialised; the SPIR-V cache locks
 * itself). The render thread only sees P->mods go 1 -> 2 or 3. */
static void vk_ap_translate(vk_eng_pipe* P, u32* spv)
{
    static const int stage[2] = { RSX_SHADER_STAGE_VERTEX, RSX_SHADER_STAGE_FRAGMENT };
    VkShaderModule* mod[2] = { &P->vs, &P->fs };
    u64* hash[2] = { &P->vs_hash, &P->fs_hash };
    u32* words[2] = { &P->vs_words, &P->fs_words };
    const unsigned long long t0 = ps3_qpc_us();
    int ok = spv != NULL;
    for (int s = 0; s < 2 && ok; s++) {
        if (s == 0 && P->tm_parent) continue;   /* a specialisation: its pipeline's vertex module */
        u32 n = 0;
        char log[512];
        if (rsx_hlsl_to_spirv(P->text[s], stage[s], spv, VK_SPV_WORDS, &n, log, sizeof log) || !n) {
            VK_LOG("engine: %s translation failed (background): %s\n", s ? "fragment" : "vertex", log);
            ok = 0;
            break;
        }
        VkShaderModuleCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                        .codeSize = (size_t)n * 4u, .pCode = spv };
        *hash[s] = vk_spv_hash(spv, n);
        *words[s] = n;
        ok = pvkCreateShaderModule(s_vk.device, &ci, NULL, mod[s]) == VK_SUCCESS;
    }
    P->mods_ms = (u32)((ps3_qpc_us() - t0) / 1000u);
    SDL_MemoryBarrierRelease();                 /* the modules and hashes, before the state */
    SDL_AtomicSet(&P->mods, ok ? 2 : 3);
}

static int SDLCALL vk_ap_thread(void* arg)
{
    const u32 wi = (u32)(uintptr_t)arg;
    u32* spv = (u32*)malloc(VK_SPV_WORDS * sizeof *spv);
    ps3_thread_name("pipeline build %u", wi);
    for (;;) {
        SDL_LockMutex(s_ap.mu);
        while (s_ap.head == s_ap.tail && !s_ap.stop) SDL_CondWait(s_ap.cv, s_ap.mu);
        if (s_ap.stop) { SDL_UnlockMutex(s_ap.mu); break; }
        const u32 pi = s_ap.q[s_ap.head % VK_AP_QUEUE].pipe, t = s_ap.q[s_ap.head % VK_AP_QUEUE].topo;
        const VkRenderPass rp = s_ap.q[s_ap.head % VK_AP_QUEUE].rp;
        s_ap.head++;
        SDL_UnlockMutex(s_ap.mu);
        vk_eng_pipe* P = &s_epipe[pi];
        /* APH_PIPELINE_TEST_DELAY_MS: every background job takes this much longer (a slow
         * driver's cold cache, for tests). */
        { static int dl = -1; if (dl < 0) { const char* e = getenv("APH_PIPELINE_TEST_DELAY_MS"); dl = e ? atoi(e) : 0; }
          if (dl > 0) SDL_Delay((Uint32)dl); }
        if (t == VK_AP_TRANSLATE) {
            vk_ap_translate(P, spv);
            SDL_AtomicAdd(&s_ap.active, -1);
            continue;
        }
        vk_vdesc d;
        vk_vdesc_from(&d, P, k_vk_topo[t]);
        const unsigned long long t0 = ps3_qpc_us();
        VkPipeline out = VK_NULL_HANDLE;
        if (vk_vdesc_build(&d, P->vs, P->fs, rp, &out, 0, s_ap.caches[wi]) != VK_SUCCESS) out = VK_NULL_HANDLE;
        P->build_ms[t] = (u32)((ps3_qpc_us() - t0) / 1000u);
        P->ready[t] = out;
        SDL_MemoryBarrierRelease();
        SDL_AtomicSet(&P->pend[t], 2);
        SDL_AtomicAdd(&s_ap.active, -1);
    }
    free(spv);
    return 0;
}

/* APH_ASYNC_PIPELINES=wait: new pipelines compile on the background
 * builder and the draw that needs one waits for it -- no draw is skipped, so
 * no pass is left incomplete -- while the window thread keeps pumping events
 * (vk_keep_responsive). =1 (the default): skip the draw until it is ready;
 * =0: compile on the render thread. */
static int vk_ap_mode(void)
{
    static int m = -1;
    if (m < 0) { const char* e = getenv("APH_ASYNC_PIPELINES");
                 m = (e && *e == '0') ? 0 : (e && !strcmp(e, "wait")) ? 2 : 1; }
    return m;
}

/* A draw whose pipeline is not ready is left out: in async mode, and in wait mode while the title
 * screen is held for the up-front compile. That frame carries the progress bar, which a waiting
 * draw or a build on the render thread would freeze. */
static int vk_ap_skips(void)
{
    return vk_ap_mode() == 1 || (vk_ap_mode() == 2 && phl_prewarm_input_held());
}

/* Queue a background build (render thread). 0 when it cannot. */
static int vk_ap_queue(u32 pipe_index, u32 t, VkRenderPass rp)
{
    if (s_ap.off) return 0;
    if (!s_ap.th) {
        if (!vk_ap_mode()) { s_ap.off = 1; return 0; }
        s_ap.mu = SDL_CreateMutex(); s_ap.cv = SDL_CreateCond();
        /* Several builders, so one slow compile (up to 0.4 s on
         * MoltenVK) does not hold every new variant queued behind it. Each
         * has its own pipeline cache: a driver locks a cache for a whole
         * compile, which would put them back in single file. */
        const char* e = getenv("APH_ASYNC_PIPELINE_THREADS");
        u32 nth = e && atoi(e) > 0 ? (u32)atoi(e) : 2u;
        if (nth > VK_AP_MAX_THREADS) nth = VK_AP_MAX_THREADS;
        VkPipelineCacheCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
        /* With no cache file (macOS) nothing is ever read back from these, and
         * each held every pipeline its builder made for the whole run: none. */
        const int keep_caches = vk_pcache_file_on();
        while (s_ap.nth < nth && (!keep_caches ||
               pvkCreatePipelineCache(s_vk.device, &ci, NULL, &s_ap.caches[s_ap.nth]) == VK_SUCCESS))
            s_ap.nth++;
        if (s_ap.mu && s_ap.cv && s_ap.nth) {
            s_ap.th = SDL_CreateThread(vk_ap_thread, "pipeline-build", (void*)(uintptr_t)0);
            for (u32 i = 1; s_ap.th && i < s_ap.nth; i++)
                s_ap.more[i] = SDL_CreateThread(vk_ap_thread, "pipeline-build", (void*)(uintptr_t)i);
        }
        if (!s_ap.th) { s_ap.off = 1; return 0; }
    }
    SDL_LockMutex(s_ap.mu);
    const int ok = s_ap.tail - s_ap.head < VK_AP_QUEUE;
    if (ok) {
              /* Published before the builder can see the entry: set after the
               * signal, a fast build's 2 was overwritten with 1 and the variant
               * stayed "still compiling" for good (public PR #39). */
              vk_eng_pipe* P = &s_epipe[pipe_index];
              if (t == VK_AP_TRANSLATE) SDL_AtomicSet(&P->mods, 1);
              else { P->skipped[t] = 1; P->build_ms[t] = 0; SDL_AtomicSet(&P->pend[t], 1); }
              SDL_AtomicAdd(&s_ap.active, 1);
              s_ap.q[s_ap.tail % VK_AP_QUEUE].pipe = pipe_index; s_ap.q[s_ap.tail % VK_AP_QUEUE].topo = t;
              s_ap.q[s_ap.tail % VK_AP_QUEUE].rp = rp; s_ap.tail++; SDL_CondSignal(s_ap.cv); }
    SDL_UnlockMutex(s_ap.mu);
    return ok;
}

/* vk_eng2_shutdown: the builder finishes the pipeline it is on and stops. */
static void vk_ap_stop(void)
{
    if (!s_ap.th) return;
    SDL_LockMutex(s_ap.mu); s_ap.stop = 1; SDL_CondBroadcast(s_ap.cv); SDL_UnlockMutex(s_ap.mu);
    SDL_WaitThread(s_ap.th, NULL);
    for (u32 i = 1; i < VK_AP_MAX_THREADS; i++)
        if (s_ap.more[i]) { SDL_WaitThread(s_ap.more[i], NULL); s_ap.more[i] = NULL; }
    s_ap.th = NULL; s_ap.off = 1;
}

/* Every new variant goes to the builders, even one the pipeline cache has:
 * MoltenVK compiles the Metal library for a cache hit too (20 ms to 1.6 s on
 * the render thread), and no pipeline creation stays on the render thread on
 * any platform. APH_ASYNC_PIPELINES_ALL=0 keeps the cache check there. */
static int vk_ap_all(void)
{
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("APH_ASYNC_PIPELINES_ALL");
        on = !(e && *e == '0');
    }
    return on;
}

/* The render thread, when P's translation state left "translating": 2 is
 * finished here (its program-list record), 3 is left as it is. */
static void vk_prog_commit(vk_eng_pipe* P);
static int vk_eng_mods_ready(vk_eng_pipe* P)
{
    const int m = SDL_AtomicGet(&P->mods);
    if (m == 0) return 1;
    if (m != 2) return 0;
    SDL_MemoryBarrierAcquire();
    free(P->text[0]); free(P->text[1]); P->text[0] = P->text[1] = NULL;
    vk_prog_commit(P);
    SDL_AtomicSet(&P->mods, 0);
    s_ap.translated++;
    if (s_ap.translate_logged < 40 || (s_ap.translated & 63u) == 0) { s_ap.translate_logged++;
        VK_LOG("new programs translated in the background in %u ms (%u so far)\n", P->mods_ms, s_ap.translated); }
    return 1;
}

/* Draws skipped this frame for a pipeline not ready yet (not a specialisation's, which falls back
 * to its parent's pipeline), and which frames the window shows meanwhile: crates/runtime's
 * rsx::frame_hold decides, field for field its FrameHold. */
typedef struct { u32 held, shown, wait; } rsx_frame_hold_state;
extern int rsx_frame_hold(rsx_frame_hold_state* s, u32 skipped, u32 limit);
static struct { rsx_frame_hold_state st; u32 skips, held_total, incomplete, wait_skips, run; unsigned long long shown_us; } s_skip;

/* A draw left out of this frame. */
static VkPipeline vk_eng_left_out(void)
{
    if (!s_tm_nowait) s_skip.skips++;
    return VK_NULL_HANDLE;
}
static VkPipeline vk_eng_skip(vk_eng_pipe* P, u32 topo_idx)
{
    P->skipped[topo_idx]++;
    return vk_eng_left_out();
}

/* A draw waits for its pipeline: always but in async mode, and there once frames have been
 * held for the limit. Never for a specialisation, nor when draws are left out (vk_ap_skips). */
static int vk_ap_waits(void)
{
    return !s_tm_nowait && (!vk_ap_skips() || s_skip.st.wait);
}

/* APH_HOLD_INCOMPLETE_FRAMES (default 30, 0 off): how many presents in a row keep the last
 * complete frame up instead of one with draws left out, before draws wait for their pipelines. */
static u32 vk_hold_limit(void)
{
    static int n = -1;
    if (n < 0) { const char* e = getenv("APH_HOLD_INCOMPLETE_FRAMES"); n = e ? atoi(e) : 30; if (n < 0) n = 0; }
    return (u32)n;
}

/* At each present: 1 to keep the last complete frame on screen. Resets the frame's count. */
static int vk_frame_hold(void)
{
    const u32 n = s_skip.skips;
    s_skip.skips = 0;
    const int hold = rsx_frame_hold(&s_skip.st, n, vk_hold_limit());
    /* How long the picture stood still, once a new one goes up: the hold and the wait after it. */
    if (hold) s_skip.run++;
    else {
        const unsigned long long now = ps3_qpc_us();
        if (s_skip.run) VK_LOG("picture held for %u frames, %.1f ms since the last one\n", s_skip.run, (now - s_skip.shown_us) / 1e3);
        s_skip.run = 0;
        s_skip.shown_us = now;
    }
    if (!n) return hold;
    if (vk_ap_mode() == 2 && s_skip.wait_skips++ < 20)   /* wait mode leaves nothing out: say so if it ever does */
        VK_LOG("wait mode: %u draws skipped this frame\n", n);
    u32* const count = hold ? &s_skip.held_total : &s_skip.incomplete;
    if (++*count <= 20 || (*count & 63u) == 0)
        VK_LOG("frame %s: %u draws skipped for pipelines still building (%u so far)\n",
               hold ? "held" : "shown incomplete", n, *count);
    return hold;
}

static VkPipeline vk_eng_variant_make(vk_eng_pipe* P, u32 topo_idx);
static VkPipeline vk_eng_variant(vk_eng_pipe* P, u32 topo_idx)
{
    if (P->variant[topo_idx]) return P->variant[topo_idx];
    SDL_AtomicAdd(&s_pw_urgent, 1);
    const VkPipeline v = vk_eng_variant_make(P, topo_idx);
    SDL_AtomicAdd(&s_pw_urgent, -1);
    return v;
}
static VkPipeline vk_eng_variant_make(vk_eng_pipe* P, u32 topo_idx)
{
    if (P->variant[topo_idx]) return P->variant[topo_idx];
    if (vk_ap_waits())   /* wait: translating is waited for too */
        while (SDL_AtomicGet(&P->mods) == 1) { vk_keep_responsive(); SDL_Delay(1); }
    if (!vk_eng_mods_ready(P)) { return vk_eng_skip(P, topo_idx); }   /* programs still translating */
    if (vk_ap_waits())
        while (SDL_AtomicGet(&P->pend[topo_idx]) == 1) { vk_keep_responsive(); SDL_Delay(1); }   /* never skipped */
    const int pend = SDL_AtomicGet(&P->pend[topo_idx]);
    if (pend == 1) { return vk_eng_skip(P, topo_idx); }   /* still compiling */
    if (pend == 2) {                                                    /* the builder is done */
        SDL_MemoryBarrierAcquire();
        P->variant[topo_idx] = P->ready[topo_idx]; P->ready[topo_idx] = VK_NULL_HANDLE;
        SDL_AtomicSet(&P->pend[topo_idx], 0);
        s_ap.built++;
        if (P->variant[topo_idx]) {
            vk_vdesc d; vk_vdesc_from(&d, P, k_vk_topo[topo_idx]);
            vk_plist_add(&d);
            s_g.pcache_dirty++;
        } else VK_LOG("engine: vkCreateGraphicsPipelines failed (background)\n");
        if (s_ap.logged < 40 || (s_ap.built & 63u) == 0) { s_ap.logged++;
            VK_LOG("new pipeline compiled in the background in %u ms, %u draws skipped meanwhile (%u so far)\n",
                   P->build_ms[topo_idx], P->skipped[topo_idx], s_ap.built); }
        return P->variant[topo_idx];
    }
    VkRenderPass rp = vk_eng_render_pass(P->rt_count, P->rt_fi);
    if (!rp || P->nslots > VK_GUEST_ATTRS) return VK_NULL_HANDLE;
    vk_vdesc d;
    vk_vdesc_from(&d, P, k_vk_topo[topo_idx]);
    const unsigned long long _t0 = ps3_qpc_us();
    /* Listed: the pre-warm's (keep mode), waited for while a worker builds it. */
    vk_pwk* kw = s_pw_keep ? vk_pwk_find(vk_vdesc_key(&d)) : NULL;
    if (kw && !SDL_AtomicCAS(&kw->st, 0, 4)) {
        int st = SDL_AtomicGet(&kw->st);
        /* Skipping draws, a worker's build is not waited for either
         * (that wait was the menu's 0.5 s freeze while the pre-warm ran). */
        if (st == 1 && !vk_ap_waits()) { return vk_eng_skip(P, topo_idx); }
        while ((st = SDL_AtomicGet(&kw->st)) == 1) { vk_keep_responsive(); SDL_Delay(1); }
        if (st == 2 && SDL_AtomicCAS(&kw->st, 2, 4)) {
            SDL_MemoryBarrierAcquire();
            P->variant[topo_idx] = kw->pipe; kw->pipe = VK_NULL_HANDLE;
            s_pw_taken++;
            return P->variant[topo_idx];
        }
    }
    /* Built ahead from the shipped shader keys (vk_skeys_start); waited for like the pre-warm's. */
    {
        u64 kp = 0;
        int ks;
        while ((ks = rsx_skeys_take(vk_vdesc_key(&d), &kp)) == 2) {
            if (!vk_ap_waits()) { return vk_eng_skip(P, topo_idx); }
            vk_keep_responsive(); SDL_Delay(1);
        }
        if (ks == 1 && kp) {
            P->variant[topo_idx] = vk_skeys_pipe(kp);
            vk_plist_add(&d);
            s_g.pcache_dirty++;
            return P->variant[topo_idx];
        }
    }
    if (s_tm_nowait && vk_ap_mode() != 0) {   /* a specialisation: built in the background, or not now */
        if (SDL_AtomicGet(&s_ap.active) == 0) vk_ap_queue((u32)(P - s_epipe), topo_idx, rp);   /* idle only */
        return VK_NULL_HANDLE;
    }
    vk_keep_responsive();
    /* While the builder compiles, the render thread makes no pipeline at all:
     * the driver runs one creation at a time, and even the quick cache check
     * below waited out a whole background compile (second test: a 166 ms
     * stall behind a 164 ms compile). The new one joins the queue; a cached
     * one is made there within a frame or two. */
    if (vk_ap_skips() && vk_ap_all() && vk_ap_queue((u32)(P - s_epipe), topo_idx, rp))
        return vk_ap_waits() ? vk_eng_variant(P, topo_idx) : vk_eng_left_out();   /* Apple: never on this thread */
    /* The queue is full: the draw is skipped and tries again, rather than building
     * on the render thread. Only with no builders at all does it build here. */
    if (vk_ap_skips() && vk_ap_all() && !s_ap.off && !vk_ap_waits()) { return vk_eng_skip(P, topo_idx); }
    if (s_vk_pcc && s_ap.th && SDL_AtomicGet(&s_ap.active) > 0 && vk_ap_queue((u32)(P - s_epipe), topo_idx, rp)) {
        return vk_ap_waits() ? vk_eng_variant(P, topo_idx) : vk_eng_left_out();
    }
    if (s_vk_pcc && !s_ap.off) {
        /* In the pipeline cache: made now. Not: compiled in the background. */
        const VkResult rc = vk_vdesc_build(&d, P->vs, P->fs, rp, &P->variant[topo_idx],
                                           VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_EXT, s_g.pcache);
        if (rc == VK_SUCCESS && P->variant[topo_idx]) {
            s_vkt_var++; s_vkt_var_us += ps3_qpc_us() - _t0;
            vk_plist_add(&d);
            return P->variant[topo_idx];
        }
        P->variant[topo_idx] = VK_NULL_HANDLE;
        if (rc == VK_PIPELINE_COMPILE_REQUIRED_EXT && vk_ap_queue((u32)(P - s_epipe), topo_idx, rp)) {
            return vk_ap_waits() ? vk_eng_variant(P, topo_idx) : vk_eng_left_out();
        }
    }
    const VkResult r = vk_vdesc_build(&d, P->vs, P->fs, rp, &P->variant[topo_idx], 0, s_g.pcache);
    s_vkt_var++; s_vkt_var_us += ps3_qpc_us() - _t0;
    { static int on = -1; if (on < 0) { const char* e = getenv("APH_LOAD_STATS"); on = e && *e == '1'; }
      const unsigned long long us = ps3_qpc_us() - _t0;
      if (on && us >= 20000) VK_LOG("[pipe-slow] render-thread pipeline build %.1f ms\n", us / 1e3); }
    s_g.pcache_dirty++;
    if (r != VK_SUCCESS) {
        VK_LOG("engine: vkCreateGraphicsPipelines failed\n");
        P->variant[topo_idx] = VK_NULL_HANDLE;
    } else {
        vk_plist_add(&d);
    }
    return P->variant[topo_idx];
}

static void vk_eng_bind_pipeline(void* user, u32 pipeline) { (void)user; s_e2.pipeline = pipeline; }

static void vk_eng2_shutdown(void* user)
{
    vk_ap_stop();
    for (u32 i = 1; i <= VK_ENG_MAX_PIPE; i++) vk_eng_pipeline_release(user, i);
    vk_eng_drop_framebuffers();
    for (u32 fi = 0; fi < 2; fi++)
        for (u32 n = 0; n <= RSX_BE_MAX_COLOR_TARGETS; n++)
            if (s_e2.rp[fi][n]) pvkDestroyRenderPass(s_vk.device, s_e2.rp[fi][n], NULL);
    for (u32 fi = 0; fi < 2; fi++)
        if (s_e2.rp_zonly[fi]) pvkDestroyRenderPass(s_vk.device, s_e2.rp_zonly[fi], NULL);
    for (u32 k = 0; k < sizeof s_rp_clr / sizeof s_rp_clr[0][0][0][0]; k++) {
        VkRenderPass* p = &s_rp_clr[0][0][0][0] + k;
        if (*p) { pvkDestroyRenderPass(s_vk.device, *p, NULL); *p = VK_NULL_HANDLE; }
    }
    vk_destroy_image(&s_e2.scratch_depth);
    vk_destroy_image(&s_e2.zfree_depth);
    vk_destroy_buffer(&s_e2.indices);
    memset(&s_e2, 0, sizeof s_e2);
    for (u32 i = 0; i < s_esamp_count; i++) pvkDestroySampler(s_vk.device, s_esamp[i].s, NULL);
    s_esamp_count = 0;
    memset(s_esamp_hash, 0, sizeof s_esamp_hash);
}

/* Constants go straight into the shared UBO: vertex at 0, pixel at ps_off.
 * Every operation is waited on, so overwriting per draw is safe. */
static void vk_eng_bind_vs_constants(void* user, const void* data, u32 bytes)
{
    (void)user;
    if (!s_g.on || !data) { s_e2.vs_bytes = 0; return; }
    const u32 cap = (u32)s_g.ps_off;
    if (bytes > cap) { bytes = cap; if (!(s_e2.warned & 2u)) { VK_LOG("engine: VS constants truncated\n"); s_e2.warned |= 2u; } }
    if (s_bt.ready) {
        s_e2.vs_src = (const u8*)data;
    } else memcpy(s_g.ubo.ptr, data, bytes);
    s_e2.vs_bytes = bytes;
    s_e2.vs_dirty = 1;
}
static void vk_eng_bind_ps_constants(void* user, const void* data, u32 bytes)
{
    (void)user;
    if (!s_g.on || !data) { s_e2.ps_bytes = 0; return; }
    const u32 cap = (u32)(s_g.ubo.size - s_g.ps_off);
    if (bytes > cap) { bytes = cap; if (!(s_e2.warned & 4u)) { VK_LOG("engine: PS constants truncated\n"); s_e2.warned |= 4u; } }
    if (s_bt.ready) {
        if (!s_e2.ps_shadow) s_e2.ps_shadow = (u8*)malloc(cap ? cap : 16);
        if (s_e2.ps_shadow) {
            /* Small: compare first, so an unchanged block keeps its copy. */
            if (bytes != s_e2.ps_bytes || memcmp(s_e2.ps_shadow, data, bytes)) {
                memcpy(s_e2.ps_shadow, data, bytes);
                s_e2.ps_dirty = 1;
            }
        }
    } else memcpy((u8*)s_g.ubo.ptr + s_g.ps_off, data, bytes);
    s_e2.ps_bytes = bytes;
}
static void vk_eng_bind_textures(void* user, const u32* textures,
                                 const rsx_be_sampler_desc* samplers, u32 mask)
{
    (void)user;
    if (mask != s_e2.tex_mask) s_e2.tex_dirty = 1;
    for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++) {
        const int on = (mask >> u) & 1u;
        const u32 t = on ? textures[u] : 0;
        if (t && t < VK_ENG_MAX_OBJ && s_eobj[t].lazy) (void)vk_eng_color_back(&s_eobj[t]);
        if (t != s_e2.tex[u]) { s_e2.tex[u] = t; s_e2.tex_dirty = 1; }
        if (on && samplers && memcmp(&s_e2.samp[u], &samplers[u], sizeof samplers[u])) {
            s_e2.samp[u] = samplers[u]; s_e2.tex_dirty = 1;
        }
    }
    s_e2.tex_mask = mask;
}
static void vk_eng_bind_vertex_textures(void* user, const u32* textures,
                                        const rsx_be_sampler_desc* samplers, u32 mask)
{
    (void)user; (void)textures; (void)samplers;
    if (mask && !(s_e2.warned & 8u)) { VK_LOG("engine: vertex textures not supported yet\n"); s_e2.warned |= 8u; }
}
static void vk_eng_set_viewport(void* user, float x, float y, float w, float h)
{
    (void)user;
    s_e2.vp[0] = x; s_e2.vp[1] = y; s_e2.vp[2] = w; s_e2.vp[3] = h; s_e2.have_vp = 1;
}
static void vk_eng_set_scissor(void* user, u32 x, u32 y, u32 w, u32 h)
{
    (void)user;
    s_e2.sc[0] = x; s_e2.sc[1] = y; s_e2.sc[2] = w; s_e2.sc[3] = h; s_e2.have_sc = 1;
}
static void vk_eng_set_stencil_ref(void* user, u32 ref) { (void)user; s_e2.stencil_ref = ref; }
static void vk_eng_set_blend_color(void* user, const float* rgba) { (void)user; memcpy(s_e2.blend_c, rgba, sizeof s_e2.blend_c); }
static void vk_eng_set_depth_bias(void* user, float units, float factor)
{
    (void)user; s_e2.dbias_units = units; s_e2.dbias_factor = factor;
}

static VkFramebuffer vk_eng_framebuffer(VkRenderPass rp, const u32* rt, u32 n, VkImageView dview,
                                        u32 dkey, u32 w, u32 h)
{
    u32 key[RSX_BE_MAX_COLOR_TARGETS + 1] = { 0 };
    for (u32 i = 0; i < n; i++) key[i] = rt[i];
    key[RSX_BE_MAX_COLOR_TARGETS] = dkey;
    for (u32 i = 0; i < s_e2.fb_count; i++)
        if (!memcmp(s_e2.fb[i].key, key, sizeof key)) return s_e2.fb[i].fb;
    if (s_e2.fb_count >= VK_ENG_FB_CACHE) vk_eng_drop_framebuffers();
    VkImageView views[RSX_BE_MAX_COLOR_TARGETS + 1];
    for (u32 i = 0; i < n; i++) views[i] = s_eobj[rt[i]].im.view;
    views[n] = dview;
    VkFramebufferCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                                    .renderPass = rp, .attachmentCount = n + 1, .pAttachments = views,
                                    .width = w, .height = h, .layers = 1 };
    VkFramebuffer fb = VK_NULL_HANDLE;
    if ((s_vkc[2]++, pvkCreateFramebuffer(s_vk.device, &fci, NULL, &fb)) != VK_SUCCESS) return VK_NULL_HANDLE;
    memcpy(s_e2.fb[s_e2.fb_count].key, key, sizeof key);
    s_e2.fb[s_e2.fb_count++].fb = fb;
    return fb;
}

/* The depth image `im` (made at *cw x *ch) at least w x h: grown in both
 * directions, so targets wide and tall in turn settle, framebuffers dropped.
 * 1: made anew, the command buffer open with it in GENERAL; 0: as it was; -1:
 * failed, no image (and no view left at the old size's record). */
static int vk_eng_grow_depth(vk_image* im, u32* cw, u32* ch, u32 w, u32 h, VkImageUsageFlags usage)
{
    if (im->view && *cw >= w && *ch >= h) return 0;
    if (im->view) { if (w < *cw) w = *cw; if (h < *ch) h = *ch; }
    vk_eng_drop_framebuffers();
    vk_destroy_image(im);
    s_img_transient = (usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0;
    const int bad = vk_create_image(im, s_vk.eng_depth_format, w, h, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | usage,
                                    s_vk.eng_depth_aspect);
    s_img_transient = 0;
    if (bad || vk_begin()) { vk_destroy_image(im); return -1; }
    vk_barrier_image(im->img, s_vk.eng_depth_aspect, VK_IMAGE_LAYOUT_UNDEFINED);
    *cw = w; *ch = h;
    return 1;
}

/* Depth when the draw names no zeta: one scratch image, grown as needed and
 * cleared to the far plane when (re)created. Key 0xFFFFFFFF in the cache. */
static VkImageView vk_eng_scratch_depth(u32 w, u32 h)
{
    vk_image* im = &s_e2.scratch_depth;
    const int made = vk_eng_grow_depth(im, &s_e2.scratch_w, &s_e2.scratch_h, w, h, VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    if (made > 0) {
        VkClearDepthStencilValue far_plane = { 1.0f, 0 };
        VkImageSubresourceRange r = { s_vk.eng_depth_aspect, 0, 1, 0, 1 };
        pvkCmdClearDepthStencilImage(s_vk.cmd, im->img, VK_IMAGE_LAYOUT_GENERAL, &far_plane, 1, &r);
        if (vk_submit_and_wait()) { vk_destroy_image(im); return VK_NULL_HANDLE; }
    }
    return made < 0 ? VK_NULL_HANDLE : im->view;
}

/* Depth for the passes of draws that test neither depth nor stencil (RSX_ZFREE): its
 * own image, apart from the scratch depth above whose contents carry from pass to
 * pass, cleared as each such pass begins and never stored (a transient attachment).
 * Key 0xFFFFFFFE. */
static VkImageView vk_eng_zfree_depth(u32 w, u32 h)
{
    vk_image* im = &s_e2.zfree_depth;
    const int made = vk_eng_grow_depth(im, &s_e2.zfree_w, &s_e2.zfree_h, w, h, VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT);
    if (made > 0 && vk_defer()) { vk_destroy_image(im); return VK_NULL_HANDLE; }
    return made < 0 ? VK_NULL_HANDLE : im->view;
}

/* The colour image a depth-only pass into a shadow map draws with: the pass
 * writes no colour, but every render pass here has a colour attachment, and
 * the pass's own colour target is at the scene's scale, not the map's. One per
 * colour format, grown to the largest map; made like a colour target, so the
 * recycle bin can hand its image to one. */
extern int rsx_zonly_scene_on(void);   /* Rust: RSX_ENG_ZONLY_SCENE (vk_eng_draw) */
static u32 vk_eng_zonly_color(u32 fi, VkFormat fmt, u32 w, u32 h)
{
    vk_eng_obj* o = vk_eng_get(s_e2.zrt[fi], VK_ENG_COLOR);
    if (o && o->fmt == fmt && o->w >= w && o->h >= h) return s_e2.zrt[fi];
    if (o) {
        if (o->w > w) w = o->w;
        if (o->h > h) h = o->h;
        vk_eng_release(NULL, s_e2.zrt[fi]);
    }
    s_e2.zrt[fi] = 0;
    const u32 hd = vk_eng_alloc();
    if (!hd) return 0;
    o = &s_eobj[hd];
    if (!vk_rbin_take(VK_ENG_COLOR, fmt, w, h, &o->im) &&
        vk_create_image(&o->im, fmt, w, h,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT)) {
        vk_destroy_image(&o->im); memset(o, 0, sizeof *o); return 0;
    }
    o->kind = VK_ENG_COLOR; o->fmt = fmt; o->bpp = fmt == VK_FORMAT_R16G16B16A16_SFLOAT ? 8u : 4u;
    o->w = o->lw = w; o->h = o->lh = h;
    if (vk_begin()) { vk_eng_release(NULL, hd); return 0; }
    vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
    s_e2.zrt[fi] = hd;
    return hd;
}

/* A shadow-scale depth target that a pass also draws colour into (or reads
 * WPOS in, or binds with several colour targets) cannot be drawn at its own
 * scale: it goes back to the scene's for good, its depth stretched down onto
 * a new image. Its stencil restarts at 0 (the shadow passes leave it alone). */
static int vk_eng_depth_demote(u32 handle, u32 why_mask, u32 why_n, u32 why_wpos)
{
    vk_eng_obj* z = vk_eng_get(handle, VK_ENG_DEPTH);
    if (!z || !(z->sc > 0.0f)) return 0;
    const u32 pw = vk_rsx(z->lw), ph = vk_rsy(z->lh);
    vk_eng_obj nd = *z;
    memset(&nd.im, 0, sizeof nd.im);
    if (!vk_rbin_take(VK_ENG_DEPTH, z->fmt, pw, ph, &nd.im) &&
        vk_create_image(&nd.im, z->fmt, pw, ph,
                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | (vk_zdirect_on() ? VK_IMAGE_USAGE_SAMPLED_BIT : 0) |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                        s_vk.eng_depth_aspect)) {
        vk_destroy_image(&nd.im); return -1;
    }
    nd.w = pw; nd.h = ph; nd.sc = 0.0f;
    vk_st_read(z);
    if (vk_begin()) { vk_destroy_image(&nd.im); return -1; }
    vk_barrier_image(nd.im.img, s_vk.eng_depth_aspect, VK_IMAGE_LAYOUT_UNDEFINED);
    { const VkClearDepthStencilValue far_plane = { 1.0f, 0 };
      const VkImageSubresourceRange r = { s_vk.eng_depth_aspect, 0, 1, 0, 1 };
      pvkCmdClearDepthStencilImage(s_vk.cmd, nd.im.img, VK_IMAGE_LAYOUT_GENERAL, &far_plane, 1, &r); }
    vk_full_barrier();
    int ok;
    if (vk_eng_depth_blit_ok()) {
        vk_barrier_image(z->im.img, s_vk.eng_depth_aspect, VK_IMAGE_LAYOUT_GENERAL);
        const VkImageBlit b = {
            .srcSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 },
            .srcOffsets = { { 0, 0, 0 }, { (int32_t)z->w, (int32_t)z->h, 1 } },
            .dstSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 },
            .dstOffsets = { { 0, 0, 0 }, { (int32_t)pw, (int32_t)ph, 1 } } };
        pvkCmdBlitImage(s_vk.cmd, z->im.img, VK_IMAGE_LAYOUT_GENERAL, nd.im.img, VK_IMAGE_LAYOUT_GENERAL,
                        1, &b, VK_FILTER_NEAREST);
        ok = !vk_defer();
    } else {
        ok = vk_eng_blit_depth_staged(z, 0, 0, z->w, z->h, &nd, 0, 0, pw, ph);
    }
    if (!ok) { vk_destroy_image(&nd.im); return -1; }
    vk_eng_drop_framebuffers_using(handle);
    if (!vk_rbin_park(VK_ENG_DEPTH, z->fmt, z->w, z->h, 8u, &z->im)) vk_destroy_image(&z->im);
    if (s_zhi_demoted++ < 8)
        VK_LOG("engine: shadow-scale depth %ux%u (x%.2f) back to the scene's scale: drawn with colour mask %08X, %u targets%s%c",
               z->lw, z->lh, (double)z->sc, why_mask, why_n, why_wpos ? ", WPOS read" : "", 10);
    z->im = nd.im; z->w = pw; z->h = ph; z->sc = 0.0f;
    /* Its in-place view, remade now on the new image under the same handle: the engine
     * keeps binding a snapshot it holds until the depth is written again, and a demoting
     * draw need not write depth. */
    if (z->zalias && !vk_eng_zalias(handle)) vk_eng_release(NULL, z->zalias);   /* none: it must not outlive the image */
    vk_dirty(z, 0, 0);
    return 0;
}

static int vk_eng_ensure_indices(VkDeviceSize bytes)
{
    if (s_e2.indices.buf && s_e2.indices.size >= bytes) return 0;
    VkDeviceSize size = s_e2.indices.size ? s_e2.indices.size : 64 * 1024;
    while (size < bytes) size *= 2;
    vk_destroy_buffer(&s_e2.indices);
    if (vk_create_host_buffer(&s_e2.indices, size, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)) return -1;
    return s_e2.indices.coherent ? 0 : -1;
}

/* rsx_be_sampler_desc is the registers decoded the D3D12 way; the wrap codes
 * stay the guest's 1..8, which vk_gcm_wrap already translates. */
static VkSampler vk_eng_sampler(const rsx_be_sampler_desc* d)
{
    u32 lo, hi;
    memcpy(&lo, &d->min_lod, 4); memcpy(&hi, &d->max_lod, 4);
    const u64 key = (u64)d->min_linear | ((u64)d->mag_linear << 1) | ((u64)d->mip_linear << 2)
                  | ((u64)d->mip_present << 3) | ((u64)(d->wrap_s & 0xF) << 4)
                  | ((u64)(d->wrap_t & 0xF) << 8) | ((u64)(d->wrap_r & 0xF) << 12)
                  | ((u64)(lo >> 16) << 16) | ((u64)(hi >> 16) << 32);
    /* The unit's border colour, when core Vulkan has it: a shadow map read
     * past its edge must see the colour the title set there (A Crack in
     * Time: white, the far plane). Transparent black made every lookup
     * outside Ratchet's shadow map a shadow -- a solid slab. Any other colour
     * (bc 3) cannot be had without VK_EXT_custom_border_color: the texture's
     * own edge stands in for it. Snapping it to white tinted the edges of
     * every Bink movie magenta -- their colour planes' border is a neutral
     * grey -- a 1-pixel frame round the picture, wider at higher resolutions
     * (owner, v83). ARGB in the register. */
    const u32 br = (d->border >> 16) & 0xFFu, bg = (d->border >> 8) & 0xFFu, bb = d->border & 0xFFu, ba = d->border >> 24;
    const int b_white = br >= 0xF0u && bg >= 0xF0u && bb >= 0xF0u, b_black = br <= 0x0Fu && bg <= 0x0Fu && bb <= 0x0Fu;
    const u32 bc = b_white ? 2u : b_black ? (ba >= 0x80u ? 1u : 0u) : 3u;   /* white whatever its alpha, as before */
    const VkBorderColor border = bc == 2u ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
                               : bc == 1u ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK
                                          : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    const u64 key2 = key ^ ((u64)bc << 48);
    u32 h = vk_esamp_slot(key2);
    for (; s_esamp_hash[h]; h = (h + 1u) & (VK_ENG_SAMP_HASH - 1u))
        if (s_esamp[s_esamp_hash[h] - 1u].key == key2) return s_esamp[s_esamp_hash[h] - 1u].s;
    if (s_esamp_count >= VK_ENG_SAMP_CACHE) {
        /* Full (never seen): start over -- the samplers are destroyed once
         * the batches that may use them are done, as for a filter change. */
        VK_LOG("sampler cache full (%u states): rebuilt%c", s_esamp_count, 10);
        for (u32 i = 0; i < s_esamp_count; i++)
            if (!vk_bt_push(6, (uint64_t)(uintptr_t)s_esamp[i].s, 0, 0))
                pvkDestroySampler(s_vk.device, s_esamp[i].s, NULL);
        s_esamp_count = 0;
        memset(s_esamp_hash, 0, sizeof s_esamp_hash);
        s_e2.tex_dirty = 1;
        h = vk_esamp_slot(key2);
    }
    float min_lod = d->min_lod, max_lod = d->mip_present ? d->max_lod : d->min_lod;
    if (max_lod < min_lod) max_lod = min_lod;
    /* Quality options apply to filtered, mipmapped textures only -- the
     * world's surfaces. Render targets, look-up tables and point-sampled data
     * are read exactly as the title asked. */
    const int mipped = d->min_linear && d->mip_present && max_lod > min_lod;
    VkSamplerCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = d->mag_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
        .minFilter = d->min_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
        .mipmapMode = (d->mip_linear || (mipped && s_vk.trilinear)) ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                                                                    : VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = vk_gcm_wrap_bc(d->wrap_s, bc), .addressModeV = vk_gcm_wrap_bc(d->wrap_t, bc),
        .addressModeW = vk_gcm_wrap_bc(d->wrap_r, bc),
        .anisotropyEnable = (mipped && s_vk.aniso > 1.0f) ? VK_TRUE : VK_FALSE,
        .maxAnisotropy = (mipped && s_vk.aniso > 1.0f) ? s_vk.aniso : 1.0f,
        .minLod = min_lod, .maxLod = max_lod,
        .borderColor = border };
    VkSampler smp;
    if ((s_vkc[3]++, pvkCreateSampler(s_vk.device, &sci, NULL, &smp)) != VK_SUCCESS) return s_vk.sampler;
    s_esamp[s_esamp_count].key = key2;
    s_esamp[s_esamp_count++].s = smp;
    s_esamp_hash[h] = (u16)s_esamp_count;
    { static u32 said = 32;   /* how many states the title uses: 64, 128, ... */
      if (s_esamp_count >= said * 2u) { said *= 2u; VK_LOG("sampler states: %u distinct%c", s_esamp_count, 10); } }
    return smp;
}

/* The view a bound engine handle samples through: an uploaded texture, a
 * colour target (bound directly when surface_view was not asked), or a view. */
static VkImageView vk_eng_sample_view(u32 handle)
{
    if (!handle || handle >= VK_ENG_MAX_OBJ) return VK_NULL_HANDLE;
    const vk_eng_obj* o = &s_eobj[handle];
    return (o->kind == VK_ENG_TEXTURE || o->kind == VK_ENG_COLOR || o->kind == VK_ENG_VIEW)
               ? o->im.view : VK_NULL_HANDLE;
}

static void vk_eng_write_descriptors_to(VkDescriptorSet set, const VkDescriptorBufferInfo bi[2]);
static void vk_eng_write_descriptors(void)
{
    VkDescriptorBufferInfo bi[2] = {
        { s_g.ubo.buf, 0, s_e2.vs_bytes ? s_e2.vs_bytes : 16u },
        { s_g.ubo.buf, s_g.ps_off, s_e2.ps_bytes ? s_e2.ps_bytes : 16u },
    };
    vk_eng_write_descriptors_to(s_g.set, bi);
}
static void vk_eng_write_descriptors_to(VkDescriptorSet set, const VkDescriptorBufferInfo bi[2])
{
    VkDescriptorImageInfo ii[RSX_MAX_TEXTURES], si[RSX_MAX_TEXTURES], ci[RSX_MAX_TEXTURES];
    for (u32 u = 0; u < RSX_MAX_TEXTURES; u++) {
        VkImageView v = ((s_e2.tex_mask >> u) & 1u) ? vk_eng_sample_view(s_e2.tex[u]) : VK_NULL_HANDLE;
        const int is_cube = v && s_eobj[s_e2.tex[u]].kind == VK_ENG_TEXTURE && s_eobj[s_e2.tex[u]].cube;
        const u32 nsamp0 = s_esamp_count;
        VkSampler smp = v ? vk_eng_sampler(&s_e2.samp[u]) : s_vk.sampler;
        { static int sl = -1; if (sl < 0) { const char* e = getenv("RSX_VK_SAMPLER_LOG"); sl = e && *e == '1'; }
          if (sl && s_esamp_count > nsamp0) {   /* a new sampler state: what it samples */
              const rsx_be_sampler_desc* d = &s_e2.samp[u]; const vk_eng_obj* o = &s_eobj[s_e2.tex[u]];
              VK_LOG("sampler state #%u: unit %u min %u mag %u mip %u/%u wrap %u,%u,%u lod %.2f-%.2f border %08X | %s %ux%u fmt %d rsx_fmt 0x%X%c",
                     s_esamp_count, u, d->min_linear, d->mag_linear, d->mip_present, d->mip_linear, d->wrap_s, d->wrap_t, d->wrap_r,
                     (double)d->min_lod, (double)d->max_lod, d->border,
                     o->kind == VK_ENG_TEXTURE ? "texture" : o->kind == VK_ENG_COLOR ? "target" : o->kind == VK_ENG_VIEW ? "view" : "other",
                     o->lw ? o->lw : o->w, o->lh ? o->lh : o->h, (int)o->fmt, o->rsx_fmt, 10); } }
        ii[u] = (VkDescriptorImageInfo){ VK_NULL_HANDLE, (v && !is_cube) ? v : s_vk.eng_unbound.view,
                                         VK_IMAGE_LAYOUT_GENERAL };
        ci[u] = (VkDescriptorImageInfo){ VK_NULL_HANDLE, is_cube ? v : s_vk.dummy_cube.view,
                                         VK_IMAGE_LAYOUT_GENERAL };
        si[u] = (VkDescriptorImageInfo){ smp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED };
    }
    /* The frame inputs (vk_fx_inputs), the dummy when none is bound. */
    const VkImageView fxd = vk_eng_sample_view(s_fx.depth), fxc = vk_eng_sample_view(s_fx.color);
    const VkImageView fxk = vk_eng_sample_view(s_fx.kept), fxh = vk_eng_sample_view(s_fx.hist);
    const VkImageView fxk2 = vk_eng_sample_view(s_fx.kept2);
    const VkDescriptorImageInfo fx[5] = {
        { VK_NULL_HANDLE, fxd ? fxd : s_vk.dummy.view, VK_IMAGE_LAYOUT_GENERAL },
        { VK_NULL_HANDLE, fxc ? fxc : s_vk.dummy.view, VK_IMAGE_LAYOUT_GENERAL },
        { VK_NULL_HANDLE, fxk ? fxk : s_vk.dummy.view, VK_IMAGE_LAYOUT_GENERAL },
        { VK_NULL_HANDLE, fxh ? fxh : s_vk.dummy.view, VK_IMAGE_LAYOUT_GENERAL },
        { VK_NULL_HANDLE, fxk2 ? fxk2 : s_vk.dummy.view, VK_IMAGE_LAYOUT_GENERAL } };
    const VkDescriptorBufferInfo fxl = { s_vk.fx_lights.buf, 0, VK_WHOLE_SIZE };
    const VkDescriptorBufferInfo vel = { s_vel.buf.buf ? s_vel.buf.buf : s_vk.fx_lights.buf, 0, VK_WHOLE_SIZE };
    /* The history store (VK_FX_HISTORY_OUT): its own image view, the identity one a storage
     * image needs. */
    const vk_eng_obj* ho = s_fx.hout ? vk_eng_get(s_fx.hout, VK_ENG_TEXTURE) : NULL;
    const VkDescriptorImageInfo hout = { VK_NULL_HANDLE, ho && ho->im.view ? ho->im.view : s_vk.hout_dummy.view,
                                         VK_IMAGE_LAYOUT_GENERAL };
    const vk_eng_obj* hg = s_fx.hgain ? vk_eng_get(s_fx.hgain, VK_ENG_TEXTURE) : NULL;
    const VkDescriptorImageInfo hgain = { VK_NULL_HANDLE, hg && hg->im.view ? hg->im.view : s_vk.hout_dummy.view,
                                          VK_IMAGE_LAYOUT_GENERAL };
    /* Unit 0's material maps (VK_MAT_BINDING). */
    VkDescriptorImageInfo mi[3];
    { const vk_eng_obj* t0 = (s_e2.tex_mask & 1u) ? vk_eng_get(s_e2.tex[0], VK_ENG_TEXTURE) : NULL;
      for (u32 i = 0; i < 3; i++) {
          const VkImageView v = t0 ? vk_eng_sample_view(t0->mat[i]) : VK_NULL_HANDLE;
          mi[i] = (VkDescriptorImageInfo){ VK_NULL_HANDLE, v ? v : s_vk.mat_none.view, VK_IMAGE_LAYOUT_GENERAL };
      } }
    VkWriteDescriptorSet w[17] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = RSX_SPIRV_VPCONST_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &bi[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = RSX_SPIRV_PSCONST_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &bi[1] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = RSX_SPIRV_TEXTURE_BINDING, .descriptorCount = RSX_MAX_TEXTURES,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = ii },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = RSX_SPIRV_SAMPLER_BINDING, .descriptorCount = RSX_MAX_TEXTURES,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER, .pImageInfo = si },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = VK_FX_DEPTH_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &fx[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = VK_FX_COLOR_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &fx[1] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = VK_FX_KEPT_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &fx[2] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = VK_FX_KEPT2_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &fx[4] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = VK_FX_LIGHT_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &fxl },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = VK_VEL_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &vel },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = VK_FX_HISTORY_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &fx[3] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = VK_FX_HISTORY_OUT_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &hout },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = VK_FX_HDR_GAIN_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &hgain },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = VK_MAT_BINDING + 0u, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &mi[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = VK_MAT_BINDING + 1u, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &mi[1] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = VK_MAT_BINDING + 2u, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &mi[2] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = VK_CUBE_BINDING, .descriptorCount = RSX_MAX_TEXTURES,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = ci },
    };
    pvkUpdateDescriptorSets(s_vk.device, 17, w, 0, NULL);   /* the cube array is last */
}

/* Viewport, scissor and stencil reference for the bound target size, at the
 * bound targets' scale (s_e2.fb_sc). */
static inline u32 vk_fbsx(u32 v)
{
    const float s = s_e2.fb_sc > 0.0f ? s_e2.fb_sc : s_rsx;
    return s == 1.0f ? v : (u32)((float)v * s + 0.5f);
}
static inline u32 vk_fbsy(u32 v)
{
    const float s = s_e2.fb_sc > 0.0f ? s_e2.fb_sc : s_rsy;
    return s == 1.0f ? v : (u32)((float)v * s + 0.5f);
}
static void vk_eng_set_dynamic(u32 w, u32 h)
{
    const float fs = s_e2.fb_sc > 0.0f ? s_e2.fb_sc : s_rsx;
    const float fsy = s_e2.fb_sc > 0.0f ? s_e2.fb_sc : s_rsy;
    VkViewport vp = { 0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f };
    if (s_e2.have_vp && s_e2.vp[2] > 0.0f && s_e2.vp[3] > 0.0f) {   /* guest units -> the image's */
        vp.x = s_e2.vp[0] * fs; vp.y = s_e2.vp[1] * fsy;
        vp.width = s_e2.vp[2] * fs; vp.height = s_e2.vp[3] * fsy;
    }
    vp.x += s_e2.jx; vp.y += s_e2.jy;
    VkRect2D sc = { { 0, 0 }, { w, h } };
    if (s_e2.have_sc) {                       /* clamped: Vulkan rejects negative or over-size */
        const u32 gx0 = vk_fbsx(s_e2.sc[0]), gy0 = vk_fbsy(s_e2.sc[1]);
        u32 x0 = gx0 < w ? gx0 : w, y0 = gy0 < h ? gy0 : h;
        u32 x1 = vk_fbsx(s_e2.sc[0] + s_e2.sc[2]), y1 = vk_fbsy(s_e2.sc[1] + s_e2.sc[3]);
        if (x1 > w) x1 = w;
        if (y1 > h) y1 = h;
        sc.offset.x = (int32_t)x0; sc.offset.y = (int32_t)y0;
        sc.extent.width = x1 > x0 ? x1 - x0 : 0; sc.extent.height = y1 > y0 ? y1 - y0 : 0;
    }
    pvkCmdSetViewport(s_vk.cmd, 0, 1, &vp);
    pvkCmdSetScissor(s_vk.cmd, 0, 1, &sc);
    pvkCmdSetStencilReference(s_vk.cmd, VK_STENCIL_FACE_FRONT_AND_BACK, s_e2.stencil_ref & 0xFFu);
    /* GL's polygon offset and Vulkan's depth bias are the same formula (units
     * times the format's resolvable step, plus factor times the slope). The
     * slope is per PIXEL, so at an internal resolution of N each pixel spans
     * 1/N of the depth the guest's did: the factor scales with it. */
    pvkCmdSetDepthBias(s_vk.cmd, s_e2.dbias_units, 0.0f, s_e2.dbias_factor * (fs > fsy ? fs : fsy));
}

/* Batched draw: per-draw data from the arena, a fresh descriptor set, and the
 * render pass kept open across consecutive draws into the same framebuffer. */
/* ---- persistent geometry (rsx_draw_backend.geom_*) ----------------------
 * One host-visible heap backed by 16 MB buffers allocated on demand. A block
 * never crosses a chunk boundary, so it lives in one VkBuffer. Uploads over
 * one chunk are refused and drawn through the per-draw copy path.
 *
 * Handle allocation, generation checking, last-drawn frame/epoch tracking,
 * LRU eviction (never evicting entries drawn in the current frame or still in
 * flight on the GPU), and level-change reset live in Rust (rsx::geo_heap).
 * Desktop raises the cap to 2 GB / 128k handles while Android keeps 1 GB / 64k. */
typedef struct GeoHeap GeoHeap;                                           /* rsx::geo_heap */
typedef struct { uint64_t off, ioff; uint32_t ibytes, slot; uint64_t block_bytes; } rsx_geo_blk;
typedef struct {
    uint32_t evicted_now, ready, has_inflight_candidates;
    uint64_t total_evictions, log_milestone;
} rsx_geo_evict_res;
typedef void (*rsx_geo_evict_cb)(void* ctx, uint32_t slot, uint64_t chunk);
GeoHeap* rsx_geo_heap_new(uint64_t chunk_bytes, uint64_t unit, uint64_t limit_bytes, uint32_t max_handles);
void     rsx_geo_heap_drop(GeoHeap* heap);
void     rsx_geo_heap_add_chunk(GeoHeap* heap, uint64_t index);
int      rsx_geo_heap_is_chunk_empty(const GeoHeap* heap, uint64_t index);
int      rsx_geo_heap_remove_chunk(GeoHeap* heap, uint64_t index);
uint64_t rsx_geo_heap_used_bytes(const GeoHeap* heap);
uint32_t rsx_geo_heap_live_count(const GeoHeap* heap);
int      rsx_geo_heap_can_grow_for(const GeoHeap* heap, uint64_t need);
uint32_t rsx_geo_heap_try_alloc(GeoHeap* heap, uint64_t need, uint64_t ioff_rel, uint32_t ibytes,
                                uint64_t align, uint64_t cur_frame, rsx_geo_blk* out);
int      rsx_geo_heap_lookup(const GeoHeap* heap, uint32_t handle, rsx_geo_blk* out);
int      rsx_geo_heap_touch(GeoHeap* heap, uint32_t handle, uint64_t cur_frame, uint64_t epoch, rsx_geo_blk* out);
int      rsx_geo_heap_evict_for(GeoHeap* heap, uint64_t need, uint64_t align, uint64_t cur_frame,
                                uint64_t min_active_epoch, rsx_geo_evict_cb on_evict, void* ctx,
                                rsx_geo_evict_res* out);
int      rsx_geo_heap_begin_release(GeoHeap* heap, uint32_t handle, uint64_t min_active_epoch,
                                    uint32_t* out_slot, uint64_t* out_chunk);
int      rsx_geo_heap_finish_release(GeoHeap* heap, uint32_t handle, uint64_t* out_chunk);
void     rsx_geo_heap_reset(GeoHeap* heap, int keep_chunk0);

#ifdef __ANDROID__
#define VK_GEO_HEAP       (1024ull << 20)
#define VK_GEO_MAX        65536u
#else
#define VK_GEO_HEAP       (2048ull << 20)
#define VK_GEO_MAX        131072u
#endif
#define VK_GEO_CHUNK_LOG2 24u           /* 16 MB */
#define VK_GEO_CHUNKS     (u32)(VK_GEO_HEAP >> VK_GEO_CHUNK_LOG2)
#define VK_GEO_SLOT_MASK  ((1u << 17) - 1u)
static vk_buffer  s_geo_chunk[VK_GEO_CHUNKS];
static u32        s_geo_nchunks, s_geo_maxchunks = VK_GEO_CHUNKS, s_geo_cfg_maxchunks = VK_GEO_CHUNKS;
static int        s_geo_state;              /* 0 untried, 1 on, -1 unavailable */
static GeoHeap*   s_geo_heap;
/* Lock-free liveness table read by vk_eng_geom_failed from the render thread:
 * slot -> live generation-tagged handle, or 0 when freed/evicted/reset. */
static u32        s_geo_live_gen[VK_GEO_MAX];

static int vk_geo_init(VkDeviceSize lim)
{
    s_geo_heap = rsx_geo_heap_new(1ull << VK_GEO_CHUNK_LOG2, 256u, lim, VK_GEO_MAX);
    if (!s_geo_heap) return -1;
    /* The limit is on bytes in use, apart from the chunks that back them, so
     * a limit under one chunk still holds (one chunk, partly usable). */
    s_geo_cfg_maxchunks = (u32)((lim + (1ull << VK_GEO_CHUNK_LOG2) - 1u) >> VK_GEO_CHUNK_LOG2);
    if (s_geo_cfg_maxchunks > VK_GEO_CHUNKS) s_geo_cfg_maxchunks = VK_GEO_CHUNKS;
    s_geo_maxchunks = s_geo_cfg_maxchunks;
    memset(s_geo_live_gen, 0, sizeof s_geo_live_gen);
    return 0;
}
/* Back an unused chunk slot with a host-coherent buffer and register it. */
static int vk_geo_grow(void)
{
    if (s_geo_nchunks >= s_geo_maxchunks) return -1;
    u32 ci = VK_GEO_CHUNKS;
    for (u32 i = 0; i < s_geo_maxchunks; i++)
        if (!s_geo_chunk[i].buf) { ci = i; break; }
    if (ci >= s_geo_maxchunks) return -1;
    vk_buffer* b = &s_geo_chunk[ci];
    int rc = vk_create_host_buffer(b, 1ull << VK_GEO_CHUNK_LOG2,
                                   VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    if (rc || !b->coherent) {
        vk_destroy_buffer(b);
        /* Transient VRAM pressure: flush parked targets and retired batches, retry once. */
        vk_rbin_flush();
        vk_bt_reclaim();
        rc = vk_create_host_buffer(b, 1ull << VK_GEO_CHUNK_LOG2,
                                   VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    }
    if (rc || !b->coherent) {
        vk_destroy_buffer(b);
        /* Cap until next level-change reset rather than retrying a failing driver alloc per upload. */
        s_geo_maxchunks = s_geo_nchunks;
        VK_LOG("engine: geometry heap stays at %u MB (no buffer for more)%c",
               s_geo_nchunks << (VK_GEO_CHUNK_LOG2 - 20u), 10);
        return -1;
    }
    rsx_geo_heap_add_chunk(s_geo_heap, ci);
    s_geo_nchunks++;
    return 0;
}

/* Return an empty chunk to the driver when another empty chunk is already warm. */
static void vk_geo_reclaim_empty_chunk(u64 ci)
{
    if (!s_geo_heap || ci >= VK_GEO_CHUNKS || !s_geo_chunk[ci].buf) return;
    if (!rsx_geo_heap_is_chunk_empty(s_geo_heap, ci)) return;
    for (u32 j = 0; j < VK_GEO_CHUNKS; j++) {
        if ((u64)j != ci && s_geo_chunk[j].buf && rsx_geo_heap_is_chunk_empty(s_geo_heap, j)) {
            if (rsx_geo_heap_remove_chunk(s_geo_heap, ci)) {
                vk_destroy_buffer(&s_geo_chunk[ci]);
                s_geo_nchunks--;
            }
            return;
        }
    }
}

static void vk_geo_on_evict(void* ctx, uint32_t slot, uint64_t chunk)
{
    if (slot && slot < VK_GEO_MAX)
        __atomic_store_n(&s_geo_live_gen[slot], 0u, __ATOMIC_RELEASE);
    if (ctx && chunk < VK_GEO_CHUNKS)
        ((u64*)ctx)[chunk >> 6] |= 1ull << (chunk & 63u);
}

static void vk_geo_log_evict(const rsx_geo_evict_res* ev)
{
    if (!ev->log_milestone) return;
    VK_LOG("engine: geometry heap evicted %llu blocks so far (%llu MB in use, %u chunks of %u MB)%c",
           (unsigned long long)ev->total_evictions,
           (unsigned long long)(rsx_geo_heap_used_bytes(s_geo_heap) >> 20),
           s_geo_nchunks, 1u << (VK_GEO_CHUNK_LOG2 - 20u), 10);
}

static void vk_geo_free_now(u32 h)
{
    if (!h || !s_geo_heap) return;
    uint64_t ci = 0;
    if (rsx_geo_heap_finish_release(s_geo_heap, h, &ci))
        vk_geo_reclaim_empty_chunk(ci);
}

static int vk_eng_geom_failed(void* user, u32 h)
{
    (void)user;
    if (!h) return 1;
    const u32 slot = h & VK_GEO_SLOT_MASK;
    if (!slot || slot >= VK_GEO_MAX) return 1;
    return __atomic_load_n(&s_geo_live_gen[slot], __ATOMIC_ACQUIRE) != h;
}

static void vk_eng_geom_reset(void* user)
{
    (void)user;
    if (!s_geo_heap) return;
    if (s_bt.recording) vk_bt_submit(1, VK_NULL_HANDLE, VK_NULL_HANDLE);
    vk_bt_reclaim();
    const u64 prev_used = rsx_geo_heap_used_bytes(s_geo_heap);
    const u32 prev_chunks = s_geo_nchunks;
    for (u32 i = 1; i < VK_GEO_MAX; i++)
        __atomic_store_n(&s_geo_live_gen[i], 0u, __ATOMIC_RELEASE);
    /* Compact by releasing every chunk above chunk 0 back to the driver, keeping
     * at most one contiguous 16 MB chunk warm with zero fragmentation. */
    if (!s_geo_chunk[0].buf) {
        for (u32 i = 1; i < VK_GEO_CHUNKS; i++) {
            if (s_geo_chunk[i].buf) { s_geo_chunk[0] = s_geo_chunk[i]; memset(&s_geo_chunk[i], 0, sizeof s_geo_chunk[i]); break; }
        }
    }
    for (u32 i = 1; i < VK_GEO_CHUNKS; i++)
        if (s_geo_chunk[i].buf) vk_destroy_buffer(&s_geo_chunk[i]);
    s_geo_nchunks = s_geo_chunk[0].buf ? 1u : 0u;
    s_geo_maxchunks = s_geo_cfg_maxchunks;
    rsx_geo_heap_reset(s_geo_heap, s_geo_chunk[0].buf ? 1 : 0);
    VK_LOG("engine: geometry heap reset and compacted (%llu MB across %u chunks -> %u chunk)%c",
           (unsigned long long)(prev_used >> 20), prev_chunks, s_geo_nchunks, 10);
}

static void vk_geo_shutdown(void)
{
    for (u32 i = 0; i < VK_GEO_CHUNKS; i++)
        if (s_geo_chunk[i].buf) vk_destroy_buffer(&s_geo_chunk[i]);
    s_geo_nchunks = 0;
    s_geo_state = 0;
    if (s_geo_heap) { rsx_geo_heap_drop(s_geo_heap); s_geo_heap = NULL; }
    memset(s_geo_live_gen, 0, sizeof s_geo_live_gen);
}

static u32 vk_eng_geom_upload(void* user, const void* vertices, u32 vbytes, const u32* indices, u32 ibytes)
{
    s_sync_calls[8]++;
    (void)user;
    if (!s_bt.ready || !vertices || !vbytes) return 0;
    if (s_geo_state == 0) {
        /* RSX_VK_GEO_MB=<n>: at most n MB of geometry in use (testing the heap running full). */
        const char* e = getenv("RSX_VK_GEO_MB");
        unsigned long long lim = e ? (unsigned long long)atoi(e) << 20 : 0;
        if (!lim || lim > VK_GEO_HEAP) lim = VK_GEO_HEAP;
        s_geo_state = vk_geo_init(lim) == 0 && vk_geo_grow() == 0 ? 1 : -1;
        if (s_geo_state < 0) VK_LOG("engine: no geometry heap; cached geometry is copied per draw%c", 10);
    }
    if (s_geo_state < 0) return 0;
    const VkDeviceSize ioff_rel = ((VkDeviceSize)vbytes + 15u) & ~(VkDeviceSize)15u;
    const VkDeviceSize need = ioff_rel + ibytes;
    if (need > (1ull << VK_GEO_CHUNK_LOG2)) return 0;
    rsx_geo_blk blk = { 0 };
    u32 h = rsx_geo_heap_try_alloc(s_geo_heap, need, ioff_rel, ibytes, 256u, s_geo_frame, &blk);
    if (!h && rsx_geo_heap_can_grow_for(s_geo_heap, need) && vk_geo_grow() == 0) {
        h = rsx_geo_heap_try_alloc(s_geo_heap, need, ioff_rel, ibytes, 256u, s_geo_frame, &blk);
        VK_LOG("engine: geometry heap now %u MB (%llu MB in use)%c", s_geo_nchunks << (VK_GEO_CHUNK_LOG2 - 20u),
               (unsigned long long)(rsx_geo_heap_used_bytes(s_geo_heap) >> 20), 10);
    }
    u64 touched[2] = { 0, 0 };
    if (!h) {
        /* Evict least-recently-drawn blocks (not drawn in the current frame and not
         * referenced by an in-flight batch), then retry. */
        rsx_geo_evict_res ev = { 0 };
        rsx_geo_heap_evict_for(s_geo_heap, need, 256u, s_geo_frame, vk_bt_min_active_epoch(),
                               vk_geo_on_evict, touched, &ev);
        vk_geo_log_evict(&ev);
        if (ev.ready)
            h = rsx_geo_heap_try_alloc(s_geo_heap, need, ioff_rel, ibytes, 256u, s_geo_frame, &blk);
        if (!h) {
            /* Reclaim finished/submitted GPU batches to flush deferred releases and unlock
             * any previous-frame blocks that were still in flight, then retry once. */
            vk_bt_reclaim();
            h = rsx_geo_heap_try_alloc(s_geo_heap, need, ioff_rel, ibytes, 256u, s_geo_frame, &blk);
            if (!h && ev.has_inflight_candidates) {
                memset(&ev, 0, sizeof ev);
                rsx_geo_heap_evict_for(s_geo_heap, need, 256u, s_geo_frame, vk_bt_min_active_epoch(),
                                       vk_geo_on_evict, touched, &ev);
                vk_geo_log_evict(&ev);
                if (ev.ready)
                    h = rsx_geo_heap_try_alloc(s_geo_heap, need, ioff_rel, ibytes, 256u, s_geo_frame, &blk);
            }
        }
    }
    if (!h) {
        static unsigned long long fails;
        ++fails;
        if ((fails & (fails - 1)) == 0)
            VK_LOG("engine: geometry heap full (%llu MB in use, %u live, %llu KB asked) -- %llu uploads refused so far%c",
                   (unsigned long long)(rsx_geo_heap_used_bytes(s_geo_heap) >> 20),
                   rsx_geo_heap_live_count(s_geo_heap), (unsigned long long)(need >> 10), fails, 10);
        return 0;
    }
    {   /* the block's chunk, at its offset in it */
        const VkDeviceSize mask = (1ull << VK_GEO_CHUNK_LOG2) - 1u;
        u8* const chunk = (u8*)s_geo_chunk[blk.off >> VK_GEO_CHUNK_LOG2].ptr;
        memcpy(chunk + (blk.off & mask), vertices, vbytes);
        if (ibytes && indices) memcpy(chunk + (blk.ioff & mask), indices, ibytes);
    }
    __atomic_store_n(&s_geo_live_gen[blk.slot], h, __ATOMIC_RELEASE);
    /* Return any excess chunks emptied during eviction, skipping the one we just allocated in. */
    if (touched[0] || touched[1]) {
        const u64 used_ci = blk.off >> VK_GEO_CHUNK_LOG2;
        for (u32 c = 0; c < VK_GEO_CHUNKS; c++)
            if ((u64)c != used_ci && ((touched[c >> 6] >> (c & 63u)) & 1u))
                vk_geo_reclaim_empty_chunk(c);
    }
    return h;
}

static void vk_eng_geom_release(void* user, u32 h)
{
    (void)user;
    if (!h || !s_geo_heap) return;
    uint32_t slot = 0;
    uint64_t ci = 0;
    const int act = rsx_geo_heap_begin_release(s_geo_heap, h, vk_bt_min_active_epoch(), &slot, &ci);
    if (!act) return;
    if (slot && slot < VK_GEO_MAX)
        __atomic_store_n(&s_geo_live_gen[slot], 0u, __ATOMIC_RELEASE);
    if (act == 1) {
        vk_geo_reclaim_empty_chunk(ci);
    } else if (!vk_bt_push(5, h, 0, 0)) {
        vk_geo_free_now(h);
    }
}

/* A descriptor set for the bound textures and samplers and these block sizes
 * (their offsets are dynamic): one per combination per batch, from a small
 * cache cleared with the batch's descriptor pool. A fresh set written for
 * every draw was ~6% of the RSX thread. VK_NULL_HANDLE = pool exhausted. */
#define VK_SETC 2048u
static struct { u64 key; VkDescriptorSet set; } s_setc[VK_SETC];
static u32 s_setc_epoch;
static VkDescriptorSet vk_eng_set_for(vk_bt_slot* sl, u32 vsb, u32 psb)
{
    if (s_setc_epoch != s_bt.epoch) { memset(s_setc, 0, sizeof s_setc); s_setc_epoch = s_bt.epoch; }
    u64 h = 1469598103934665603ull;
    #define VK_MIX(v) (h = (h ^ (u64)(v)) * 1099511628211ull)
    VK_MIX(s_e2.tex_mask); VK_MIX(vsb); VK_MIX(psb); VK_MIX(s_eobj_gen);
    VK_MIX(s_fx.depth); VK_MIX(s_fx.color); VK_MIX(s_fx.kept); VK_MIX(s_fx.hist); VK_MIX(s_fx.kept2); VK_MIX(s_fx.hout); VK_MIX(s_fx.hgain);
    for (u32 u = 0; u < RSX_MAX_TEXTURES; u++) {
        if (!((s_e2.tex_mask >> u) & 1u)) continue;
        VK_MIX(s_e2.tex[u]);
        const u32* sw = (const u32*)&s_e2.samp[u];
        for (u32 k = 0; k < sizeof s_e2.samp[u] / 4u; k++) VK_MIX(sw[k]);
    }
    #undef VK_MIX
    h |= 1u;
    u32 i = (u32)(h ^ (h >> 32)) & (VK_SETC - 1u);
    for (u32 probe = 0; probe < 8; probe++, i = (i + 1u) & (VK_SETC - 1u)) {
        if (s_setc[i].key == h) return s_setc[i].set;
        if (!s_setc[i].key) break;
    }
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                        .descriptorPool = sl->pool, .descriptorSetCount = 1,
                                        .pSetLayouts = &s_g.set_layout };
    if (pvkAllocateDescriptorSets(s_vk.device, &dai, &set) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkDescriptorBufferInfo bi[2] = { { sl->arena.buf, 0, vsb }, { sl->arena.buf, 0, psb } };
    vk_eng_write_descriptors_to(set, bi);
    if (!s_setc[i].key) { s_setc[i].key = h; s_setc[i].set = set; }
    return set;
}

static int s_draw_geom_vi;        /* vk_eng_draw_cached_vi: the block holds vertices only */
static const u32* s_draw_ranges;  /* vk_eng_draw_cached_ranges: (first, count) index pieces of the block */
static u32 s_draw_nranges;
static int s_draw_vofs;           /* ... and the draw's base vertex */
static int s_draw_i16;            /* vk_eng_draw_cached_vi16: the indices are the guest's 16-bit big-endian ones */
/* Rust: perihelion-runtime rsx::index::swap16 (rsx::ffi). */
extern void rsx_index_swap16(u8* dst, const u8* src, u32 count);
static u32 s_draw_vneed;          /* ... and its pipeline's vneed */
/* A velocity twin's draw (vk_eng_draw): last frame's constants for it, uploaded after its block. */
static const u8* s_draw_vprev;
static u32 s_draw_vprev_bytes;
static void vk_eng_draw_batched(VkPipeline pipe, VkRenderPass rp, VkFramebuffer fb, u32 w, u32 h,
                                u32 n, const void* vertices, VkDeviceSize vbytes,
                                const u32* indices, u32 index_count, u32 vertex_count, u32 geom)
{
    const int gidx = geom && !s_draw_geom_vi;      /* the indices are in the block too */
    /* A velocity twin (vk_eng_draw) reads last frame's constants after its reordered block, in
     * the same range: VK_VP_BLOCK + 8 KiB, never kept from the draw before. */
    const int vtwin = s_draw_vprev != NULL;
    const VkDeviceSize ibytes = gidx ? (index_count ? (VkDeviceSize)index_count * 4u : 0)
                                     : (indices && index_count) ? (VkDeviceSize)index_count * (s_draw_i16 ? 2u : 4u) : 0;
    const u32 vsb = vtwin ? VK_VP_BLOCK + 512u * 16u : s_e2.vs_bytes ? s_e2.vs_bytes : 16u;
    const u32 psb = s_e2.ps_bytes ? s_e2.ps_bytes : 16u;
    /* Hand the GPU what is recorded so far at a render-pass switch once the batch
     * holds RSX_GPU_SUBMIT_DRAWS draws (default 1024; 0 = only at the present;
     * rsx::vk_submit). A frame used to go to the GPU whole at the present: the GPU
     * idled while the CPU recorded it, then the present waited while the GPU drew
     * it. Android only until it measured ~30 ms a frame there; every platform now.
     * Done before this draw takes anything from the batch. */
    if (rsx_vk_early_submit(s_bt_draws, s_bt.recording,
                            !s_bt.in_pass || s_bt.rp != rp || s_bt.fb != fb || s_bt.w != w || s_bt.h != h))
        vk_bt_submit(0, VK_NULL_HANDLE, VK_NULL_HANDLE);
    s_bt_draws++;
    for (int attempt = 0; attempt < 2; attempt++) {
        if (vk_bt_open()) return;
        vk_bt_slot* sl = &s_bt.s[s_bt.cur];
        rsx_geo_blk gblk = { 0 };
        if (geom && (!s_geo_heap || !rsx_geo_heap_touch(s_geo_heap, geom, s_geo_frame, sl->batch_seq, &gblk))) return;
        /* The textures this batch samples: later uploads to them stay in order (vk_bt_pre). */
        for (u32 m = s_e2.tex_mask, u = 0; m; m >>= 1, u++)
            if ((m & 1u) && s_e2.tex[u] && s_e2.tex[u] < VK_ENG_MAX_OBJ) s_eobj[s_e2.tex[u]].use_epoch = s_bt.epoch;
        const VkDeviceSize mark = sl->used;
        VkDeviceSize vo = 0, io = 0, uvo = 0, upo = 0;
        /* A geometry block is in its chunk's buffer, at its offset in that chunk. */
        const VkDeviceSize gmask = (1ull << VK_GEO_CHUNK_LOG2) - 1u;
        const VkBuffer gbuf = geom ? s_geo_chunk[gblk.off >> VK_GEO_CHUNK_LOG2].buf : VK_NULL_HANDLE;
        u8* vp_ = geom ? (vo = gblk.off & gmask, (u8*)1) : (u8*)vk_bt_alloc(vbytes, 16, &vo);
        u8* ip_ = (gidx || !ibytes) ? (io = gidx ? gblk.ioff & gmask : 0, (u8*)1) : (u8*)vk_bt_alloc(ibytes, 4, &io);
        if (s_vk_foreign_bind) { s_vk_foreign_bind = 0; s_e2.reuse_epoch = 0; s_e2.dyn_epoch = 0; }
        const int same = s_e2.reuse_epoch == s_bt.epoch;
        /* The bytes of the VS block this draw needs (vk_vp_xf_first): the
         * descriptor still spans vsb, past the end of a shorter copy, into
         * bytes the program never reads, so the space for it must exist. */
        /* A reordered program reads its block in the new order only: a block
         * that is not the engine's whole 8,224 bytes (none today) goes in as
         * zeros rather than in the old order. */
        const int vfull = s_e2.vs_bytes == VK_VP_BLOCK && s_e2.vs_src;
        const u32 vlay = s_draw_vneed ? (vfull ? s_draw_vneed : VK_VP_BLOCK) : 0;
        if (s_draw_vneed && !vfull && !(s_e2.warned & 1024u)) { s_e2.warned |= 1024u;
            VK_LOG("engine: a reordered vertex program with a %u-byte constant block; constants zeroed%c", s_e2.vs_bytes, 10); }
        const int vs_keep = !vtwin && same && !s_e2.vs_dirty && s_e2.last_vsb == vsb &&
                            (vlay ? s_e2.last_vlay >= vlay : !s_e2.last_vlay);
        const int ps_keep = same && !s_e2.ps_dirty && s_e2.last_psb == psb;
        u8* uv = vs_keep ? (uvo = s_e2.last_uvo, (u8*)1)
                          : (u8*)vk_bt_alloc_span(vtwin ? vsb : vlay ? vlay : vsb, vsb, s_bt.ubo_align, &uvo);
        u8* up = ps_keep ? (upo = s_e2.last_upo, (u8*)1) : (u8*)vk_bt_alloc(psb, s_bt.ubo_align, &upo);
        const int set_keep = same && !s_e2.tex_dirty && s_e2.last_set && s_e2.last_vsb == vsb &&
                             s_e2.last_psb == psb && s_e2.last_obj_gen == s_eobj_gen;
        VkDescriptorSet set = set_keep ? s_e2.last_set : VK_NULL_HANDLE;
        if (!set_keep && vp_ && ip_ && uv && up) set = vk_eng_set_for(sl, vsb, psb);
        if (!vp_ || !ip_ || !uv || !up) set = VK_NULL_HANDLE;   /* arena full: submit and retry */
        if (!set) {
            /* Arena or pool exhausted: hand this batch to the GPU, retry once. */
            sl->used = mark;
            if (attempt == 0 && vk_bt_submit(0, VK_NULL_HANDLE, VK_NULL_HANDLE) == 0) continue;
            if (!(s_e2.warned & 512u)) { s_e2.warned |= 512u;
                VK_LOG("engine: a draw does not fit an empty batch (%llu KB of vertices, %llu KB of indices); dropped%c",
                       (unsigned long long)(vbytes >> 10), (unsigned long long)(ibytes >> 10), 10); }
            return;
        }
        if (!geom) memcpy(vp_, vertices, (size_t)vbytes);
        if (ibytes && !gidx) {
            if (s_draw_i16) rsx_index_swap16(ip_, (const u8*)indices, index_count);
            else memcpy(ip_, indices, (size_t)ibytes);
        }
        const VkBuffer vbuf = geom ? gbuf : sl->arena.buf;
        if (!vs_keep) {
            if (vlay && vfull) { memcpy(uv, s_e2.vs_src + 512u * 16u, 32u); memcpy(uv + 32u, s_e2.vs_src, vlay - 32u); }
            else if (vlay) memset(uv, 0, vlay);
            else if (s_e2.vs_bytes && s_e2.vs_src) memcpy(uv, s_e2.vs_src, s_e2.vs_bytes);
            else memset(uv, 0, vsb);
            if (vtwin) {
                const u32 pb = s_draw_vprev_bytes < 512u * 16u ? s_draw_vprev_bytes : 512u * 16u;
                memcpy(uv + VK_VP_BLOCK, s_draw_vprev, pb);
                memset(uv + VK_VP_BLOCK + pb, 0, 512u * 16u - pb);
            }
            s_e2.last_vlay = vlay;
        }
        if (!ps_keep) { if (s_e2.ps_bytes && s_e2.ps_shadow) memcpy(up, s_e2.ps_shadow, s_e2.ps_bytes); else memset(up, 0, psb); }
        s_e2.reuse_epoch = s_bt.epoch; s_e2.last_obj_gen = s_eobj_gen;
        s_e2.vs_dirty = s_e2.ps_dirty = s_e2.tex_dirty = 0;
        s_e2.last_uvo = uvo; s_e2.last_upo = upo; s_e2.last_vsb = vsb; s_e2.last_psb = psb;
        s_e2.last_set = set;

        int open = s_bt.in_pass && s_bt.rp == rp && s_bt.fb == fb && s_bt.w == w && s_bt.h == h;
        /* Clears waiting for these targets: into the open pass, or the next one's load op. */
        if (open && s_npclr && !vk_pclr_in_pass(w, h)) open = 0;
        /* A pass that left the stencil alone ends before a draw that uses it. */
        if (open && s_bt_sten_dc && s_nx.att[s_nx.n] && s_eobj[s_nx.att[s_nx.n]].sten_live) open = 0;
        if (!open) {
            vk_bt_end_pass();
            VkClearValue cv[RSX_BE_MAX_COLOR_TARGETS + 1];
            memset(cv, 0, sizeof cv);
            u32 cmask = s_npclr ? vk_pclr_take(w, h, cv) : 0;
            /* On the scratch depth for a draw that ignores depth: clear it as the pass
             * begins, store nothing. (A depth-tested draw on the scratch depth, with no
             * zeta of its size, keeps loading what earlier passes left there.) */
            const u32 zmask = (!s_nx.zonly && !s_nx.att[s_nx.n] && s_nx.zfree) ? 64u : 0u;
            if (zmask) { cmask &= ~48u; cv[s_nx.n].depthStencil = (VkClearDepthStencilValue){ 1.0f, 0 }; }
            const u32 zh = s_nx.att[s_nx.n];
            const u32 smask = (zh && !zmask && !(cmask & 32u) && vk_sten_skip_on() && !s_eobj[zh].sten_live) ? 128u : 0u;
            VkRenderPass brp = (cmask | zmask | smask) ? vk_eng_render_pass_clearing(s_nx.n, s_nx.fi, s_nx.zonly, cmask | zmask | smask) : rp;
            s_bt_sten_dc = smask && brp;
            if (!brp && smask) brp = cmask ? vk_eng_render_pass_clearing(s_nx.n, s_nx.fi, s_nx.zonly, cmask) : rp;
            if (cmask) vk_pclr_taken(cmask, brp != VK_NULL_HANDLE, w, h);   /* no variant: on their own */
            /* The depth-free depth is a transient attachment: never loaded or stored. */
            if (!brp && zmask) { brp = vk_eng_render_pass_clearing(s_nx.n, s_nx.fi, s_nx.zonly, zmask); cmask = 0; }
            if (!brp) { brp = rp; cmask = 0; }
            vk_pass_barrier();
            VkRenderPassBeginInfo rbi = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                                          .renderPass = brp, .framebuffer = fb,
                                          .renderArea = { { 0, 0 }, { w, h } },
                                          .clearValueCount = s_nx.n + 1, .pClearValues = cv };
            pvkCmdBeginRenderPass(s_vk.cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            s_bt.in_pass = 1; s_bt.rp = rp; s_bt.fb = fb; s_bt.w = w; s_bt.h = h;
            vk_zfree_learn();
            memcpy(s_bt.att, s_nx.att, sizeof s_bt.att); s_bt.natt = s_nx.n;
            for (u32 i = 0; i <= s_nx.n; i++)
                if (s_nx.att[i] && !(i < s_nx.n && s_nx.zonly)) vk_dirty(&s_eobj[s_nx.att[i]], w, h);
            if (s_ts_ns > 0.0) vk_pass_began(w, h, cmask | (zmask ? 16u : 0u));   /* depth-free: cleared */
        }
        (void)n;
        const int dyn_same = s_e2.dyn_epoch == s_bt.epoch;
        const int rebound = !dyn_same || s_e2.last_pipe != pipe;
        if (rebound) {
            pvkCmdBindPipeline(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            s_e2.last_pipe = pipe;
        }
        /* Binding a pipeline without the dynamic state resets the command
         * buffer's constant, so it is set again after any bind. */
        if (s_e2.blend_c_on && (rebound || memcmp(s_e2.dyn_blend_c, s_e2.blend_c, sizeof s_e2.blend_c))) {
            pvkCmdSetBlendConstants(s_vk.cmd, s_e2.blend_c);
            memcpy(s_e2.dyn_blend_c, s_e2.blend_c, sizeof s_e2.blend_c);
        }
        if (!dyn_same || s_e2.dyn_w != w || s_e2.dyn_h != h || s_e2.dyn_ref != s_e2.stencil_ref ||
            s_e2.dyn_fbsc != s_e2.fb_sc || s_e2.dyn_jx != s_e2.jx || s_e2.dyn_jy != s_e2.jy ||
            s_e2.dyn_dbu != s_e2.dbias_units || s_e2.dyn_dbf != s_e2.dbias_factor ||
            s_e2.dyn_have_vp != (u32)s_e2.have_vp || s_e2.dyn_have_sc != (u32)s_e2.have_sc ||
            memcmp(s_e2.dyn_vp, s_e2.vp, sizeof s_e2.vp) || memcmp(s_e2.dyn_sc, s_e2.sc, sizeof s_e2.sc)) {
            vk_eng_set_dynamic(w, h);
            s_e2.dyn_w = w; s_e2.dyn_h = h; s_e2.dyn_ref = s_e2.stencil_ref; s_e2.dyn_fbsc = s_e2.fb_sc;
            s_e2.dyn_jx = s_e2.jx; s_e2.dyn_jy = s_e2.jy;
            s_e2.dyn_dbu = s_e2.dbias_units; s_e2.dyn_dbf = s_e2.dbias_factor;
            s_e2.dyn_have_vp = (u32)s_e2.have_vp; s_e2.dyn_have_sc = (u32)s_e2.have_sc;
            memcpy(s_e2.dyn_vp, s_e2.vp, sizeof s_e2.vp); memcpy(s_e2.dyn_sc, s_e2.sc, sizeof s_e2.sc);
        }
        s_e2.dyn_epoch = s_bt.epoch;
        if (!dyn_same || set != s_e2.bound_set || uvo != s_e2.bound_uvo || upo != s_e2.bound_upo) {
            const uint32_t offs[2] = { (uint32_t)uvo, (uint32_t)upo };
            pvkCmdBindDescriptorSets(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_g.pipe_layout,
                                     0, 1, &set, 2, offs);
            s_e2.bound_set = set; s_e2.bound_uvo = uvo; s_e2.bound_upo = upo;
        }
        if (s_rt_push) {   /* ray-traced shadows: set 1 and this draw's push constants */
            pvkCmdBindDescriptorSets(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_g.pipe_layout,
                                     1, 1, &s_rt.set, 0, NULL);
            pvkCmdPushConstants(s_vk.cmd, s_g.pipe_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                0, (u32)sizeof s_rt_pc, &s_rt_pc);
        }
        pvkCmdBindVertexBuffers(s_vk.cmd, 0, 1, &vbuf, &vo);
        if (ibytes) {
            pvkCmdBindIndexBuffer(s_vk.cmd, gidx ? gbuf : sl->arena.buf, io,
                                  s_draw_i16 && !gidx ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
            if (gidx && s_draw_ranges) {
                for (u32 r = 0; r < s_draw_nranges; r++)
                    pvkCmdDrawIndexed(s_vk.cmd, s_draw_ranges[2u * r + 1u], 1, s_draw_ranges[2u * r], 0, 0);
            } else
                pvkCmdDrawIndexed(s_vk.cmd, index_count, 1, 0, s_draw_geom_vi ? s_draw_vofs : 0, 0);
        } else {
            pvkCmdDraw(s_vk.cmd, vertex_count, 1, 0, 0);
        }
        return;
    }
}

/* RSX_ENG_STATS=1: which way each engine draw left vk_eng_draw (printed with
 * the engine's own line). Most exits here are silent. */
static u64 s_vk_draw_exit[9];
/* A draw that bails out records nothing: its programs must not go to the next one recorded
 * (RSX_GPU_PASSES attribution, vk_pt_draw). */
#define VK_DRAW_EXIT(i) (s_pt_vs = s_pt_fs = 0, s_vk_draw_exit[i]++)
void rsx_vulkan_engine_stats_report(void)
{
    static const char* name[9] = { "no-pipeline-or-verts", "bad-topology", "stride-mismatch", "rt-count-mismatch",
                                   "rt-missing", "no-depth-view", "no-pipe-rp-fb", "drawn-batched", "drawn" };
    fprintf(stderr, "[RSX vulkan] engine draws:");
    for (int i = 0; i < 9; i++) { fprintf(stderr, " %s=%llu", name[i], (unsigned long long)s_vk_draw_exit[i]); s_vk_draw_exit[i] = 0; }
    fprintf(stderr, "%c", 10);
    fprintf(stderr, "[RSX vulkan] GPU waits %llu (%.1f ms), submits %llu (%.1f ms)%c", s_vkt_waits, s_vkt_wait_us / 1000.0,
            s_vkt_submits, s_vkt_submit_us / 1000.0, 10);
    s_vkt_waits = s_vkt_wait_us = s_vkt_submits = s_vkt_submit_us = 0;
    fprintf(stderr, "[RSX vulkan] shader translations %llu (%.1f ms), pipeline variants %llu (%.1f ms)%c",
            s_vkt_spv, s_vkt_spv_us / 1000.0, s_vkt_var, s_vkt_var_us / 1000.0, 10);
    s_vkt_spv = s_vkt_spv_us = s_vkt_var = s_vkt_var_us = 0;
    fprintf(stderr, "[RSX vulkan] since start: background translations %u, background pipelines %u, texture-mode specialisations %u%c",
            (unsigned)s_ap.translated, (unsigned)s_ap.built, (unsigned)s_tm_alive, 10);
    { RsxSpirvCacheStats cs; rsx_hlsl_to_spirv_cache_stats(&cs);
      fprintf(stderr, "[RSX vulkan] spirv cache since start: %lu hits, %lu translated%c",
              (unsigned long)cs.memory_hits + cs.disk_hits, (unsigned long)cs.translations, 10); }
    fprintf(stderr, "[RSX vulkan] created: images %llu memory %llu framebuffers %llu samplers %llu views %llu pipelines %llu buffers %llu%c",
            s_vkc[0], s_vkc[1], s_vkc[2], s_vkc[3], s_vkc[4], s_vkc[5], s_vkc[6], 10);
    fprintf(stderr, "[RSX vulkan] images by purpose: colour %llu depth %llu texture %llu colour-snap %llu depth-snap %llu%c",
            s_img_why[0], s_img_why[1], s_img_why[2], s_img_why[3], s_img_why[4], 10);
    memset(s_img_why, 0, sizeof s_img_why);
    fprintf(stderr, "[RSX vulkan] sync calls: submit %llu texcreate %llu colorcreate %llu view %llu depthcreate %llu dsnap %llu csnap %llu pipe %llu geom %llu readback %llu blit %llu%c",
            s_sync_calls[0], s_sync_calls[1], s_sync_calls[2], s_sync_calls[3], s_sync_calls[4], s_sync_calls[5],
            s_sync_calls[6], s_sync_calls[7], s_sync_calls[8], s_sync_calls[9], s_sync_calls[10], 10);
    memset(s_sync_calls, 0, sizeof s_sync_calls);
    memset(s_vkc, 0, sizeof s_vkc);
}

/* ---- Half-resolution passes (rsx_fx_half) ------------------------------------------------
 * Two full-screen programs the game gives (perihelion-runtime rsx/fx_half.rs): a downsample
 * into image 0 at half the size of the draw's texture 1, then a pass over it into image 1,
 * both RGBA16F. They bind as the draw's own program does (its textures, samplers and
 * constant block, through the guest pipeline layout), image 0 on the colour input's binding
 * (t61) for the second; image 1 is then bound there for the draw. Recorded outside the draw's
 * pass, as the frame inputs' copies are. Rust decides whether they run, once a frame; a
 * failure to build them turns them off for the run. */
static struct {
    int failed, ready;
    VkRenderPass rp;
    VkPipeline pipe[2];
    u32 img[2];                 /* engine texture handles */
    VkFramebuffer fb[2];
    u32 w, h;
} s_fh;

static int vk_fh_init(void)
{
    if (s_fh.ready) return 0;
    if (s_fh.failed || !s_bt.ready || !s_g.spv || !s_g.pipe_layout || !rsx_hlsl_to_spirv_available()) return -1;
    const char* src[2] = { rsx_fx_half_program(0), rsx_fx_half_program(1) };
    if (!src[0] || !src[1]) return -1;
    s_fh.failed = 1;
    VkAttachmentDescription att = { .format = VK_FORMAT_R16G16B16A16_SFLOAT, .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_GENERAL };
    VkSubpassDescription sub = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                                 .colorAttachmentCount = 1, .pColorAttachments = &cref };
    VkRenderPassCreateInfo rci = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                                   .attachmentCount = 1, .pAttachments = &att, .subpassCount = 1, .pSubpasses = &sub };
    if (pvkCreateRenderPass(s_vk.device, &rci, NULL, &s_fh.rp) != VK_SUCCESS) return -1;
    VkShaderModule vs = VK_NULL_HANDLE, fs[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    int bad = vk_pp_shader(k_pp_vs, RSX_SHADER_STAGE_VERTEX, &vs) ||
              vk_pp_shader(src[0], RSX_SHADER_STAGE_FRAGMENT, &fs[0]) ||
              vk_pp_shader(src[1], RSX_SHADER_STAGE_FRAGMENT, &fs[1]);
    for (int i = 0; i < 2 && !bad; i++)
        bad = !(s_fh.pipe[i] = vk_pp_pipeline(vs, fs[i], 0, s_g.pipe_layout, s_fh.rp));
    if (vs) pvkDestroyShaderModule(s_vk.device, vs, NULL);
    for (int i = 0; i < 2; i++) if (fs[i]) pvkDestroyShaderModule(s_vk.device, fs[i], NULL);
    if (bad) { VK_LOG("half-resolution passes unavailable\n"); return -1; }
    s_fh.failed = 0; s_fh.ready = 1;
    VK_LOG("half-resolution passes ready\n");
    return 0;
}

static void vk_fh_drop_targets(void)
{
    for (int i = 0; i < 2; i++) {
        if (s_fh.fb[i] && !vk_bt_defer_framebuffer(s_fh.fb[i])) pvkDestroyFramebuffer(s_vk.device, s_fh.fb[i], NULL);
        s_fh.fb[i] = VK_NULL_HANDLE;
        if (s_fh.img[i]) vk_eng_release(NULL, s_fh.img[i]);
        s_fh.img[i] = 0;
    }
    s_fh.w = s_fh.h = 0;
}

static void vk_fh_shutdown(void)
{
    if (!s_vk.device) return;
    for (int i = 0; i < 2; i++) {
        if (s_fh.fb[i]) pvkDestroyFramebuffer(s_vk.device, s_fh.fb[i], NULL);
        if (s_fh.pipe[i]) pvkDestroyPipeline(s_vk.device, s_fh.pipe[i], NULL);
    }
    if (s_fh.rp) pvkDestroyRenderPass(s_vk.device, s_fh.rp, NULL);
    memset(&s_fh, 0, sizeof s_fh);   /* the images are engine objects: they go with the table */
}

/* The two images at w x h, as engine textures (so a draw binds one by handle). */
static int vk_fh_targets(u32 w, u32 h)
{
    if (s_fh.img[0] && s_fh.img[1] && s_fh.w == w && s_fh.h == h) return 0;
    vk_fh_drop_targets();
    for (int i = 0; i < 2; i++) {
        const u32 hd = vk_eng_alloc();
        if (!hd) { vk_fh_drop_targets(); return -1; }
        vk_eng_obj* t = &s_eobj[hd];
        if (vk_create_image(&t->im, VK_FORMAT_R16G16B16A16_SFLOAT, w, h,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT)) {
            vk_destroy_image(&t->im); memset(t, 0, sizeof *t); vk_fh_drop_targets(); return -1;
        }
        t->kind = VK_ENG_TEXTURE; t->fmt = VK_FORMAT_R16G16B16A16_SFLOAT; t->bpp = 8;
        t->w = t->lw = w; t->h = t->lh = h;
        s_fh.img[i] = hd;
        VkFramebufferCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = s_fh.rp,
                                        .attachmentCount = 1, .pAttachments = &t->im.view,
                                        .width = w, .height = h, .layers = 1 };
        if ((s_vkc[2]++, pvkCreateFramebuffer(s_vk.device, &fci, NULL, &s_fh.fb[i])) != VK_SUCCESS) {
            s_fh.fb[i] = VK_NULL_HANDLE; vk_fh_drop_targets(); return -1;
        }
    }
    s_fh.w = w; s_fh.h = h;
    return 0;
}

/* For a draw whose program reads rsx_fx_half: the handle to bind (image 1), after running the
 * passes when Rust says to; 0 to leave the binding as it is (not wanted, or can't run). */
static u32 vk_fh_draw(void)
{
    const u32 what = rsx_fx_half_plan();
    if (what == 0u) return 0;
    if (what == 1u) return s_fh.ready && s_fh.img[1] ? s_fh.img[1] : 0u;
    const u32 u1 = (s_e2.tex_mask & 2u) ? s_e2.tex[1] : 0u;
    if (!vk_eng_sample_view(u1) || vk_fh_init()) return 0;
    const u32 w = (s_eobj[u1].w + 1u) / 2u, h = (s_eobj[u1].h + 1u) / 2u;
    if (!w || !h || vk_fh_targets(w, h)) return 0;
    if (vk_begin_only(0) || vk_bt_open()) return 0;
    vk_bt_slot* sl = &s_bt.s[s_bt.cur];
    /* The draw's constant blocks as it will have them (vk_eng_draw_batched). */
    const u32 vsb = s_e2.vs_bytes ? s_e2.vs_bytes : 16u, psb = s_e2.ps_bytes ? s_e2.ps_bytes : 16u;
    VkDeviceSize uvo = 0, upo = 0;
    u8* uv = (u8*)vk_bt_alloc(vsb, s_bt.ubo_align, &uvo);
    u8* up = (u8*)vk_bt_alloc(psb, s_bt.ubo_align, &upo);
    if (!uv || !up) return 0;
    memset(uv, 0, vsb);
    if (s_e2.ps_bytes && s_e2.ps_shadow) memcpy(up, s_e2.ps_shadow, s_e2.ps_bytes); else memset(up, 0, psb);
    const u32 was = s_fx.color;
    VkDescriptorSet set[2];
    for (int i = 0; i < 2; i++) {
        s_fx.color = i ? s_fh.img[0] : was;
        set[i] = vk_eng_set_for(sl, vsb, psb);
    }
    s_fx.color = was;
    if (!set[0] || !set[1]) return 0;
    const uint32_t offs[2] = { (uint32_t)uvo, (uint32_t)upo };
    vk_bt_end_pass();   /* its passes can't start inside the draw's open one */
    for (int i = 0; i < 2; i++) {
        VkRenderPassBeginInfo rbi = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = s_fh.rp,
                                      .framebuffer = s_fh.fb[i], .renderArea = { { 0, 0 }, { w, h } } };
        pvkCmdBeginRenderPass(s_vk.cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        VkViewport vp = { 0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f };
        VkRect2D sc = { { 0, 0 }, { w, h } };
        pvkCmdSetViewport(s_vk.cmd, 0, 1, &vp);
        pvkCmdSetScissor(s_vk.cmd, 0, 1, &sc);
        pvkCmdBindPipeline(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_fh.pipe[i]);
        pvkCmdBindDescriptorSets(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_g.pipe_layout, 0, 1, &set[i], 2, offs);
        pvkCmdDraw(s_vk.cmd, 3, 1, 0, 0);
        pvkCmdEndRenderPass(s_vk.cmd);
        vk_full_barrier();
    }
    s_vk_foreign_bind = 1;   /* the draw binds its own pipeline, set and dynamic state again */
    (void)vk_defer();
    { static unsigned long long n; if (!(n & (n - 1))) VK_LOG("half-resolution passes: %ux%u, run %llu%c", w, h, n + 1, 10); n++; }
    return s_fh.img[1];
}

/* rsx_hdr_gain: the image the final pass stores its pre-HUD picture and highlight amounts in
 * with HDR output (VK_FX_HDR_GAIN), at its target's size, made on first use; 0 without fragment
 * stores (the presentation pass then shows plain paper-white HDR). */
static u32 vk_hdr_gain_img(u32 color)
{
    vk_eng_obj* c = vk_eng_get(color, VK_ENG_COLOR);
    if (!c || !s_vk.fx_lights_ok) return 0;
    const u32 w = c->w, h = c->h;
    vk_eng_obj* t = s_hdrg.img ? vk_eng_get(s_hdrg.img, VK_ENG_TEXTURE) : NULL;
    if (t && t->w == w && t->h == h) { s_hdrg.view = t->im.view; return s_hdrg.img; }
    if (t) { const u32 old = s_hdrg.img; s_hdrg.img = 0; s_hdrg.fresh = 0; s_hdrg.view = VK_NULL_HANDLE; vk_eng_release(NULL, old); }
    const u32 hd = vk_eng_alloc();
    if (!hd) return 0;
    t = &s_eobj[hd];
    if (vk_create_image(&t->im, VK_FORMAT_R8G8B8A8_UNORM, w, h,
                        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT)) {
        vk_destroy_image(&t->im); memset(t, 0, sizeof *t); return 0;
    }
    t->kind = VK_ENG_TEXTURE; t->fmt = VK_FORMAT_R8G8B8A8_UNORM; t->bpp = 4; t->w = w; t->h = h;
    if ((c = vk_eng_get(color, VK_ENG_COLOR))) { t->lw = vk_lw(c); t->lh = vk_lh(c); }
    s_hdrg.img = hd; s_hdrg.view = t->im.view;
    VK_LOG("engine: HDR highlights %ux%u, stored by the final pass before the HUD%c", w, h, 10);
    if (vk_begin_only(color)) return 0;
    vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
    if (vk_defer()) return 0;
    return hd;
}

/* rsx_history_out: the image a temporal pass drawing into `color` stores next frame's history
 * in (made or remade at the target's size, with storage use), or 0 where it can't: a target that
 * isn't R8G8B8A8_UNORM (the program declares the store rgba8) or a device without fragment
 * stores. vk_taa_save copies the target then, as before. */
/* Whether the bound viewport and scissor take in all of a w x h target (the store path needs
 * every pixel of next frame's history written). Guest units scaled as vk_eng_set_dynamic does. */
static int vk_taa_covers(u32 w, u32 h)
{
    const float fs = s_e2.fb_sc > 0.0f ? s_e2.fb_sc : s_rsx;
    const float fsy = s_e2.fb_sc > 0.0f ? s_e2.fb_sc : s_rsy;
    if (s_e2.have_vp && s_e2.vp[2] > 0.0f && s_e2.vp[3] > 0.0f) {
        const float x0 = s_e2.vp[0] * fs, y0 = s_e2.vp[1] * fsy;
        const float x1 = x0 + s_e2.vp[2] * fs, y1 = y0 + s_e2.vp[3] * fsy;
        if (x0 > 0.5f || y0 > 0.5f || x1 < (float)w - 0.5f || y1 < (float)h - 0.5f) return 0;
    }
    if (s_e2.have_sc) {
        if (vk_fbsx(s_e2.sc[0]) > 0u || vk_fbsy(s_e2.sc[1]) > 0u ||
            vk_fbsx(s_e2.sc[0] + s_e2.sc[2]) < w || vk_fbsy(s_e2.sc[1] + s_e2.sc[3]) < h) return 0;
    }
    return 1;
}

static u32 vk_taa_out(u32 color)
{
    vk_eng_obj* c = vk_eng_get(color, VK_ENG_COLOR);
    if (!c || c->fmt != VK_FORMAT_R8G8B8A8_UNORM || !s_vk.fx_lights_ok) return 0;
    const u32 w = c->w, h = c->h;
    vk_eng_obj* t = s_taa.out ? vk_eng_get(s_taa.out, VK_ENG_TEXTURE) : NULL;
    if (t && t->w == w && t->h == h && t->fmt == c->fmt && (s_taa.stor & 2u)) return s_taa.out;
    if (t) { const u32 old = s_taa.out; s_taa.out = 0; vk_eng_release(NULL, old); }
    const u32 hd = vk_eng_alloc();
    if (!hd) return 0;
    if (!(c = vk_eng_get(color, VK_ENG_COLOR))) return 0;
    t = &s_eobj[hd];
    if (vk_create_image(&t->im, c->fmt, w, h,
                        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT)) {
        vk_destroy_image(&t->im); memset(t, 0, sizeof *t); return 0;
    }
    t->kind = VK_ENG_TEXTURE; t->fmt = c->fmt; t->bpp = c->bpp; t->w = w; t->h = h;
    t->lw = vk_lw(c); t->lh = vk_lh(c);
    s_taa.out = hd; s_taa.stor |= 2u;
    VK_LOG("engine: TAA history %ux%u stored by its pass's draw (no copy)%c", w, h, 10);
    if (vk_begin_only(color)) return 0;
    vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
    if (vk_defer()) return 0;
    return hd;
}

/* rsx_history: after a draw that reads it, its colour target copied into the history image
 * (made or remade at the target's size and format), for the same draw next frame. The copy
 * ends the pass; the draws after it (the HUD) start a new one. */
static void vk_taa_save(u32 color)
{
    vk_eng_obj* c = vk_eng_get(color, VK_ENG_COLOR);
    if (!c) return;
    const u32 w = c->w, h = c->h;
    vk_eng_obj* t = s_taa.tex ? vk_eng_get(s_taa.tex, VK_ENG_TEXTURE) : NULL;
    if (!t || t->w != w || t->h != h || t->fmt != c->fmt) {
        if (t) { const u32 old = s_taa.tex; s_taa.tex = 0; vk_eng_release(NULL, old); }
        const u32 hd = vk_eng_alloc();
        if (!hd) return;
        c = vk_eng_get(color, VK_ENG_COLOR);
        t = &s_eobj[hd];
        if (vk_create_image(&t->im, c->fmt, w, h, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT)) {
            vk_destroy_image(&t->im); memset(t, 0, sizeof *t); return;
        }
        t->kind = VK_ENG_TEXTURE; t->fmt = c->fmt; t->bpp = c->bpp; t->w = w; t->h = h;
        t->lw = vk_lw(c); t->lh = vk_lh(c);
        s_taa.tex = hd; s_taa.stor &= ~1u;
        VK_LOG("engine: TAA history %ux%u (VkFormat %d), saved after its pass's draw%c", w, h, (int)c->fmt, 10);
        if (vk_begin_only(color)) return;
        vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
        if (vk_defer()) return;
    }
    vk_bt_end_pass();
    vk_st_read(c);
    if (vk_begin_only(color)) return;
    vk_barrier_image(c->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    VkImageCopy rg = { .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                       .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                       .extent = { w, h, 1 } };
    pvkCmdCopyImage(s_vk.cmd, c->im.img, VK_IMAGE_LAYOUT_GENERAL, t->im.img, VK_IMAGE_LAYOUT_GENERAL, 1, &rg);
    (void)vk_defer();
}

/* vk_taa_zkeep for a depth format the buffer copy below can't read as R32F (D24 on many Android
 * and AMD GPUs): an R32F snapshot, vk_eng_zfeedback, copied into s_taa.ztex), taken when that target is cleared and
 * when the history pass draws, kept from whichever moment followed the most draws into it, so
 * a small pass that reuses the scene's depth buffer later in the frame doesn't replace it. */
static void vk_taa_zkeep_snap(void)
{
    if (s_taa.zframe != s_taa.frame || !s_taa.zkey || s_taa.zdraws <= s_taa.zbest) return;
    const u32 snap = vk_eng_zfeedback(s_taa.zkey);
    vk_eng_obj* sp = snap ? vk_eng_get(snap, VK_ENG_TEXTURE) : NULL;
    if (!sp) return;
    const u32 w = s_taa.zvw && s_taa.zvw < sp->w ? s_taa.zvw : sp->w, h = s_taa.zvh && s_taa.zvh < sp->h ? s_taa.zvh : sp->h;
    vk_eng_obj* t = s_taa.ztex ? vk_eng_get(s_taa.ztex, VK_ENG_TEXTURE) : NULL;
    if (!t || t->w != w || t->h != h || t->fmt != sp->fmt) {
        if (t) { const u32 old = s_taa.ztex; s_taa.ztex = 0; vk_eng_release(NULL, old); }
        const u32 hd = vk_eng_alloc();
        if (!hd) return;
        sp = vk_eng_get(snap, VK_ENG_TEXTURE);
        if (!sp) return;
        t = &s_eobj[hd];
        if (vk_create_image(&t->im, sp->fmt, w, h, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT)) {
            vk_destroy_image(&t->im); memset(t, 0, sizeof *t); return;
        }
        t->kind = VK_ENG_TEXTURE; t->fmt = sp->fmt; t->bpp = sp->bpp; t->w = w; t->h = h;
        t->lw = vk_lw(sp); t->lh = vk_lh(sp);
        s_taa.ztex = hd;
        VK_LOG("engine: TAA scene depth %ux%u of %ux%u, kept for the history pass%c", w, h, sp->w, sp->h, 10);
        if (vk_begin()) return;
        vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
        if (vk_defer()) return;
    }
    vk_bt_end_pass();
    if (vk_begin()) return;
    vk_barrier_image(sp->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    VkImageCopy rg = { .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                       .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                       .extent = { w, h, 1 } };
    pvkCmdCopyImage(s_vk.cmd, sp->im.img, VK_IMAGE_LAYOUT_GENERAL, t->im.img, VK_IMAGE_LAYOUT_GENERAL, 1, &rg);
    (void)vk_defer();
    s_taa.zbest = s_taa.zdraws; s_taa.zkept = s_taa.frame;
}

/* The scene depth for a history pass: the drawn part (zvw x zvh) of the frame's largest depth
 * target, copied straight into s_taa.ztex (R32F) through the depth transfer buffer, taken when
 * that target is cleared and when the history pass draws, kept from whichever moment followed
 * the most draws into it, so a small pass that reuses the scene's depth buffer later in the
 * frame doesn't replace it. Two transfers of the drawn part, where a whole-target snapshot
 * (vk_eng_zfeedback) and a copy of its part took three, the first of them the whole target;
 * and always this moment's depth, where the snapshot could be one cached from earlier. */
static void vk_taa_zkeep(void)
{
    if (s_taa.zframe != s_taa.frame || !s_taa.zkey || s_taa.zdraws <= s_taa.zbest) return;
    if (s_vk.eng_depth_format != VK_FORMAT_D32_SFLOAT && s_vk.eng_depth_format != VK_FORMAT_D32_SFLOAT_S8_UINT) {
        vk_taa_zkeep_snap();   /* D24: the snapshot path */
        return;
    }
    vk_eng_obj* z = vk_eng_get(s_taa.zkey, VK_ENG_DEPTH);
    if (!z) return;
    u32 fw = vk_osx(z, vk_lw(z)), fh = vk_osy(z, vk_lh(z));
    if (fw > z->w) fw = z->w;
    if (fh > z->h) fh = z->h;
    const u32 w = s_taa.zvw && s_taa.zvw < fw ? s_taa.zvw : fw, h = s_taa.zvh && s_taa.zvh < fh ? s_taa.zvh : fh;
    if (!w || !h) return;
    vk_eng_obj* t = s_taa.ztex ? vk_eng_get(s_taa.ztex, VK_ENG_TEXTURE) : NULL;
    if (!t || t->w != w || t->h != h || t->fmt != VK_FORMAT_R32_SFLOAT) {
        if (t) { const u32 old = s_taa.ztex; s_taa.ztex = 0; vk_eng_release(NULL, old); }
        const u32 hd = vk_eng_alloc();
        if (!hd) return;
        if (!(z = vk_eng_get(s_taa.zkey, VK_ENG_DEPTH))) return;
        t = &s_eobj[hd];
        if (vk_create_image(&t->im, VK_FORMAT_R32_SFLOAT, w, h, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT)) {
            vk_destroy_image(&t->im); memset(t, 0, sizeof *t); return;
        }
        t->kind = VK_ENG_TEXTURE; t->fmt = VK_FORMAT_R32_SFLOAT; t->bpp = 4; t->w = w; t->h = h;
        t->lw = vk_lw(z); t->lh = vk_lh(z);
        s_taa.ztex = hd;
        VK_LOG("engine: TAA scene depth %ux%u of %ux%u, kept for the history pass%c", w, h, fw, fh, 10);
        if (vk_begin()) return;
        vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
        if (vk_defer()) return;
    }
    if (vk_depth_transfer_buffer((VkDeviceSize)w * h * 4u)) return;
    const VkBuffer scratch = s_vk.depth_transfer.buf;
    vk_bt_end_pass();
    if (!(z = vk_eng_get(s_taa.zkey, VK_ENG_DEPTH))) return;
    vk_st_read(z);
    if (vk_begin_only(s_taa.zkey)) return;
    vk_barrier_image(z->im.img, s_vk.eng_depth_aspect, VK_IMAGE_LAYOUT_GENERAL);
    vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    const VkBufferImageCopy out = { .imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 },
                                    .imageExtent = { w, h, 1 } };
    pvkCmdCopyImageToBuffer(s_vk.cmd, z->im.img, VK_IMAGE_LAYOUT_GENERAL, scratch, 1, &out);
    const VkBufferMemoryBarrier bb = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = scratch, .offset = 0, .size = VK_WHOLE_SIZE };
    pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 0, NULL, 1, &bb, 0, NULL);
    const VkBufferImageCopy in = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                                   .imageExtent = { w, h, 1 } };
    pvkCmdCopyBufferToImage(s_vk.cmd, scratch, t->im.img, VK_IMAGE_LAYOUT_GENERAL, 1, &in);
    if (vk_defer()) return;
    s_taa.zbest = s_taa.zdraws; s_taa.zkept = s_taa.frame;
}

/* The frame inputs a replacement pixel program declares (P->fx), for a draw into colour
 * target `color` with depth `depth` (0: none of its own) through framebuffer `fb`: copies
 * of both as they are now, taken outside the pass. Taken once for the open pass (the
 * draws of a particle pass share them; the copies end the pass, so the first of them
 * starts a new one) and again after any pass break. A depth read takes a forced copy,
 * as a feedback read does (vk_eng_zfeedback): the pass still has the depth attached. */
static void vk_fx_inputs(u32 need, u32 color, u32 depth, VkFramebuffer fb)
{
    vk_eng_obj* z = depth ? vk_eng_get(depth, VK_ENG_DEPTH) : NULL;
    rsx_fx_plan_t p;
    rsx_fx_plan(need, z ? depth : 0u, z ? z->surface : 0u, s_bt.in_pass, (uint64_t)(uintptr_t)fb, &p);
    if (p.done) return;
    u32 d = p.reuse_depth, c = 0;
    if (p.copy_depth) {
        const u32 lw = vk_lw(z), lh = vk_lh(z);
        s_zcopy_force = 1;
        d = vk_eng_depth_snapshot_sized(NULL, depth, lw, lh, lw, lh);
        s_zcopy_force = 0;
    }
    if (p.copy_color) {
        vk_eng_obj* o = vk_eng_get(color, VK_ENG_COLOR);
        if (o) c = vk_eng_color_snapshot(NULL, color, vk_lw(o), vk_lh(o));
    }
    u32 bound[2];
    if (rsx_fx_taken(&p, need, depth, d, c, (uint64_t)(uintptr_t)fb, bound)) {
        s_fx.depth = bound[0]; s_fx.color = bound[1]; s_e2.tex_dirty = 1;
    }
    if (p.copy_depth || p.copy_color) {
        unsigned long long n[2];
        rsx_fx_counts(n);
        if (!(n[0] & (n[0] - 1)))   /* 1st, 2nd, 4th, ... */
            VK_LOG("engine: frame inputs for a replacement program (%s%s), %llu copies, %llu depth copies reused%c",
                   d ? "depth" : "", c ? (d ? " and colour" : "colour") : "", n[0], n[1], 10);
    }
}

/* A draw that adds to or reads the flash lights (P->fx & VK_FX_LIGHTS). The first one after
 * a present turns the frame: the open frame's tiles go into the history ring with the time,
 * and are zeroed for this frame's particles; the header gets the frame count and time.
 * Transfers outside the pass, ordered by full barriers: one pass break a frame. */
static void vk_fxl_draw(void)
{
    if (!s_bt.ready || !s_vk.fx_lights.buf || !rsx_fx_lights_pending()) return;
    if (vk_begin_only(0)) return;
    const VkBuffer b = s_vk.fx_lights.buf;
    rsx_fx_turn_t t;
    if (!rsx_fx_lights_turn(&t)) return;
    if (t.zero) { pvkCmdFillBuffer(s_vk.cmd, b, 0, VK_WHOLE_SIZE, 0u); vk_full_barrier(); }
    {
        const u32 slot = t.slot;
        const u32 now = rsx_fx_now_ms((u32)SDL_GetTicks());   /* a replay's recorded clock */
        const VkBufferCopy cp = { 16u, slot + 32u, 256u /* tiles */ };
        pvkCmdCopyBuffer(s_vk.cmd, b, b, 1, &cp);
        const u32 stamp[8] = { now, 0, 0, 0, 0, 0, 0, 0 };
        pvkCmdUpdateBuffer(s_vk.cmd, b, slot, sizeof stamp, stamp);
        vk_full_barrier();
        pvkCmdFillBuffer(s_vk.cmd, b, 16u, 256u /* tiles */, 0u);
        pvkCmdFillBuffer(s_vk.cmd, b, 2832u, 512u /* emissive lights */, 0u);
        const u32 hdr[2] = { t.frame, now };
        pvkCmdUpdateBuffer(s_vk.cmd, b, 0, sizeof hdr, hdr);
        /* Contacts a game set for this frame (frame_fx::set_contacts): at least the header,
         * so last frame's go when none are set. */
        u32 cb[1040u / 4u], at = 0;
        const u32 cn = rsx_fx_contacts((u8*)cb, sizeof cb, &at);
        if (cn) pvkCmdUpdateBuffer(s_vk.cmd, b, at, cn, cb);
    }
    vk_full_barrier();
    (void)vk_defer();
}

/* Per-object motion (rsx::velocity). A velocity twin is about to draw: the frame's first clears
 * the pixels (to 0xFFFFFFFF, "nothing wrote it") and writes the header (width, height, frame,
 * valid), outside the pass like the flash lights' turn, after every read so far (this frame's
 * readers and last frame's); a later twin after a reader waits for its reads. The bookkeeping
 * moves only once that is recorded. 0 when the buffer has no pixels yet or nothing could be
 * recorded (the draw keeps its plain pipeline). */
static int vk_vel_write(void)
{
    if (!s_vel.w || !s_vel.h || !s_vel.buf.buf) return 0;
    const int wk = rsx_velocity_write_needs();
    if (wk) {
        if (vk_begin_only(0)) return 0;
        vk_full_barrier();   /* the reads so far go before this write */
        if (wk == 1) {
            const u32 hdr[4] = { s_vel.w, s_vel.h, rsx_velocity_frame(), 1u };
            pvkCmdFillBuffer(s_vk.cmd, s_vel.buf.buf, 16u, (VkDeviceSize)s_vel.w * s_vel.h * 4u, 0xFFFFFFFFu);
            pvkCmdUpdateBuffer(s_vk.cmd, s_vel.buf.buf, 0, sizeof hdr, hdr);
            vk_full_barrier();
        }
        (void)vk_defer();
    }
    rsx_velocity_wrote();
    return 1;
}
/* A program that reads the buffer is about to draw: a barrier after the twins that stored since
 * the last one, or (none drew yet this frame) the header marked invalid so the reader falls back,
 * after last frame's reads of it. The bookkeeping moves only once that is recorded. */
static void vk_vel_read(void)
{
    if (!s_vel.buf.buf) return;
    const u32 r = rsx_velocity_read_needs();
    if (r) {
        if (vk_begin_only(0)) return;
        if (r == 2u) {
            const u32 off = 0u;
            vk_full_barrier();
            pvkCmdUpdateBuffer(s_vk.cmd, s_vel.buf.buf, 12u, sizeof off, &off);
        }
        vk_full_barrier();
        (void)vk_defer();
    }
    rsx_velocity_did_read();
}
/* The frame was presented: the buffer takes the size of the largest target twins drew into
 * (rsx::velocity). The old buffer stays alive until shutdown: batches recorded or in flight
 * may still name it, and sizes change only with the internal resolution. */
static void vk_vel_resize(void)
{
    u32 w = 0, h = 0;
    if (!rsx_velocity_presented(&w, &h) || !w || !h) return;
    if (s_vel.n_old >= sizeof s_vel.old / sizeof s_vel.old[0]) { rsx_velocity_sized(s_vel.w, s_vel.h); return; }
    vk_buffer nb; memset(&nb, 0, sizeof nb);
    if (vk_create_device_buffer(&nb, 16u + (VkDeviceSize)w * h * 4u,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
        VK_LOG("velocity: no %ux%u buffer; per-object motion stays off%c", w, h, 10);
        rsx_velocity_sized(s_vel.w, s_vel.h);
        return;
    }
    if (s_vel.buf.buf) s_vel.old[s_vel.n_old++] = s_vel.buf;
    s_vel.buf = nb; s_vel.w = w; s_vel.h = h;
    rsx_velocity_sized(w, h);
    s_eobj_gen++;   /* descriptor sets naming the old buffer go */
    VK_LOG("velocity: %ux%u buffer for per-object motion%c", w, h, 10);
}
/* The frame was presented: the buffer's size for the next frame (vk_vel_resize), then, while
 * twins are wanted, the next frame's clear and header recorded here, before the present's own
 * blit and outside any render pass, between barriers (this frame's reads go first, the next
 * frame's twins and readers after). The first twin then records nothing first, where it used to
 * end the scene's render pass mid-frame for the clear (a tile store and reload of the 2x
 * targets). A frame with no twin reads EMPTY pixels: the readers' camera fallback, as the
 * invalid header gave. */
static void vk_vel_presented(void)
{
    vk_vel_resize();
    if (!s_vel.w || !s_vel.h || !s_vel.buf.buf || !rsx_velocity_wanted()) return;
    if (vk_begin_only(0)) return;
    vk_full_barrier();
    const u32 hdr[4] = { s_vel.w, s_vel.h, rsx_velocity_frame(), 1u };
    pvkCmdFillBuffer(s_vk.cmd, s_vel.buf.buf, 16u, (VkDeviceSize)s_vel.w * s_vel.h * 4u, 0xFFFFFFFFu);
    pvkCmdUpdateBuffer(s_vk.cmd, s_vel.buf.buf, 0, sizeof hdr, hdr);
    vk_full_barrier();
    (void)vk_defer();
    rsx_velocity_cleared_early();
}

static u32 s_draw_geom;          /* vk_eng_draw_cached's block for the vk_eng_draw it calls */
#if VK_RT
/* A draw with a ray tracing pipeline, before vk_eng_draw_batched draws it:
 * a capturing draw hands its triangles to Rust and says where they go; a
 * tracing one draws its request pass, waits for the GPU and has Rust trace,
 * then says to read the result. Either way it leaves s_rt_pc for the draw. */
static void vk_rt_draw(vk_eng_pipe* P, rsx_topology topology, VkPipeline pipe, VkRenderPass rp, VkFramebuffer fb,
                       u32 w, u32 h, u32 n, const void* vertices, VkDeviceSize vbytes,
                       const u32* indices, u32 index_count, u32 vertex_count)
{
    (void)pipe;
    memset(&s_rt_pc, 0, sizeof s_rt_pc);
    s_rt_push = 1;
    /* Water or glass in a scene drawn at two samples a pixel: the exchange is indexed by the
     * light passes' pixels, half as many a row, so it stays mode 0 (the game's look). */
    if (P->rt_gx && s_rt.ok) {
        const vk_eng_obj* t = vk_eng_get(s_eng_bound.rt[0], VK_ENG_COLOR);
        if (t && rsx_msaa_is_wide(vk_lw(t), vk_lh(t))) return;
    }
    const int live = ph_rt_enabled() && vk_rt_ensure(w, h) == 0;
    if (!s_rt.ok) { s_rt_push = 0; return; }   /* lost its buffers: set 1 is gone */
    if (!live) return;
    /* A draw that only reads and writes the GI exchange (water, glass): this frame's half and
     * the target's size, mode 3, no bit (it files nothing) and no request pass. Without the late
     * trace, or before the timeline is up, it stays mode 0 and keeps the game's look. */
    if (P->rt_gx) {
        if (!vk_rt_late() || !(s_rt_tl_sem || s_rt.native)) return;
        const u32 half = vk_rt_half();
        s_rt_pc.mode = 3; s_rt_pc.bit = 32u; s_rt_pc.width = w; s_rt_pc.height = h; s_rt_pc.cap = 0;
        s_rt_pc.on = vk_rt_step(); s_rt_pc.base = (int32_t)(s_rt.late_half ? half : 0u); s_rt_pc.pad = half;
        s_rt_pc.list = s_rt.vis_px * 3u;   /* a lit program reading a light list's shadows (rsx::rt::list) */
        return;
    }
    /* A cluster cut (draw_cached_ranges) isn't captured: its block holds every
     * level, and ray tracing takes the mesh's proxy instead. */
    if (P->rt_cap && !s_draw_ranges) {
        if (topology != RSX_TOPOLOGY_TRIANGLES && topology != RSX_TOPOLOGY_TRIANGLE_STRIP) return;
        /* The draw's indices as its vertex indices (gl_VertexIndex): the
         * geometry block's own, or the draw's (16-bit big-endian ones
         * swapped), plus a cached draw's base vertex. */
        const u32* idx = NULL;
        u32* tmp = NULL;
        if (index_count) {
            if (s_draw_geom && !s_draw_geom_vi) {
                const VkDeviceSize mask = (1ull << VK_GEO_CHUNK_LOG2) - 1u;
                rsx_geo_blk gb;
                if (s_geo_heap && rsx_geo_heap_lookup(s_geo_heap, s_draw_geom, &gb))
                    idx = (const u32*)(const void*)((const u8*)s_geo_chunk[gb.ioff >> VK_GEO_CHUNK_LOG2].ptr + (gb.ioff & mask));
            } else if (indices && (s_draw_i16 || s_draw_vofs)) {
                tmp = (u32*)malloc((size_t)index_count * 4u);
                if (!tmp) return;
                for (u32 i = 0; i < index_count; i++) {
                    const u32 v = s_draw_i16 ? (u32)(((const u8*)indices)[2u * i] << 8 | ((const u8*)indices)[2u * i + 1u])
                                             : indices[i];
                    tmp[i] = (u32)((int)v + s_draw_vofs);
                }
                idx = tmp;
            } else idx = indices;
            if (!idx) return;
        }
        u32 got[3];
        /* The twin without the capture, if it is built (never waited for). */
        VkPipeline plain = VK_NULL_HANDLE;
        if (P->rt_plain && s_epipe[P->rt_plain - 1].used && !P->tm_units) {
            s_tm_nowait = 1;
            plain = vk_eng_variant(&s_epipe[P->rt_plain - 1], (u32)topology - 1u);
            s_tm_nowait = 0;
        }
        const int ok = ph_rt_capture(vertex_count, idx, idx ? index_count : 0,
                                     topology == RSX_TOPOLOGY_TRIANGLE_STRIP, s_eng_bound.depth,
                                     (s_e2.tex_mask & 1u) ? s_e2.tex[0] : 0u, plain != VK_NULL_HANDLE, got);
        /* The first vertex the draw runs, which stores the draw's matrices: vertex 0 never runs
         * when the indices skip it (a culled draw rebased onto a shared vertex block). */
        u32 first = 0;   /* only a captured draw uses it: the scan is the draw's whole index list */
        if (ok == 1 && idx && index_count) { first = idx[0]; for (u32 i = 1; i < index_count; i++) if (idx[i] < first) first = idx[i]; }
        free(tmp);
        if (ok == 2) { s_rt_plain_pipe = plain; s_rt_push = 0; return; }
        if (!ok) return;
        const float fs = s_e2.fb_sc > 0.0f ? s_e2.fb_sc : s_rsx;
        const float fsy = s_e2.fb_sc > 0.0f ? s_e2.fb_sc : s_rsy;
        float vp[4] = { 0.0f, 0.0f, (float)w, (float)h };
        if (s_e2.have_vp && s_e2.vp[2] > 0.0f && s_e2.vp[3] > 0.0f) {   /* as vk_eng_set_dynamic */
            vp[0] = s_e2.vp[0] * fs; vp[1] = s_e2.vp[1] * fsy; vp[2] = s_e2.vp[2] * fs; vp[3] = s_e2.vp[3] * fsy;
        }
        memcpy(s_rt_pc.vp, vp, sizeof vp);
        s_rt_pc.base = (int32_t)got[0];
        s_rt_pc.on = 1;
        s_rt_pc.scale = ph_rt_scale();
        s_rt_pc.pad = ph_rt_xform_slot();   /* world-mode capture: where the frame's transform goes */
        s_rt_pc.bit = got[2];               /* and this draw's model matrix */
        s_rt_pc.width = first;              /* stored by the draw's first vertex (capture draws trace nothing) */
        s_rt_pc.cap = vertex_count;         /* its slots: a larger vertex index stores nothing */
        return;
    }
    /* A ray every PH_RT_STEP pixels each way (1..8; 2, half resolution, by default), the
     * light shaders blending the rest; a tag (1..255) per traced draw marks the pixels it filed. */
    const u32 step = vk_rt_step();
    static u32 tag;
    if (vk_rt_late()) {
        /* One draw: it files its rays for this frame's trace and reads the last one's. */
        if (s_rt.late_k >= 32u || !(s_rt_tl_sem || s_rt.native)) { s_rt_lights[1]++; return; }   /* mode 0: the raster shadows */
        const u32 half = vk_rt_half();
        s_rt_pc.list = s_rt.vis_px * 3u;   /* the light-list page, after the draw page (rsx::rt::list) */
        const u32 bit = vk_rt_late_keyed() ? ph_rt_late_bit(P->fs_hash) : s_rt.late_k;
        if (bit >= 32u) { s_rt_lights[1]++; return; }                        /* no bit free: the raster shadows */
        s_rt.late_k++;
        s_rt_lights[0]++;
        s_rt_pc.mode = 3; s_rt_pc.bit = bit; s_rt_pc.width = w; s_rt_pc.height = h; s_rt_pc.cap = s_rt.req_cap;
        s_rt_pc.on = step; s_rt_pc.base = (int32_t)(s_rt.late_half ? half : 0u); s_rt_pc.pad = half;
        return;
    }
    /* A tracing draw: its request pass (as P's draw would pick its pipeline). */
    vk_eng_pipe* R = P->rt_req ? &s_epipe[P->rt_req - 1] : NULL;
    VkPipeline rpipe = (R && R->used) ? vk_eng_variant(R, (u32)topology - 1u) : VK_NULL_HANDLE;
    if (rpipe && R->tm_units) {
        vk_eng_pipe* Q = vk_tm_pick(R);
        s_tm_nowait = 1;
        const VkPipeline q = Q ? vk_eng_variant(Q, (u32)topology - 1u) : VK_NULL_HANDLE;
        s_tm_nowait = 0;
        if (q) rpipe = q;
    }
    if (!rpipe) { s_rt_lights[1]++; return; }    /* not built yet: the raster shadows this time */
    s_rt_lights[0]++;
    tag = tag % 255u + 1u;
    s_rt_pc.mode = 1; s_rt_pc.bit = 0; s_rt_pc.width = w; s_rt_pc.height = h; s_rt_pc.cap = s_rt.req_cap;
    s_rt_pc.on = step; s_rt_pc.base = (int32_t)tag;
    vk_eng_draw_batched(rpipe, rp, fb, w, h, n, vertices, vbytes, indices, index_count, vertex_count, s_draw_geom);
    if (s_rt_tl_sem) {
        /* The request submit signals v; the trace waits for it and signals v + 1,
         * which the next submit (this draw's) waits for. Nothing waits on the CPU. */
        if (!s_bt.recording) { s_rt_pc.mode = 0; return; }
        const uint64_t v = s_rt.tl_val + 1;
        s_rt_tl_sig = v;
        vk_bt_submit(0, VK_NULL_HANDLE, VK_NULL_HANDLE);
        s_rt.tl_val = v;
        if (!ph_rt_vk_trace(v, v + 1)) { s_rt_pc.mode = 0; return; }   /* not committed: nothing to wait for */
        s_rt.tl_val = v + 1;
        s_rt_tl_wait = v + 1;
    } else {
        vk_bt_submit(1, VK_NULL_HANDLE, VK_NULL_HANDLE);
        ph_rt_vk_trace(0, 0);
    }
    s_rt_pc.mode = 2;
    s_rt_pc.pad = s_rt.vis_px * 2u;   /* the visibility buffer's words, which the blend bounds its reads by (not GetDimensions: wrong through MoltenVK) */
    s_rt_push = 1;
}
#endif
static void vk_eng_draw(void* user, rsx_topology topology, const void* vertices, u32 vertex_count,
                        u32 stride, const u32* indices, u32 index_count)
{
    (void)user;
    if (!s_e2.pipeline || !vertices || !vertex_count || !stride) { VK_DRAW_EXIT(0); return; }
    if (topology < RSX_TOPOLOGY_POINTS || topology > RSX_TOPOLOGY_TRIANGLE_STRIP) { VK_DRAW_EXIT(1); return; }
    vk_eng_pipe* P = &s_epipe[s_e2.pipeline - 1];
    if (!P->used || stride != P->stride) { VK_DRAW_EXIT(2); return; }
    s_pt_vs = P->vs_hash; s_pt_fs = P->fs_hash;   /* RSX_GPU_PASSES: the draw's programs */

    /* Targets: every member of a set is target A's size (engine contract). */
    const u32 n = s_eng_bound.nrt;
    if (n < 1 || n != P->rt_count) {
        if (!(s_e2.warned & 16u)) { VK_LOG("engine: draw with %u colour targets for a %u-target pipeline skipped\n", n, P->rt_count); s_e2.warned |= 16u; }
        VK_DRAW_EXIT(3);
        return;
    }
    /* Read without giving it an image: a depth-only pass into a shadow map never uses it. */
    vk_eng_obj* rt0 = s_eng_bound.rt[0] && s_eng_bound.rt[0] < VK_ENG_MAX_OBJ ? &s_eobj[s_eng_bound.rt[0]] : NULL;
    if (!rt0 || rt0->kind != VK_ENG_COLOR) { VK_DRAW_EXIT(4); return; }
    for (u32 i = 1; i < n; i++)
        if (!vk_eng_get(s_eng_bound.rt[i], VK_ENG_COLOR)) { VK_DRAW_EXIT(4); return; }
    /* The bound targets' format must be the one the pipeline was built for. */
    const int fi = vk_eng_rt_fi(rt0->fmt);
    if (fi < 0 || (u32)fi != P->rt_fi) {
        if (!(s_e2.warned & 256u)) { VK_LOG("engine: draw into a colour format its pipeline was not built for; skipped\n"); s_e2.warned |= 256u; }
        VK_DRAW_EXIT(3);
        return;
    }
    u32 w = rt0->w, h = rt0->h, fbw = w, fbh = h, zrt = 0;
    const u32* rts = s_eng_bound.rt;
    vk_eng_obj* zo = vk_eng_get(s_eng_bound.depth, VK_ENG_DEPTH);
    s_e2.fb_sc = 0.0f;
    if (zo && zo->sc > 0.0f) {
        /* A shadow map (APH_SHADOW_RES): a depth-only pass draws at its
         * scale, the guest's area of the pass's colour target over it. */
        if (n == 1 && !P->rs.color_mask && !P->wpos)
            zrt = vk_eng_zonly_color((u32)fi, rt0->fmt, zo->w, zo->h);
        if (zrt) {
            w = vk_osx(zo, vk_lw(rt0)); h = vk_osy(zo, vk_lh(rt0));
            if (w > zo->w) w = zo->w;
            if (h > zo->h) h = zo->h;
            fbw = zo->w; fbh = zo->h;
            rts = &zrt;
            s_e2.fb_sc = zo->sc;
        } else if (P->rs.depth_test || P->rs.stencil_enable) {
            vk_eng_depth_demote(s_eng_bound.depth, P->rs.color_mask, n, P->wpos);
        }
        /* Neither depth nor stencil test: the pass never touches the buffer
         * (A Crack in Time leaves its zeta on the sun map's address while it
         * draws a 256x176 bloom level there), so the scratch depth stands in. */
    } else if (n == 1 && !P->rs.color_mask && !P->wpos && rt0->lazy && rsx_zonly_scene_on()) {
        /* The same stand-in for a depth-only pass at the scene's scale while its colour
         * target has no image: a shadow map that isn't a power of two, or one past the memory
         * cap. vk_eng_get gave each an image nothing draws into (5 MB at 2x for 544x544), one
         * per address the game's pool moves a map to, and the engine counts a target nothing
         * has drawn into as no bytes, so no budget let them go (RACiT 0032c5f,
         * RACACIT_ZONLY_SCENE). RSX_ENG_ZONLY_SCENE=0: only for maps at their own scale. */
        zrt = vk_eng_zonly_color((u32)fi, rt0->fmt, w, h);
        if (zrt) rts = &zrt;
    }
    if (!zrt && !vk_eng_get(s_eng_bound.rt[0], VK_ENG_COLOR)) { VK_DRAW_EXIT(4); return; }
    /* A depth target is bound only at the scale the pass draws at (a shadow
     * map whose demotion failed falls back to the scratch depth). */
    VkImageView dview = (zo && zo->sc == s_e2.fb_sc && zo->w >= w && zo->h >= h) ? zo->im.view
                                                                               : vk_eng_scratch_depth(w, h);
    if (!dview) { VK_DRAW_EXIT(5); return; }
    u32 dkey = (zo && dview == zo->im.view) ? s_eng_bound.depth : 0xFFFFFFFFu;

    VkPipeline pipe = vk_eng_variant(P, (u32)topology - 1u);
    /* This draw's texture modes, specialised: once that pipeline is built. */
    if (pipe && P->tm_units) {
        vk_eng_pipe* Q = vk_tm_pick(P);
        s_tm_nowait = 1;
        const VkPipeline q = Q ? vk_eng_variant(Q, (u32)topology - 1u) : VK_NULL_HANDLE;
        s_tm_nowait = 0;
        if (q) { pipe = q; s_pt_fs = Q->fs_hash; }
    }
    s_e2.blend_c_on = vk_rs_blend_const(&P->rs);
    VkRenderPass rp = zrt ? vk_eng_render_pass_zonly((u32)fi) : vk_eng_render_pass(n, (u32)fi);
    /* A draw that tests neither depth nor stencil leaves the zeta as it is: unless
     * the open pass already has it, its pass takes the scratch depth instead, which
     * is neither loaded nor stored (vk_eng_draw_batched). */
    u32 zfree = 0;
    if (!zrt && dkey != 0xFFFFFFFFu && !P->rs.depth_test && !P->rs.stencil_enable && vk_zfree_on() &&
        !vk_zfree_vetoed(rts, n)) {
        VkImageView sview = vk_eng_zfree_depth(w, h);
        VkFramebuffer real = sview ? vk_eng_framebuffer(rp, rts, n, dview, dkey, fbw, fbh) : VK_NULL_HANDLE;
        if (sview && !(s_bt.in_pass && s_bt.fb == real)) { dview = sview; dkey = 0xFFFFFFFEu; zfree = 1; }
    }
    VkFramebuffer fb = vk_eng_framebuffer(rp, rts, n, dview, dkey, fbw, fbh);
    if (!pipe || !rp || !fb) { VK_DRAW_EXIT(6); return; }

    const VkDeviceSize vbytes = (VkDeviceSize)vertex_count * stride;
    /* Its targets, for the clears waiting for this pass and the pass stats. */
    s_nx.n = n; s_nx.fi = (u32)fi; s_nx.zonly = zrt != 0; s_nx.zfree = zfree;
    for (u32 i = 0; i < n; i++) s_nx.att[i] = rts[i];
    s_nx.att[n] = dkey >= 0xFFFFFFFEu ? 0 : dkey;
    if (P->rs.stencil_enable) vk_sten_use(s_nx.att[n]);
    /* A target this draw samples must have its waiting clear done first. */
    if (s_npclr || s_ts_ns > 0.0)
        for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++) {
            u32 t = ((s_e2.tex_mask >> u) & 1u) ? s_e2.tex[u] : 0;
            if (!t || t >= VK_ENG_MAX_OBJ) continue;
            if (s_eobj[t].kind == VK_ENG_VIEW) t = s_eobj[t].surface;
            else if (s_eobj[t].kind == VK_ENG_TEXTURE && s_eobj[t].zsrc) t = s_eobj[t].zsrc;
            if (!t || t >= VK_ENG_MAX_OBJ || (s_eobj[t].kind != VK_ENG_COLOR && s_eobj[t].kind != VK_ENG_DEPTH)) continue;
            if (s_eobj[t].pclr) vk_pclr_flush(t, __LINE__);
            vk_st_read(&s_eobj[t]);
        }
    VK_DRAW_EXIT(s_bt.ready ? 7 : 8);
    /* A depth write ends the frame inputs' depth copy of that target. */
    if (P->rs.depth_test && P->rs.depth_write && dkey < 0xFFFFFFFEu) {
        rsx_fx_depth_written(dkey);
        /* The scene depth for this frame's history pass: the largest depth target drawn with the
         * history's shape (not a square shadow map). */
        if (s_taa.on) {
            if (s_taa.zframe != s_taa.frame) {
                s_taa.zframe = s_taa.frame; s_taa.zkey = 0; s_taa.zarea = 0; s_taa.zdraws = 0; s_taa.zbest = 0;
            }
            if (dkey == s_taa.zkey) s_taa.zdraws++;
            else {
                const vk_eng_obj* z = vk_eng_get(dkey, VK_ENG_DEPTH);
                const vk_eng_obj* ht = s_taa.tex ? vk_eng_get(s_taa.tex, VK_ENG_TEXTURE) : NULL;
                const double zw = z ? (double)z->w * (ht ? ht->h : 0u) : 0.0, hw = z && ht ? (double)z->h * ht->w : 0.0;
                const u32 a = z && hw > 0.0 && fabs(zw - hw) <= 0.02 * hw ? vk_lw(z) * vk_lh(z) : 0u;
                if (a > s_taa.zarea) { s_taa.zkey = dkey; s_taa.zarea = a; s_taa.zdraws = 1; s_taa.zbest = 0; s_taa.zvw = s_taa.zvh = 0; }
            }
            if (dkey == s_taa.zkey) {
                const float fs = s_e2.fb_sc > 0.0f ? s_e2.fb_sc : s_rsx, fsy = s_e2.fb_sc > 0.0f ? s_e2.fb_sc : s_rsy;
                const u32 vw = s_e2.have_vp && s_e2.vp[2] > 0.0f ? (u32)((s_e2.vp[0] + s_e2.vp[2]) * fs + 0.5f) : 0xFFFFFFFFu;
                const u32 vh = s_e2.have_vp && s_e2.vp[3] > 0.0f ? (u32)((s_e2.vp[1] + s_e2.vp[3]) * fsy + 0.5f) : 0xFFFFFFFFu;
                if (vw > s_taa.zvw) s_taa.zvw = vw;
                if (vh > s_taa.zvh) s_taa.zvh = vh;
            }
        }
    }
    if (s_bt.ready) {
        /* A depth read in place that is this draw's own attachment: the copy, for this draw. */
        u32 fbk = 0, fbk_was[RSX_BE_MAX_TEXTURES];
        if (dkey < 0xFFFFFFFEu)
            for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++) {
                const u32 t = ((s_e2.tex_mask >> u) & 1u) ? s_e2.tex[u] : 0;
                if (!t || t >= VK_ENG_MAX_OBJ || s_eobj[t].kind != VK_ENG_TEXTURE || s_eobj[t].zsrc != dkey) continue;
                const u32 c = vk_eng_zfeedback(dkey);
                if (c) { fbk_was[u] = t; fbk |= 1u << u; s_e2.tex[u] = c; s_e2.tex_dirty = 1; }
            }
        if ((P->fx & VK_FX_LIGHTS) && !zrt) vk_fxl_draw();
        if ((P->fx & (VK_FX_DEPTH | VK_FX_COLOR)) && !zrt)
            vk_fx_inputs(P->fx & (VK_FX_DEPTH | VK_FX_COLOR), rts[0], dkey < 0xFFFFFFFEu ? dkey : 0, fb);
        /* The half-resolution passes' result on the colour input's binding, for this draw. */
        u32 fh_was = 0, fz_was = 0;
        int fz = 0;
        const u32 fh = (P->fxh && !zrt) ? vk_fh_draw() : 0u;
        if (fh) { fh_was = s_fx.color; s_fx.color = fh; s_e2.tex_dirty = 1; }
        /* P->keep: the first kept unit + 1 in its low byte, the second's in the next. */
        { const u32 k1 = P->keep & 0xFFu, k2 = (P->keep >> 8) & 0xFFu;
          if (k1 && ((s_e2.tex_mask >> (k1 - 1u)) & 1u) && s_fx.kept != s_e2.tex[k1 - 1u] &&
              rsx_fx_keep(s_e2.tex[k1 - 1u])) { s_fx.kept = s_e2.tex[k1 - 1u]; s_e2.tex_dirty = 1; }
          if (k2 && ((s_e2.tex_mask >> (k2 - 1u)) & 1u) && s_fx.kept2 != s_e2.tex[k2 - 1u]) {
              s_fx.kept2 = s_e2.tex[k2 - 1u]; s_e2.tex_dirty = 1; } }
        /* rsx_history: last frame's save, if it matches this target (else the dummy). */
        const int hist = (P->fx & VK_FX_HISTORY) && !zrt;
        /* The pass stores next frame's history itself (rsx_history_out) where it can. */
        /* Only the frame's first temporal draw, and only one that covers its whole target: a second
         * would store over the image the first just read, and a partial one would leave the rest
         * of next frame's history two frames old. Those copy their target, as before. */
        const u32 hout = hist && (P->fx & VK_FX_HISTORY_OUT) && !s_taa.wrote && vk_taa_covers(w, h)
                             ? vk_taa_out(rts[0]) : 0u;
        if (hist && s_fx.hout != hout) { s_fx.hout = hout; s_e2.tex_dirty = 1; }
        /* With HDR output, the final pass stores its pre-HUD picture and highlights (VK_FX_HDR_GAIN). */
        const u32 hgain = (P->fx & VK_FX_HDR_GAIN) && !zrt && s_vk.sc_out ? vk_hdr_gain_img(rts[0]) : 0u;
        if ((P->fx & VK_FX_HDR_GAIN) && s_fx.hgain != hgain) { s_fx.hgain = hgain; s_e2.tex_dirty = 1; }
        if (hist) {
            const vk_eng_obj* ht = s_taa.tex ? vk_eng_get(s_taa.tex, VK_ENG_TEXTURE) : NULL;
            const vk_eng_obj* ct = vk_eng_get(rts[0], VK_ENG_COLOR);
            const u32 hv = (ht && ct && ht->w == ct->w && ht->h == ct->h && s_taa.read_frame + 1u == s_taa.frame) ? s_taa.tex : 0u;
            if (s_fx.hist != hv) { s_fx.hist = hv; s_e2.tex_dirty = 1; }
            /* A history pass has no depth of its own: rsx_scene_depth is the frame's scene depth
             * (a copy, for reprojecting each pixel by its distance). */
            if ((P->fx & VK_FX_DEPTH) && hv) {
                vk_taa_zkeep();
                if (s_taa.zkept == s_taa.frame && s_taa.ztex && s_fx.depth != s_taa.ztex) {
                    fz_was = s_fx.depth; fz = 1; s_fx.depth = s_taa.ztex; s_e2.tex_dirty = 1;
                }
            }
        }
        /* The scene's draws (depth-tested; depth-only ones too, so a depth pre-pass and its colour
         * pass still meet) take this frame's jitter; not the history
         * pass's own target, where the HUD draws after it. */
        const int jit = s_taa.on && P->rs.depth_test && !hist && rts[0] != s_taa.rt;
        s_e2.jx = jit ? s_taa.jx : 0.0f; s_e2.jy = jit ? s_taa.jy : 0.0f;
        s_draw_vneed = P->vneed;
        /* Per-object motion (rsx::velocity): a scene draw that moved since last frame draws with
         * its pipeline's velocity twin, which also writes where its pixels were; a blur pass
         * reading rsx_velocity waits for those writes. */
        s_draw_vprev = NULL; s_draw_vprev_bytes = 0;
        if (P->vel && !zrt && dkey < 0xFFFFFFFEu && s_e2.vs_src && s_e2.vs_bytes == VK_VP_BLOCK) {
            vk_eng_pipe* V = &s_epipe[P->vel - 1];
            u64 key = 1469598103934665603ull;
            key = (key ^ s_e2.pipeline) * 1099511628211ull;
            key = (key ^ s_draw_geom) * 1099511628211ull;
            key = (key ^ vertex_count) * 1099511628211ull;
            key = (key ^ index_count) * 1099511628211ull;
            const u8* prev = NULL; u32 prev_bytes = 0;
            if (V->used && rsx_velocity_draw(key, s_e2.vs_src, VK_VP_BLOCK, V->vel_top, w, h, &prev, &prev_bytes)) {
                s_tm_nowait = 1;   /* still building: this draw keeps the plain pipeline */
                const VkPipeline vp = vk_eng_variant(V, (u32)topology - 1u);
                s_tm_nowait = 0;
                if (vp && vk_vel_write()) {
                    pipe = vp; s_pt_vs = V->vs_hash; s_pt_fs = V->fs_hash;
                    s_draw_vneed = V->vneed;
                    s_draw_vprev = prev; s_draw_vprev_bytes = prev_bytes;
                }
            }
        }
        if (P->vel_reader && !zrt) vk_vel_read();
#if VK_RT
        if ((P->rt_cap || P->rt_trace || P->rt_gx) && s_rt.ok)
            vk_rt_draw(P, topology, pipe, rp, fb, w, h, n, vertices, vbytes, indices, index_count, vertex_count);
        if (s_rt_plain_pipe) { pipe = s_rt_plain_pipe; s_rt_plain_pipe = VK_NULL_HANDLE; }
#endif
        vk_eng_draw_batched(pipe, rp, fb, w, h, n, vertices, vbytes, indices, index_count, vertex_count, s_draw_geom);
        s_draw_vprev = NULL; s_draw_vprev_bytes = 0;
        s_rt_push = 0;
        if (hgain) s_hdrg.fresh = 1;
        if (hist) {
            if (hout) {
                /* What the draw stored is next frame's history: no copy, no pass break. */
                const u32 t = s_taa.tex; s_taa.tex = s_taa.out; s_taa.out = t;
                s_taa.stor = ((s_taa.stor & 1u) << 1) | ((s_taa.stor >> 1) & 1u);
                s_taa.wrote = 1;
            } else {
                vk_taa_save(rts[0]);
            }
            s_taa.read_frame = s_taa.frame; s_taa.rt = rts[0];
        }
        for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++) if ((fbk >> u) & 1u) { s_e2.tex[u] = fbk_was[u]; s_e2.tex_dirty = 1; }
        if (fh) { s_fx.color = fh_was; s_e2.tex_dirty = 1; }
        /* The pass's own depth back, so a later pass rsx_fx_plan finds bound gets its own copy. */
        if (fz) { s_fx.depth = fz_was; s_e2.tex_dirty = 1; }
        return;
    }
    if (vk_ensure_vertex_buffer(vbytes)) return;
    memcpy(s_vk.vertices.ptr, vertices, (size_t)vbytes);
    if (indices && index_count) {
        if (vk_eng_ensure_indices((VkDeviceSize)index_count * 4u)) return;
        memcpy(s_e2.indices.ptr, indices, (size_t)index_count * 4u);
    }
    vk_eng_write_descriptors();

    if (vk_begin()) return;
    /* Everything submitted before is complete (each submission is waited
     * on); this orders memory for the surfaces this draw touches. */
    for (u32 i = 0; i < n; i++)
        vk_barrier_image(s_eobj[rts[i]].im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    VkRenderPassBeginInfo rbi = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                                  .renderPass = rp, .framebuffer = fb,
                                  .renderArea = { { 0, 0 }, { w, h } } };
    pvkCmdBeginRenderPass(s_vk.cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    pvkCmdBindPipeline(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    s_vk_foreign_bind = 1;   /* the batched path's cached binds are gone */
    vk_eng_set_dynamic(w, h);
    if (s_e2.blend_c_on) pvkCmdSetBlendConstants(s_vk.cmd, s_e2.blend_c);
    { static const uint32_t zero_offs[2] = { 0, 0 };
      pvkCmdBindDescriptorSets(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_g.pipe_layout,
                               0, 1, &s_g.set, 2, zero_offs); }
    VkDeviceSize off = 0;
    pvkCmdBindVertexBuffers(s_vk.cmd, 0, 1, &s_vk.vertices.buf, &off);
    if (indices && index_count) {
        pvkCmdBindIndexBuffer(s_vk.cmd, s_e2.indices.buf, 0, VK_INDEX_TYPE_UINT32);
        pvkCmdDrawIndexed(s_vk.cmd, index_count, 1, 0, 0, 0);
    } else {
        pvkCmdDraw(s_vk.cmd, vertex_count, 1, 0, 0);
    }
    pvkCmdEndRenderPass(s_vk.cmd);
    vk_submit_and_wait();
}

/* rsx_draw_backend.draw_cached: vk_eng_draw with the vertices and indices
 * already in the geometry heap. */
static void vk_eng_draw_cached(void* user, rsx_topology topology, u32 geom, u32 vertex_count,
                               u32 stride, u32 index_count)
{
    if (!geom || !s_bt.ready || !s_geo_heap || !rsx_geo_heap_lookup(s_geo_heap, geom, NULL)) return;
    s_draw_geom = geom;
    vk_eng_draw(user, topology, (const void*)(uintptr_t)1, vertex_count, stride, NULL, index_count);
    s_draw_geom = 0;
}

/* rsx_draw_backend.draw_cached_vi: the vertices in the geometry heap, the
 * indices this draw's own (copied into the batch arena like any draw's). */
static void vk_eng_draw_cached_vi(void* user, rsx_topology topology, u32 geom, u32 vertex_count,
                                  u32 stride, const u32* indices, u32 index_count, int vertex_offset)
{
    if (!geom || !s_bt.ready || !s_geo_heap || !indices || !index_count || !rsx_geo_heap_lookup(s_geo_heap, geom, NULL)) return;
    s_draw_geom = geom; s_draw_geom_vi = 1; s_draw_vofs = vertex_offset;
    vk_eng_draw(user, topology, (const void*)(uintptr_t)1, vertex_count, stride, indices, index_count);
    s_draw_geom = 0; s_draw_geom_vi = 0; s_draw_vofs = 0;
}

/* rsx_draw_backend.draw_cached_vi16: draw_cached_vi of a triangle list with the
 * guest's 16-bit big-endian indices, swapped as they are copied into the batch
 * arena and drawn as 16-bit indices. Batched only, as draw_cached_vi is. */
static void vk_eng_draw_cached_vi16(void* user, u32 geom, u32 vertex_count, u32 stride,
                                    const u8* be_indices, u32 index_count, int vertex_offset)
{
    if (!geom || !s_bt.ready || !s_geo_heap || !be_indices || !index_count || !rsx_geo_heap_lookup(s_geo_heap, geom, NULL)) return;
    s_draw_geom = geom; s_draw_geom_vi = 1; s_draw_vofs = vertex_offset; s_draw_i16 = 1;
    vk_eng_draw(user, RSX_TOPOLOGY_TRIANGLES, (const void*)(uintptr_t)1, vertex_count, stride,
                (const u32*)(const void*)be_indices, index_count);
    s_draw_geom = 0; s_draw_geom_vi = 0; s_draw_vofs = 0; s_draw_i16 = 0;
}

/* rsx_draw_backend.draw_cached_ranges: draw_cached of pieces of the block's
 * indices (a virtualized mesh's cluster cut), one indexed draw a piece, in the
 * batch only, as draw_cached_vi is. */
static void vk_eng_draw_cached_ranges(void* user, u32 geom, u32 vertex_count, u32 stride,
                                      const u32* ranges, u32 range_count)
{
    rsx_geo_blk blk;
    if (!geom || !s_bt.ready || !s_geo_heap || !ranges || !range_count || !rsx_geo_heap_lookup(s_geo_heap, geom, &blk)) return;
    u32 end = 0;
    for (u32 r = 0; r < range_count; r++) {
        const u32 e = ranges[2u * r] + ranges[2u * r + 1u];
        if (e < ranges[2u * r]) return;          /* wrapped: not a range */
        if (e > end) end = e;
    }
    if (end > blk.ibytes / 4u) return;  /* past the block's indices */
    s_draw_geom = geom; s_draw_ranges = ranges; s_draw_nranges = range_count;
    vk_eng_draw(user, RSX_TOPOLOGY_TRIANGLES, (const void*)(uintptr_t)1, vertex_count, stride, NULL, end);
    s_draw_geom = 0; s_draw_ranges = NULL; s_draw_nranges = 0;
}

static const rsx_draw_backend s_vk_engine_backend = {
    .user                 = NULL,
    .init                 = vk_eng_init,
    .shutdown             = vk_eng_shutdown,
    .submit_and_wait      = vk_eng_submit_and_wait,
    .texture_create       = vk_eng_texture_create,
    .texture_upload       = vk_eng_texture_upload,
    .texture_release      = vk_eng_release,
    .color_target_create  = vk_eng_color_target_create,
    .color_target_release = vk_eng_release,
    .surface_view         = vk_eng_surface_view,
    .depth_target_create  = vk_eng_depth_target_create,
    .depth_target_release = vk_eng_release,
    .depth_snapshot       = vk_eng_depth_snapshot,
    .depth_snapshot_sized = vk_eng_depth_snapshot_sized,
    .depth_reads_whole    = vk_eng_depth_reads_whole,
    .geom_upload          = vk_eng_geom_upload,
    .geom_release         = vk_eng_geom_release,
    .draw_cached          = vk_eng_draw_cached,
    .draw_cached_vi       = vk_eng_draw_cached_vi,
    .draw_cached_vi16     = vk_eng_draw_cached_vi16,
    .color_snapshot       = vk_eng_color_snapshot,
    .blit                 = vk_eng_blit,
    .pipeline_create      = vk_eng_pipeline_create,
    .pipeline_release     = vk_eng_pipeline_release,
    .bind_targets         = vk_eng_bind_targets,
    .bind_pipeline        = vk_eng_bind_pipeline,
    .bind_vs_constants    = vk_eng_bind_vs_constants,
    .bind_ps_constants    = vk_eng_bind_ps_constants,
    .bind_textures        = vk_eng_bind_textures,
    .bind_vertex_textures = vk_eng_bind_vertex_textures,
    .set_viewport         = vk_eng_set_viewport,
    .set_scissor          = vk_eng_set_scissor,
    .set_stencil_ref      = vk_eng_set_stencil_ref,
    .set_depth_bias       = vk_eng_set_depth_bias,
    .set_blend_color      = vk_eng_set_blend_color,
    .texture_maps         = vk_eng_texture_maps,
    .draw_cached_ranges   = vk_eng_draw_cached_ranges,
    .geom_failed          = vk_eng_geom_failed,
    .geom_reset           = vk_eng_geom_reset,
    .draw                 = vk_eng_draw,
    .clear_color          = vk_eng_clear_color,
    .clear_depth_stencil  = vk_eng_clear_depth_stencil,
    .present              = vk_eng_present,
    .readback             = vk_eng_readback,
};

static rsx_backend s_vulkan_backend = {
    .userdata           = &s_vk,
    .set_render_target  = vk_cb_track_state,
    .set_vertex_attribs = vk_cb_track_state,
    .set_depth_stencil  = vk_cb_track_state,
    .clear              = vk_cb_clear,
    .draw_arrays        = vk_cb_draw_arrays,
    .draw_indexed       = vk_cb_draw_indexed,
    .bind_texture       = vk_cb_bind_texture,
    .present            = vk_cb_present,
};

/* ---------------------------------------------------------------------------
 * Public entry points
 * -------------------------------------------------------------------------*/
#ifdef __APPLE__
/* MoltenVK reads its settings from the OS environment, so they are set there, at load
 * time, before main and before any thread exists: setenv while another thread reads
 * the environment is a use-after-free. Each applies only when the environment
 * doesn't already set it.
 * - Metal compiles a pipeline's shaders on as many threads as it has: the pre-warm
 *   builds on several (vk_prewarm_thread).
 * - Resources bound to each stage directly, not through Metal argument buffers: a
 *   draw's 16 textures and samplers fit Metal's per-stage limits, and every draw
 *   reads them through one more indirection otherwise (2x replay on an M1 Pro,
 *   MoltenVK 1.4.2: GPU 6.6 -> 6.0 ms a frame). */
__attribute__((constructor)) static void vk_moltenvk_env(void)
{
    (setenv)("MVK_CONFIG_SHOULD_MAXIMIZE_CONCURRENT_COMPILATION", "1", 0);
    (setenv)("MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS", "0", 0);
}
#endif

static int vk_init_all(u32 width, u32 height, const char* title)
{
    s_vk.width  = width  ? width  : 1280;
    s_vk.height = height ? height : 720;
    s_vk.dump_path = getenv("PS3RECOMP_VK_DUMP");

#ifdef __APPLE__
    if (vk_load_library()) return -1;   /* MoltenVK's settings: vk_moltenvk_env */
#endif
    vk_window_open(title);           /* no-op unless PS3RECOMP_VK_WINDOW is set */
    vk_keep_responsive();
    /* The window opened at the guest's size; the image the frame is composed
     * in follows the internal resolution, so a higher one reaches the screen
     * (the swapchain blit fits it to the window). */
    s_vk.guest_w = s_vk.width; s_vk.guest_h = s_vk.height;
    { const char* e = getenv("APH_RES_SCALE");
      float sc = e ? (float)atof(e) : 1.0f;
      if (!(sc >= 0.25f)) sc = 1.0f;
      if (sc > 4.0f) sc = 4.0f;
      s_rs = sc;
      /* A game that widens its view for the aspect setting gets targets as
       * much wider or taller as its picture is than the frame, from the
       * setting and the window it opened with; a later change of either
       * reshapes them (vk_reshape_check). */
      float k[2];
      vk_target_axes(k);
      s_rsx = sc * k[0]; s_rsy = sc * k[1];
      extern float g_rsx_res_scale, g_rsx_res_scale_x, g_rsx_res_scale_y;   /* the engine's memory budgets count our bytes */
      g_rsx_res_scale = sc; g_rsx_res_scale_x = s_rsx; g_rsx_res_scale_y = s_rsy;
      if (s_rsx != 1.0f || s_rsy != 1.0f) {
          s_vk.width = vk_rsx(s_vk.width); s_vk.height = vk_rsy(s_vk.height);
          VK_LOG("internal resolution x%.2f, x%.3f wide and x%.3f tall for the aspect setting (display image %ux%u)\n",
                 (double)sc, (double)k[0], (double)k[1], s_vk.width, s_vk.height);
      } }
    { unsigned u = 0, b = 0;             /* the engine's texture budget follows the card's */
      extern unsigned g_rsx_vram_budget_mb;
      if (!vk_vram_mb(&u, &b) && b) g_rsx_vram_budget_mb = b; }
#ifndef __APPLE__
    if (vk_load_library()) return -1;
#endif

    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                              .pApplicationName = "ps3recomp", .pEngineName = "ps3recomp RSX",
                              .apiVersion = VK_API_VERSION_1_0 };
#if VK_RT
    if (vk_rt_native_wanted()) {   /* ray query (rsx::rt::rq) calls Vulkan 1.2: the loader's version, at most 1.3 */
        PFN_vkEnumerateInstanceVersion ev =
            (PFN_vkEnumerateInstanceVersion)pvkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion");
        uint32_t lv = VK_API_VERSION_1_0;
        if (ev && ev(&lv) == VK_SUCCESS && lv >= VK_API_VERSION_1_2)
            app.apiVersion = lv < VK_API_VERSION_1_3 ? lv : VK_API_VERSION_1_3;
        s_rt_rq_api = app.apiVersion >= VK_API_VERSION_1_2;
    }
#endif
    VkInstanceCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                                .pApplicationInfo = &app };
    const char* props2 = VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME;
    const char* instance_exts[sizeof s_vk.inst_exts / sizeof s_vk.inst_exts[0] + 3];
    u32 base_ext_count = 0;
#ifdef __APPLE__
    const int have_props2 = 1;
    instance_exts[base_ext_count++] = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
    ci.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
#else
    int have_props2 = vk_has_instance_extension(props2);
#endif
    if (have_props2) instance_exts[base_ext_count++] = props2;
    u32 ext_count = base_ext_count;
    if (s_vk.windowed) {
        for (u32 i = 0; i < s_vk.inst_ext_count; i++) {
            const char* ext = s_vk.inst_exts[i];
            int present = 0;
            for (u32 j = 0; j < base_ext_count; j++)
                if (strcmp(instance_exts[j], ext) == 0) present = 1;
            if (!present) instance_exts[ext_count++] = ext;
        }
        /* HDR swapchains (extended linear, HDR10): the surface lists their colour spaces
         * only with this enabled (rsx::hdr picks among them). */
        if (vk_has_instance_extension(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME)) {
            instance_exts[ext_count++] = VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME;
            s_vk.has_colorspace = 1;
        }
    }
    ci.enabledExtensionCount = ext_count;
    ci.ppEnabledExtensionNames = ext_count ? instance_exts : NULL;
    VkInstance instance = VK_NULL_HANDLE;
    VkResult ir = pvkCreateInstance(&ci, NULL, &instance);
#ifndef __APPLE__
    if (ir == VK_ERROR_EXTENSION_NOT_PRESENT && have_props2) {
        /* Keep the surface extensions if the optional query was refused. */
        have_props2 = 0;
        base_ext_count = 0;
        ci.enabledExtensionCount--;
        ci.ppEnabledExtensionNames = ci.enabledExtensionCount ? instance_exts + 1 : NULL;
        ir = pvkCreateInstance(&ci, NULL, &instance);
    }
#endif
    if (ir != VK_SUCCESS && s_vk.windowed) {
        vk_window_drop("vkCreateInstance with the surface extensions failed");
        ci.enabledExtensionCount = base_ext_count;
        ci.ppEnabledExtensionNames = base_ext_count ? instance_exts : NULL;
        ir = pvkCreateInstance(&ci, NULL, &instance);
    }
    if (ir != VK_SUCCESS) { VK_LOG("vkCreateInstance failed (VkResult %d)\n", (int)ir); return -1; }
    s_vk.instance = instance;
    if (vk_load_instance_functions()) return -1;
    if (s_vk.windowed) {
        if (vk_load_wsi_instance_functions()) {
            vk_window_drop("the driver has no surface functions");
        } else if (!SDL_Vulkan_CreateSurface(s_vk.window, s_vk.instance, &s_vk.surface)) {
            char why[256];
            snprintf(why, sizeof why, "SDL_Vulkan_CreateSurface failed: %s", SDL_GetError());
            vk_window_drop(why);
        }
    }
    vk_keep_responsive();
    if (vk_pick_device()) {
        if (!s_vk.windowed) return -1;
        vk_window_drop("no device can present to the window");
        if (vk_pick_device()) return -1;
    }
    /* APH_SHADOW_RES: shadow maps at this multiple of the scene's
     * resolution (1 = the scene's, at most 4; vk_os). Default 2 on a dedicated
     * card, where it is next to free (RTX 3070 Ti at 2x: ~0.03 ms a frame), and
     * 1 on an integrated GPU, which shares memory bandwidth with the CPU (the
     * dev box's AMD Radeon integrated GPU at 1x: 60 -> 53 fps in Zolar Forest). */
    { VkPhysicalDeviceProperties dp;
      pvkGetPhysicalDeviceProperties(s_vk.phys, &dp);
      const int igpu = dp.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
      const char* se = getenv("APH_SHADOW_RES");
      /* Under 5 GB of budget (a 4 GB card) they stay at the scene's too: the maps cost
       * the card fill rate and memory it has little of. */
      extern unsigned g_rsx_vram_budget_mb;
      const int small_card = g_rsx_vram_budget_mb && g_rsx_vram_budget_mb < 5000u;
      float sr = se && *se ? (float)atof(se) : (igpu || small_card) ? 1.0f : 2.0f;
      if (!(sr >= 1.0f)) sr = 1.0f;
      if (sr > 4.0f) sr = 4.0f;
      extern float g_rsx_shadow_scale;
      g_rsx_shadow_scale = sr > 1.0f ? s_rs * sr : 0.0f;
      if (sr > 1.0f)
          VK_LOG("shadow maps at x%.2f the scene's resolution (x%.2f; 128x128 -> %u, 2048 a side at most)%c",
                 (double)sr, (double)(s_rs * sr), (u32)(128.0f * s_rs * sr + 0.5f), 10);
      else
          VK_LOG("shadow maps at the scene's resolution (%s)%c",
                 se && *se ? "APH_SHADOW_RES" : igpu ? "integrated GPU; APH_SHADOW_RES=2 for sharper shadows" : "under 5 GB of video memory; APH_SHADOW_RES=2 for sharper shadows", 10); }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                    .queueFamilyIndex = s_vk.queue_family,
                                    .queueCount = 1, .pQueuePriorities = &prio };
    const char* dev_exts[5]; u32 n_dev_exts = 0;
#ifdef __APPLE__
    if (vk_has_device_extension(s_vk.phys, "VK_KHR_portability_subset"))
        dev_exts[n_dev_exts++] = "VK_KHR_portability_subset";
#endif
    if (s_vk.windowed) dev_exts[n_dev_exts++] = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
    const int fault_ext = have_props2 &&
        vk_has_device_extension(s_vk.phys, VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
    VkPhysicalDeviceFaultFeaturesEXT fault_feat = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT,
                                                    .deviceFault = VK_TRUE };
    /* "Only from the pipeline cache" pipeline creation (vk_eng_variant: a
     * real compile goes to a background thread). */
    const int pcc_ext = have_props2 &&
        vk_has_device_extension(s_vk.phys, VK_EXT_PIPELINE_CREATION_CACHE_CONTROL_EXTENSION_NAME);
    VkPhysicalDevicePipelineCreationCacheControlFeaturesEXT pcc_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES_EXT,
        .pipelineCreationCacheControl = VK_TRUE };
    /* DXT (BC1-3) is how PS3 titles ship most textures; Vulkan gates it
     * behind a feature, enabled only when the device reports it. */
    VkPhysicalDeviceFeatures have, want;
    memset(&want, 0, sizeof want);
    pvkGetPhysicalDeviceFeatures(s_vk.phys, &have);
    want.textureCompressionBC = have.textureCompressionBC;
    /* ASTC 4x4: texture packs for GPUs without BC (most phones). */
    want.textureCompressionASTC_LDR = have.textureCompressionASTC_LDR;
    /* Guest vertex/index streams are sized from guest state the backend
     * cannot fully validate, and a driver that faults on an out-of-range
     * fetch takes the process with it (llvmpipe does). robustBufferAccess is
     * mandatory-to-support in Vulkan 1.0, so this only turns it on. */
    want.robustBufferAccess = have.robustBufferAccess;
    want.depthClamp = have.depthClamp;
    /* Flash lights (VK_FX_LIGHTS): bright particles add to a buffer from the pixel shader. */
    want.fragmentStoresAndAtomics = have.fragmentStoresAndAtomics;
    s_vk.fx_lights_ok = have.fragmentStoresAndAtomics ? 1 : 0;
    rsx_draw_engine_fx_lights_ok = s_vk.fx_lights_ok;
    /* User clip planes (rsx_vp_apply_user_clip, upstream b19ac284) write
     * SV_ClipDistance: the SPIR-V then declares the ClipDistance capability. */
    want.shaderClipDistance = have.shaderClipDistance;
#if VK_RT
    /* Ray-traced shadows (vk_rt_*): stores from the vertex and pixel stages, and on a Mac the
     * Metal objects behind Vulkan's. (At most five extensions with this one: portability,
     * swapchain, this, and the two below.) PH_RT_NATIVE=1: the native path instead. */
    const int rt_stores = have.vertexPipelineStoresAndAtomics && have.fragmentStoresAndAtomics;
    const int rt_native = rt_stores && vk_rt_native_wanted();
#if VK_RT_METAL
    const int rt_ext = !rt_native && rt_stores && vk_has_device_extension(s_vk.phys, "VK_EXT_metal_objects");
    if (rt_ext) {
        dev_exts[n_dev_exts++] = "VK_EXT_metal_objects";
        s_rt_create = pvkCreateDevice;          /* timeline semaphores too: vk_rt_create_device */
        pvkCreateDevice = vk_rt_create_device;
    }
#else
    const int rt_ext = 0;
#endif
    if (rt_native && s_rt_rq_api) {             /* ray query where the device has it: vk_rt_rq_create_device */
        s_rt_rq_create = pvkCreateDevice;
        pvkCreateDevice = vk_rt_rq_create_device;
    }
    if (rt_ext || rt_native) {
        want.vertexPipelineStoresAndAtomics = VK_TRUE;
        want.fragmentStoresAndAtomics = VK_TRUE;
    }
#endif
    /* APH_ANISO=2..16: anisotropic filtering on mipmapped textures, which
     * the RSX did not have -- ground and walls at a glancing angle stay sharp
     * instead of blurring into their smallest mips. */
    { rsx_host_options o; rsx_host_ui_options(&o);
      if (have.samplerAnisotropy) {
          VkPhysicalDeviceProperties pp; pvkGetPhysicalDeviceProperties(s_vk.phys, &pp);
          want.samplerAnisotropy = VK_TRUE;
          s_vk.max_aniso = pp.limits.maxSamplerAnisotropy;
      }
      vk_apply_filter_options(&o); }
    s_vk.bc_ok = have.textureCompressionBC ? 1 : 0;
    s_vk.astc_ok = have.textureCompressionASTC_LDR ? 1 : 0;
    s_vk.depth_clamp_ok = have.depthClamp ? 1 : 0;
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                               .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
                               .pEnabledFeatures = &want };
    if (fault_ext || pcc_ext) {               /* refused: created again without them */
        u32 ne = n_dev_exts; const void* chain = NULL;
        if (pcc_ext) { dev_exts[ne++] = VK_EXT_PIPELINE_CREATION_CACHE_CONTROL_EXTENSION_NAME; pcc_feat.pNext = (void*)chain; chain = &pcc_feat; }
        if (fault_ext) { dev_exts[ne++] = VK_EXT_DEVICE_FAULT_EXTENSION_NAME; fault_feat.pNext = (void*)chain; chain = &fault_feat; }
        dci.enabledExtensionCount = ne; dci.ppEnabledExtensionNames = dev_exts;
        dci.pNext = chain;
        if (pvkCreateDevice(s_vk.phys, &dci, NULL, &s_vk.device) != VK_SUCCESS) s_vk.device = VK_NULL_HANDLE;
        else s_vk_pcc = pcc_ext;
    }
    if (!s_vk.device) {
        dci.pNext = NULL;
        dci.enabledExtensionCount = n_dev_exts; dci.ppEnabledExtensionNames = n_dev_exts ? dev_exts : NULL;
        VK_CHECK(pvkCreateDevice(s_vk.phys, &dci, NULL, &s_vk.device), "vkCreateDevice");
    } else {
        if (fault_ext) {
            pvkGetDeviceFaultInfoEXT = (PFN_vkGetDeviceFaultInfoEXT)pvkGetDeviceProcAddr(s_vk.device, "vkGetDeviceFaultInfoEXT");
            VK_LOG("device fault reporting on (VK_EXT_device_fault)\n");
        }
        if (s_vk_pcc) VK_LOG("new pipelines compile in the background (VK_EXT_pipeline_creation_cache_control)\n");
    }
    if (vk_load_device_functions()) return -1;
    if (s_vk.windowed && vk_load_wsi_device_functions())
        vk_window_drop("the driver has no swapchain functions");
    pvkGetDeviceQueue(s_vk.device, s_vk.queue_family, 0, &s_vk.queue);
#if VK_RT
#if VK_RT_METAL
    if (rt_ext) vk_rt_init_device();
#endif
    if (rt_native) vk_rt_init_native();
#endif

    VkCommandPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                    .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                    .queueFamilyIndex = s_vk.queue_family };
    VK_CHECK(pvkCreateCommandPool(s_vk.device, &pci, NULL, &s_vk.pool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                        .commandPool = s_vk.pool,
                                        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                        .commandBufferCount = 1 };
    VK_CHECK(pvkAllocateCommandBuffers(s_vk.device, &cai, &s_vk.cmd), "vkAllocateCommandBuffers");
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VK_CHECK(pvkCreateFence(s_vk.device, &fci, NULL, &s_vk.fence), "vkCreateFence");
    /* PS3RECOMP_VK_SYNC=1: the old submit-and-wait-per-operation mode. */
    if (!vk_env_on("PS3RECOMP_VK_SYNC") && vk_bt_init()) return -1;

    if (vk_pick_depth_format()) return -1;
    vk_pick_eng_depth_format();
    if (vk_create_image(&s_vk.color, VK_FORMAT_R8G8B8A8_UNORM, s_vk.width, s_vk.height,
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT)) return -1;
    if (vk_create_render_pass()) return -1;
    if (vk_create_pipeline_objects()) return -1;
    vk_keep_responsive();
    if (vk_guest_init()) {
        VK_LOG("guest programs: setup failed, fixed-function path only\n");
        vk_guest_shutdown();
    }

    /* Colour UNDEFINED -> GENERAL once, opaque black so a present before the
     * first clear reads defined memory. The depth comes with its first pass
     * (vk_main_fb). */
    if (vk_begin()) return -1;
    vk_barrier_image(s_vk.color.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
    VkClearColorValue black = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } };
    VkImageSubresourceRange cr = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    pvkCmdClearColorImage(s_vk.cmd, s_vk.color.img, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &cr);
    if (vk_submit_and_wait()) return -1;
    vk_keep_responsive();

    if (s_vk.windowed) {
        VkSemaphoreCreateInfo semi = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        if (pvkCreateSemaphore(s_vk.device, &semi, NULL, &s_vk.acquire.semaphore) != VK_SUCCESS)
            vk_window_drop("the acquire semaphore could not be created");
        else
            vk_swapchain_rebuild();
    }
    return 0;
}

#ifdef __APPLE__
#include <pthread.h>
static unsigned long long s_vk_pump_us;   /* the window thread's last event pump */
static pthread_t s_vk_event_thread;
static int s_vk_event_thread_set;
/* APH_LOAD_STATS=1: every 100 ms or more the window thread went without
 * pumping events, with the longest so far. */
static void vk_pump_mark(unsigned long long now)
{
    static int on = -1; static double worst;
    if (on < 0) { const char* e = getenv("APH_LOAD_STATS"); on = e && *e == '1'; }
    if (on && s_vk_pump_us && now - s_vk_pump_us >= 100000) {
        const double ms = (now - s_vk_pump_us) / 1e3;
        if (ms > worst) worst = ms;
        VK_LOG("[pump-gap] %.0f ms without pumping events (longest %.0f)\n", ms, worst);
    }
    s_vk_pump_us = now;
}
static void vk_keep_responsive(void)
{
    if (!s_vk_event_thread_set || !pthread_equal(pthread_self(), s_vk_event_thread)) return;
    const unsigned long long now = ps3_qpc_us();
    if (now - s_vk_pump_us < 50000) return;
    vk_pump_mark(now);
    if (s_vk.window) SDL_PumpEvents();   /* queued for the frame loop's SDL_PollEvent */
}
#else
static void vk_keep_responsive(void) { }
#endif

int rsx_vulkan_backend_init(u32 width, u32 height, const char* title)
{
    if (SDL_AtomicGet(&s_present_fatal)) return -1;
    memset(&s_vk, 0, sizeof s_vk);
    s_vk_win_minimized = 0;
#ifdef __APPLE__
    s_vk_event_thread = pthread_self(); s_vk_event_thread_set = 1;
    s_vk_pump_us = ps3_qpc_us();
#endif
    if (vk_init_all(width, height, title)) {
        rsx_vulkan_backend_shutdown();
        return -1;
    }
#if defined(__linux__) && !defined(__ANDROID__)
    if (vk_env_on("PS3RECOMP_VK_WINDOW") && (!s_vk.windowed || !s_vk.swapchain)) {
        VK_LOG("a Vulkan window was requested, but no swapchain is available\n");
        rsx_vulkan_backend_shutdown();
        return -1;
    }
#endif

    /* One path at a time: the FIFO walker feeds both the rsx_state vtable
     * and the register-file engine, so registering both would record every
     * draw twice (the rule the Metal backend's init follows).
     *
     * With guest programs on, the engine is the default -- as it became
     * Metal's once every host mode passed through it. It builds every
     * pipeline from the guest's programs, so without them it has nothing to
     * draw with, and the vtable's fixed-function path stays the default.
     * Either way PS3RECOMP_RSX_ENGINE=dispatch|vtable overrides. */
    rsx_draw_engine_set_backend(rsx_be_proxy_wrap(&s_vk_engine_backend));
    rsx_draw_engine_set_default(s_g.on ? 1 : 0);
    if (rsx_draw_engine_enabled() && rsx_draw_engine_init(s_vk.guest_w, s_vk.guest_h) == 0)
        s_vk.eng_active = 1;
    else
        rsx_set_backend(&s_vulkan_backend);
    VK_LOG("%s path\n", s_vk.eng_active ? "register-file draw engine" : "vtable");
    if (s_vk.windowed) rsx_host_ui_attach(s_vk.window, s_vk.max_aniso, s_rs);
    VK_LOG("offscreen target %ux%u ready, depth format %d (%s)\n",
           s_vk.width, s_vk.height, (int)s_vk.depth_format, title ? title : "");
    return 0;
}

void rsx_vulkan_backend_shutdown(void)
{
    if (SDL_AtomicGet(&s_present_fatal)) return;
    if (rsx_get_backend() == &s_vulkan_backend) rsx_set_backend(NULL);
    if (s_vk.eng_active) { rsx_draw_engine_shutdown(); s_vk.eng_active = 0; }
    rsx_draw_engine_set_backend(NULL);
    if (s_vk.windowed && s_vk.swapchain && s_vk.presented && s_vk.hold_seconds > 0.0) {
        VK_LOG("holding the last frame on screen for %.1f s "
               "(Esc or closing the window ends it early)\n", s_vk.hold_seconds);
        const Uint32 end = SDL_GetTicks() + (Uint32)(s_vk.hold_seconds * 1000.0);
        while (s_vk.windowed && !SDL_TICKS_PASSED(SDL_GetTicks(), end)) {
            if (rsx_vulkan_backend_pump_messages() != 0) break;
            vk_present_window();         /* FIFO: paced by the display */
        }
    }
    if (s_vk.windowed || s_vk.window) vk_window_drop(NULL);
    if (SDL_AtomicGet(&s_present_fatal)) return;
    if (s_vk.device) {
        vk_bt_shutdown();
        if (pvkDeviceWaitIdle) pvkDeviceWaitIdle(s_vk.device);
        vk_destroy_image(&s_vk.depth_src.image);
        vk_destroy_image(&s_vk.depth_dst.image);
        vk_destroy_buffer(&s_vk.depth_transfer);
        vk_pp_shutdown();
        vk_fh_shutdown();
        vk_guest_shutdown();
        for (int i = 0; i < VK_PIPELINE_SLOTS; i++)
            if (s_vk.pipelines[i]) pvkDestroyPipeline(s_vk.device, s_vk.pipelines[i], NULL);
        if (s_vk.pipe_layout) pvkDestroyPipelineLayout(s_vk.device, s_vk.pipe_layout, NULL);
        if (s_vk.desc_pool)   pvkDestroyDescriptorPool(s_vk.device, s_vk.desc_pool, NULL);
        if (s_vk.set_layout)  pvkDestroyDescriptorSetLayout(s_vk.device, s_vk.set_layout, NULL);
        if (s_vk.sampler)     pvkDestroySampler(s_vk.device, s_vk.sampler, NULL);
        for (u32 i = 0; i < s_vk.samp_count; i++)
            pvkDestroySampler(s_vk.device, s_vk.samp_cache[i].s, NULL);
        if (s_vk.vs)          pvkDestroyShaderModule(s_vk.device, s_vk.vs, NULL);
        if (s_vk.fs)          pvkDestroyShaderModule(s_vk.device, s_vk.fs, NULL);
        if (s_vk.framebuffer) pvkDestroyFramebuffer(s_vk.device, s_vk.framebuffer, NULL);
        if (s_vk.render_pass) pvkDestroyRenderPass(s_vk.device, s_vk.render_pass, NULL);
        for (u32 u = 0; u < RSX_MAX_TEXTURES; u++) vk_destroy_image(&s_vk.tex[u]);
        vk_destroy_image(&s_vk.dummy);
        vk_destroy_image(&s_vk.hout_dummy);
        vk_destroy_image(&s_vk.mat_none);
        vk_destroy_image(&s_vk.eng_unbound);
        vk_destroy_image(&s_vk.depth);
        vk_destroy_image(&s_vk.color);
        vk_destroy_buffer(&s_vk.vertices);
        vk_destroy_buffer(&s_vk.readback);
        vk_destroy_buffer(&s_vel.buf);
        for (u32 i = 0; i < s_vel.n_old; i++) vk_destroy_buffer(&s_vel.old[i]);
        memset(&s_vel, 0, sizeof s_vel);
        vk_pool_shutdown();
        vk_geo_shutdown();
        if (s_vk.fence) pvkDestroyFence(s_vk.device, s_vk.fence, NULL);
        if (s_vk.pool)  pvkDestroyCommandPool(s_vk.device, s_vk.pool, NULL);
        pvkDestroyDevice(s_vk.device, NULL);
    }
    if (s_vk.instance && pvkDestroyInstance) pvkDestroyInstance(s_vk.instance, NULL);
    if (s_vk.lib) dlclose(s_vk.lib);
    free(s_vk.cpu_verts);
    memset(&s_vk, 0, sizeof s_vk);
}

int rsx_vulkan_backend_pump_messages(void)
{
    if (SDL_AtomicGet(&s_present_fatal)) return -1;
#ifdef __APPLE__
    if (s_vk_event_thread_set && pthread_equal(pthread_self(), s_vk_event_thread)) vk_pump_mark(ps3_qpc_us());
#endif
    { extern void aph_trackpad_poll(void); aph_trackpad_poll(); }   /* Force Touch trackpad (crates/runtime trackpad.rs) */
    if (!s_vk.windowed) return 0;
    int quit = 0;
    SDL_Event e;
    rsx_host_ui_poll_script();
    while (SDL_PollEvent(&e)) {
        touch_controls_event(&e);   /* the touch controls' own copy of the fingers */
        if (e.type == SDL_QUIT) quit = 1;
        else if (rsx_host_ui_event(&e)) quit = 1;     /* "Quit game" in the menu */
    }
    return quit ? -1 : 0;
}

void rsx_vulkan_backend_present(void)
{
    if (s_vk.eng_active) rsx_draw_engine_present();
    else                 vk_cb_present(&s_vk, 0);
}

u32 rsx_vulkan_backend_debug_color(void) { return s_vk.clear_argb; }

u32 rsx_vulkan_backend_readback_center(void)
{
    if (s_vk.eng_active) return rsx_draw_engine_readback_center();
    return s_vk.presented ? (0xFF000000u | s_vk.last_center) : 0u;
}

u32 rsx_vulkan_backend_guest_draws(void)
{
    return s_vk.eng_active ? rsx_draw_engine_guest_draws() : s_g.last_draws;
}


/* Upstream's two-half present (32a85600) for runtime/host/host_posix.c: this
 * backend presents in one call from its own batched path, so the first half
 * does all of it and the second has nothing left. */
void rsx_vulkan_backend_present_begin(void) { rsx_vulkan_backend_present(); }
void rsx_vulkan_backend_present_finish(void) {}
u32 rsx_vulkan_backend_presented_center(void) { return rsx_vulkan_backend_readback_center(); }

/* The depth bounds test (upstream b8839229) is not wired into this backend's
 * pipelines yet: report it off, so a host skips what depends on it. */
int rsx_vulkan_backend_depth_bounds(void) { return 0; }
