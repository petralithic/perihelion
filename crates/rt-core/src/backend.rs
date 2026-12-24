//! The backend ABI: what every tracing backend implements, what the startup probe reads from
//! the GPU, and how it picks a backend and the vendor options on top.
//!
//! Three backends share it today (see docs/raytracing-core.md):
//!
//! | Backend | Where | Structures | Tracing |
//! | --- | --- | --- | --- |
//! | [`BackendKind::Software`] | any Vulkan or Metal GPU with compute | [`crate::bvh`] on the CPU, uploaded as storage buffers | `ph_rt_sw.hlsli`, inline in any shader |
//! | [`BackendKind::VulkanRayQuery`] | Vulkan with `VK_KHR_ray_query` | `VK_KHR_acceleration_structure` (one BLAS per mesh, TLAS per frame) | `ph_rt_rq.hlsli`, inline |
//! | [`BackendKind::Metal`] | Metal on a GPU that ray traces | `MTLAccelerationStructure` | batched: rays filed by the effect, traced by a Metal kernel |
//!
//! Vendor-specific paths (NVIDIA shader execution reordering and opacity micromaps, AMD wave
//! size tuning, vendor denoisers) are [`VendorFeatures`] the probe fills and [`Plan`] turns
//! on; they change defines, flags and the denoiser choice, never the scene or the effects'
//! source. A backend that doesn't know a feature ignores it.

use crate::scene::{Dirty, GpuView};

/// Which tracer runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BackendKind {
    /// Inline hardware ray queries on Vulkan.
    VulkanRayQuery,
    /// Metal intersection queries (batched through interop until a native Metal renderer).
    Metal,
    /// The core's own BVH, traversed in a shader.
    Software,
    /// Nothing: every effect falls back to raster.
    Off,
}

impl BackendKind {
    /// The HLSL define an effect is compiled with.
    #[must_use]
    pub const fn define(self) -> &'static str {
        match self {
            Self::VulkanRayQuery => "PH_RT_RQ",
            Self::Metal => "PH_RT_BATCH",
            Self::Software => "PH_RT_SW",
            Self::Off => "PH_RT_OFF",
        }
    }
}

/// GPU vendors by PCI id (Vulkan `vendorID`; Metal is always Apple).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Vendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Qualcomm,
    Arm,
    Other(u32),
}

impl Vendor {
    #[must_use]
    pub const fn from_pci(id: u32) -> Self {
        match id {
            0x10de => Self::Nvidia,
            0x1002 | 0x1022 => Self::Amd,
            0x8086 => Self::Intel,
            0x106b => Self::Apple,
            0x5143 => Self::Qualcomm,
            0x13b5 => Self::Arm,
            other => Self::Other(other),
        }
    }
}

/// The graphics API the renderer runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Api {
    Vulkan,
    /// Vulkan through `MoltenVK` (Metal objects reachable with `VK_EXT_metal_objects`).
    VulkanOnMetal,
    Metal,
}

/// Vendor extras the probe found. Nothing here is implemented yet beyond being read and
/// planned; each is a hook a later backend change fills in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools, reason = "independent capability bits")]
pub struct VendorFeatures {
    /// `VK_NV_ray_tracing_invocation_reorder` / `VK_EXT_ray_tracing_invocation_reorder`:
    /// reorder closest-hit shading by material (NVIDIA Ada and later).
    pub invocation_reorder: bool,
    /// `VK_EXT_opacity_micromap`: alpha-tested meshes traced against opacity micromaps
    /// instead of any-hit shaders (NVIDIA Ada and later, some AMD).
    pub opacity_micromap: bool,
    /// DLSS Ray Reconstruction is loadable (NVIDIA NGX present and the GPU supports it).
    pub dlss_ray_reconstruction: bool,
    /// AMD `FidelityFX` denoisers are linked in (a build feature; see the doc).
    pub fidelityfx_denoiser: bool,
    /// `VK_KHR_ray_tracing_position_fetch`: hit positions without the triangle buffer.
    pub position_fetch: bool,
}

/// What the probe reads at startup (from Vulkan physical-device queries or the Metal device).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuInfo {
    pub api: Api,
    pub vendor: Vendor,
    pub device_name: String,
    /// `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` usable.
    pub ray_query: bool,
    /// Metal `supportsRaytracing` on the device behind the renderer, and a way to reach it.
    pub metal_rt: bool,
    /// Ray tracing runs on dedicated units (NVIDIA RTX, AMD RDNA2+, Apple M3+, Adreno 7xx+)
    /// rather than shader cores (Apple M1/M2's Metal RT). Decides hardware against software
    /// when both work.
    pub rt_hardware: bool,
    /// Compute subgroup (wave) sizes the device can run, smallest and largest.
    pub subgroup_min: u32,
    pub subgroup_max: u32,
    pub features: VendorFeatures,
}

/// The denoiser an effect's output goes through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Denoiser {
    /// The core's own: temporal reprojection from depth plus an edge-aware a-trous filter
    /// (`ph_denoise.hlsl`). Runs everywhere.
    Atrous,
    /// DLSS Ray Reconstruction (replaces denoise and upscale; NVIDIA only).
    DlssRayReconstruction,
    /// AMD `FidelityFX` denoiser (shadows and reflections).
    FidelityFx,
}

/// The backend and options chosen for this GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// Best first; a backend that fails to start falls to the next.
    pub backends: Vec<BackendKind>,
    pub denoiser: Denoiser,
    /// Wave size the software traversal and the denoiser are compiled for (`PH_RT_WAVE`).
    pub wave_size: u32,
    /// Extra HLSL defines for vendor paths (`PH_RT_SER`, `PH_RT_OMM`, ...).
    pub defines: Vec<&'static str>,
}

/// Picks the backends in order, the denoiser and the vendor options for a GPU.
///
/// Hardware ray queries win where they run on dedicated units. Without dedicated units the
/// software path is usually as fast as the driver's shader-core tracing and needs no interop
/// (measured on the M1 Pro: docs/raytracing-core.md), so it goes first there.
#[must_use]
pub fn plan(gpu: &GpuInfo) -> Plan {
    let mut backends = Vec::with_capacity(4);
    let hw = |b: &mut Vec<BackendKind>| {
        if gpu.ray_query && gpu.api == Api::Vulkan {
            b.push(BackendKind::VulkanRayQuery);
        }
        if gpu.metal_rt && gpu.api != Api::Vulkan {
            b.push(BackendKind::Metal);
        }
    };
    if gpu.rt_hardware {
        hw(&mut backends);
        backends.push(BackendKind::Software);
    } else {
        backends.push(BackendKind::Software);
        hw(&mut backends);
    }
    backends.push(BackendKind::Off);

    let mut defines = Vec::new();
    let f = gpu.features;
    if gpu.vendor == Vendor::Nvidia && f.invocation_reorder {
        defines.push("PH_RT_SER");
    }
    if f.opacity_micromap {
        defines.push("PH_RT_OMM");
    }
    if f.position_fetch {
        defines.push("PH_RT_POSITION_FETCH");
    }
    let denoiser = if gpu.vendor == Vendor::Nvidia && f.dlss_ray_reconstruction {
        Denoiser::DlssRayReconstruction
    } else if gpu.vendor == Vendor::Amd && f.fidelityfx_denoiser {
        Denoiser::FidelityFx
    } else {
        Denoiser::Atrous
    };
    // RDNA runs wave32 and wave64; the traversal's divergent loops prefer 32. NVIDIA is 32,
    // Apple 32, Adreno 64 or 128. Clamp the preference into what the device allows.
    let want = match gpu.vendor {
        Vendor::Amd | Vendor::Nvidia | Vendor::Apple | Vendor::Intel => 32,
        Vendor::Qualcomm => 64,
        Vendor::Arm | Vendor::Other(_) => gpu.subgroup_max.max(1),
    };
    let wave_size = want.clamp(gpu.subgroup_min.max(1), gpu.subgroup_max.max(1));
    Plan {
        backends,
        denoiser,
        wave_size,
        defines,
    }
}

/// Why a backend call failed.
#[derive(Debug)]
pub enum Error {
    /// The device lost a capability or ran out of memory; fall to the plan's next backend.
    Unavailable(String),
    /// A call from the caller that can't be honoured (bad sizes).
    Invalid(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(s) => write!(f, "ray tracing backend unavailable: {s}"),
            Self::Invalid(s) => write!(f, "invalid ray tracing call: {s}"),
        }
    }
}

impl std::error::Error for Error {}

/// GPU time a frame's ray tracing took, by stage, for the cost model and the overlay.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timings {
    pub build_ms: f64,
    pub trace_ms: f64,
    pub denoise_ms: f64,
}

/// What a backend implements. The scene and its packed buffers come from [`crate::scene`];
/// a backend keeps whatever GPU objects it needs and makes them visible to the effect passes
/// the renderer records. All calls are on the render thread.
///
/// The frame order is `sync` (structures for this frame), then the renderer records the
/// effect passes (inline backends bind their buffers or acceleration structure there, through the renderer's own descriptor code; a batched backend gets
/// `trace_batch` between the passes that file and read rays), then `end_frame`.
pub trait Backend {
    fn kind(&self) -> BackendKind;

    /// Brings the GPU structures up to date: upload the dirty ranges (software), build or
    /// refit bottom levels for new and moved meshes and build the top level (hardware).
    ///
    /// # Errors
    /// [`Error::Unavailable`] when the device can't continue (the caller moves down the plan).
    fn sync(&mut self, scene: &GpuView<'_>, dirty: &Dirty) -> Result<(), Error>;

    /// Traces a batch of [`crate::abi::RayRequest`]s already on the GPU into results, for
    /// backends whose tracing lives outside the effect shaders (Metal behind interop). Inline
    /// backends may service it with a compute pass over the same queries, or not at all.
    ///
    /// # Errors
    /// [`Error::Unavailable`] when this backend doesn't take batches.
    fn trace_batch(&mut self, rays: u32) -> Result<(), Error> {
        let _ = rays;
        Err(Error::Unavailable("no batched tracing".into()))
    }

    /// Finishes the frame and returns last frame's GPU timings, if measured.
    fn end_frame(&mut self) -> Option<Timings> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(api: Api, vendor: Vendor, rq: bool, metal: bool, hw: bool) -> GpuInfo {
        GpuInfo {
            api,
            vendor,
            device_name: String::new(),
            ray_query: rq,
            metal_rt: metal,
            rt_hardware: hw,
            subgroup_min: 32,
            subgroup_max: 64,
            features: VendorFeatures::default(),
        }
    }

    #[test]
    fn hardware_units_go_first_and_shader_core_tracing_after_software() {
        let p = plan(&gpu(Api::Vulkan, Vendor::Nvidia, true, false, true));
        assert_eq!(
            p.backends,
            [
                BackendKind::VulkanRayQuery,
                BackendKind::Software,
                BackendKind::Off
            ]
        );
        // An M1 Pro under MoltenVK: Metal RT runs on shader cores, so software goes first.
        let p = plan(&gpu(Api::VulkanOnMetal, Vendor::Apple, false, true, false));
        assert_eq!(
            p.backends,
            [BackendKind::Software, BackendKind::Metal, BackendKind::Off]
        );
        // An M3 under MoltenVK has units: Metal first.
        let p = plan(&gpu(Api::VulkanOnMetal, Vendor::Apple, false, true, true));
        assert_eq!(p.backends[0], BackendKind::Metal);
        // A phone without ray query still gets the software path.
        let p = plan(&gpu(Api::Vulkan, Vendor::Qualcomm, false, false, false));
        assert_eq!(p.backends, [BackendKind::Software, BackendKind::Off]);
    }

    #[test]
    fn vendor_features_become_defines_and_denoisers() {
        let mut g = gpu(Api::Vulkan, Vendor::Nvidia, true, false, true);
        g.features = VendorFeatures {
            invocation_reorder: true,
            opacity_micromap: true,
            dlss_ray_reconstruction: true,
            ..VendorFeatures::default()
        };
        let p = plan(&g);
        assert_eq!(p.defines, ["PH_RT_SER", "PH_RT_OMM"]);
        assert_eq!(p.denoiser, Denoiser::DlssRayReconstruction);
        assert_eq!(p.wave_size, 32);
        let mut g = gpu(Api::Vulkan, Vendor::Amd, true, false, true);
        g.features.fidelityfx_denoiser = true;
        g.features.invocation_reorder = true; // not NVIDIA's: ignored
        let p = plan(&g);
        assert_eq!(p.defines.len(), 0);
        assert_eq!(p.denoiser, Denoiser::FidelityFx);
        assert_eq!(p.wave_size, 32);
        let mut g = gpu(Api::Vulkan, Vendor::Qualcomm, false, false, false);
        g.subgroup_min = 64;
        g.subgroup_max = 128;
        assert_eq!(plan(&g).wave_size, 64);
        assert_eq!(Vendor::from_pci(0x10de), Vendor::Nvidia);
        assert_eq!(Vendor::from_pci(0x5143), Vendor::Qualcomm);
    }
}
