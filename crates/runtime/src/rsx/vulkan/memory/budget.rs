//! How full the card is, where the system says: Windows, from DXGI 1.4 on the adapter with the most
//! memory of its own. Waiting for an allocation to fail means a wait for the GPU at every one that
//! does, so the renderer holds back before that.

use crate::rsx::draw::engine::scale::{g_rsx_vram_pressure, g_rsx_vram_tight};
use std::sync::atomic::Ordering::Relaxed;

/// This process's use of the GPU's own memory and the budget the system gives it, in MB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Use {
    pub used: u64,
    pub budget: u64,
}

impl Use {
    /// Whether it is past `percent` of the budget.
    const fn past(self, percent: u64) -> bool {
        self.used * 100 > self.budget * percent
    }
}

/// Whether the card is short of memory now, having been `tight` or not: new shadow maps stay at the
/// scene's scale past 88% of the budget, until it is under 78% again.
pub const fn tight(u: Use, tight: bool) -> bool {
    u.past(88) || (tight && !(u.used * 100 < u.budget * 78))
}

/// When the card was last looked at, and last evicted for.
#[derive(Default)]
pub struct Watch {
    looked: u64,
    evicted: u64,
}

impl Watch {
    /// Once a frame. Looks twice a second.
    pub fn frame(&mut self, now: u64) {
        if now.saturating_sub(self.looked) < 500_000 {
            return;
        }
        let Some(u) = in_use() else { return };
        self.looked = now;
        let was = g_rsx_vram_tight.load(Relaxed) != 0;
        let is = tight(u, was);
        if is != was {
            g_rsx_vram_tight.store(i32::from(is), Relaxed);
            eprintln!(
                "[RSX vulkan] video memory {} MB of {} MB budget: shadow maps {}",
                u.used,
                u.budget,
                if is {
                    "at the scene's scale for now"
                } else {
                    "back to their own scale"
                }
            );
        }
        // Closer than that, the engine evicts too.
        if u.past(95) && now.saturating_sub(self.evicted) >= 5_000_000 {
            self.evicted = now;
            g_rsx_vram_pressure.store(1, Relaxed);
        }
    }
}

#[cfg(windows)]
pub use dxgi::in_use;

/// `None`: not known here.
#[cfg(not(windows))]
pub const fn in_use() -> Option<Use> {
    None
}

#[cfg(windows)]
mod dxgi {
    use super::Use;
    use std::sync::OnceLock;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
        IDXGIAdapter3, IDXGIFactory1,
    };
    use windows::core::Interface;

    struct Adapter(IDXGIAdapter3);
    // SAFETY: DXGI's adapters may be used from any thread.
    unsafe impl Send for Adapter {}
    // SAFETY: as above.
    unsafe impl Sync for Adapter {}

    fn largest() -> Option<Adapter> {
        // SAFETY: plain calls; every interface is owned here.
        unsafe {
            let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
            let all = (0..).map_while(|i| factory.EnumAdapters1(i).ok());
            let sized = all.filter_map(|a| {
                let own = a.GetDesc1().ok()?.DedicatedVideoMemory;
                (own > 0).then_some(())?;
                Some((own, a.cast::<IDXGIAdapter3>().ok()?))
            });
            sized.max_by_key(|(own, _)| *own).map(|(_, a)| Adapter(a))
        }
    }

    pub fn in_use() -> Option<Use> {
        static ADAPTER: OnceLock<Option<Adapter>> = OnceLock::new();
        let adapter = ADAPTER.get_or_init(largest).as_ref()?;
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: `info` is writable.
        unsafe {
            adapter
                .0
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &raw mut info)
        }
        .ok()?;
        let [used, budget] = [info.CurrentUsage, info.Budget].map(|b| b >> 20);
        (budget > 0).then_some(Use { used, budget })
    }
}
/// The engine's budgets follow the card's, where the system tells it. Before the device.
pub fn follow() {
    if let Some(u) = in_use() {
        crate::rsx::draw::engine::scale::g_rsx_vram_budget_mb
            .store(u.budget as u32, std::sync::atomic::Ordering::Relaxed);
    }
}
