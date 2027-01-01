//! `RSX_GPU_TIME=1`: the GPU's time in each batch, from a timestamp at each end. With
//! `RSX_GPU_PASSES=1` also in each render pass, with its size, its draws and the programs they used.
//! Both go to [`crate::rsx::gpu_time`] when the batch is done.

use crate::rsx::ffi::{gpu_passes_on, with_gpu_time};
use crate::rsx::gpu_time::PassTime;
use ash::vk;

/// The passes timed in one batch.
const PASSES: u32 = 512;
/// The pairs of programs named for one pass.
const PROGRAMS: usize = 24;

struct Passes {
    pool: vk::QueryPool,
    /// `ns` is filled in when the batch is done.
    list: Vec<PassTime>,
    /// The last of `list` still runs.
    open: bool,
}

pub struct Timers {
    batch: vk::QueryPool,
    passes: Option<Passes>,
    /// The batch submitted has both its timestamps.
    timed: bool,
}

fn queries(device: &ash::Device, n: u32) -> Option<vk::QueryPool> {
    let info = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(n);
    // SAFETY: the device is live.
    unsafe { device.create_query_pool(&info, None) }.ok()
}

impl Timers {
    pub fn new(device: &ash::Device) -> Option<Self> {
        let batch = queries(device, 2)?;
        let passes = gpu_passes_on()
            .then(|| queries(device, 2 * PASSES))
            .flatten();
        Some(Self {
            batch,
            passes: passes.map(|pool| Passes {
                pool,
                list: Vec::new(),
                open: false,
            }),
            timed: false,
        })
    }

    /// # Safety
    /// `cmd` has just begun, and the GPU is done with the slot.
    pub unsafe fn begin(&mut self, device: &ash::Device, cmd: vk::CommandBuffer) {
        // SAFETY: the caller's contract.
        unsafe {
            device.cmd_reset_query_pool(cmd, self.batch, 0, 2);
            device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, self.batch, 0);
            if let Some(p) = &mut self.passes {
                device.cmd_reset_query_pool(cmd, p.pool, 0, 2 * PASSES);
                p.list.clear();
                p.open = false;
            }
        }
    }

    /// # Safety
    /// `cmd` is what [`Self::begin`] was given, about to end.
    pub unsafe fn end(&mut self, device: &ash::Device, cmd: vk::CommandBuffer) {
        // SAFETY: the caller's contract.
        unsafe {
            device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.batch, 1);
        }
        self.timed = true;
    }

    /// Before a render pass begins.
    ///
    /// # Safety
    /// As [`Self::end`]'s, outside a render pass.
    pub unsafe fn pass(&mut self, device: &ash::Device, cmd: vk::CommandBuffer, size: [u32; 2]) {
        let Some(p) = &mut self.passes else { return };
        let n = p.list.len() as u32;
        if n >= PASSES {
            return;
        }
        // SAFETY: the caller's contract.
        unsafe {
            device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, p.pool, 2 * n)
        };
        p.open = true;
        p.list.push(PassTime {
            ns: 0,
            w: size[0],
            h: size[1],
            draws: 0,
            progs: Vec::new(),
        });
    }

    /// After it ended.
    ///
    /// # Safety
    /// As [`Self::pass`]'s.
    pub unsafe fn pass_ended(&mut self, device: &ash::Device, cmd: vk::CommandBuffer) {
        let Some(p) = self.passes.as_mut().filter(|p| p.open) else {
            return;
        };
        p.open = false;
        let query = 2 * p.list.len() as u32 - 1;
        // SAFETY: the caller's contract.
        unsafe {
            device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, p.pool, query);
        }
    }

    /// A draw in the pass that runs, with these programs.
    pub fn draw(&mut self, vertex: u64, fragment: u64) {
        let Some(p) = self.passes.as_mut().filter(|p| p.open) else {
            return;
        };
        if let Some(pass) = p.list.last_mut() {
            count(pass, vertex, fragment);
        }
    }

    /// The batch is done: its times, a tick being `tick` ns.
    pub fn report(&mut self, device: &ash::Device, tick: f64) {
        if !std::mem::take(&mut self.timed) {
            return;
        }
        let ns = |[from, to]: [u64; 2]| (to.saturating_sub(from) as f64 * tick) as u64;
        let flags = vk::QueryResultFlags::TYPE_64;
        let mut at = [0_u64; 2];
        // SAFETY: the pool is live, and its queries were written by the batch.
        let read = unsafe { device.get_query_pool_results(self.batch, 0, &mut at, flags) };
        if read.is_ok() && at[1] >= at[0] {
            with_gpu_time(|w| w.batch(ns(at)));
        }
        let Some(p) = &mut self.passes else { return };
        if std::mem::take(&mut p.open) {
            p.list.pop();
        }
        let mut at = vec![[0_u64; 2]; p.list.len()];
        if at.is_empty() {
            return;
        }
        // SAFETY: as above.
        let read =
            unsafe { device.get_query_pool_results(p.pool, 0, at.as_flattened_mut(), flags) };
        let passes = p.list.drain(..);
        if read.is_ok() {
            with_gpu_time(|w| {
                for (pass, at) in passes.zip(at) {
                    w.pass(PassTime { ns: ns(at), ..pass });
                }
            });
        }
    }

    /// # Safety
    /// The device is live, and done with them.
    pub unsafe fn destroy(self, device: &ash::Device) {
        // SAFETY: the caller's contract.
        unsafe {
            device.destroy_query_pool(self.batch, None);
            if let Some(p) = self.passes {
                device.destroy_query_pool(p.pool, None);
            }
        }
    }
}

pub(super) fn count(pass: &mut PassTime, vertex: u64, fragment: u64) {
    pass.draws += 1;
    let same = |p: &&mut (u64, u64, u64)| (p.0, p.1) == (vertex, fragment);
    if let Some(p) = pass.progs.iter_mut().find(same) {
        p.2 += 1;
    } else if pass.progs.len() < PROGRAMS {
        pass.progs.push((vertex, fragment, 1));
    }
}
