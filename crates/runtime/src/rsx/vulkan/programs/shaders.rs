//! Shader modules and pipelines with the jobs that make them. Each is destroyed when its last user
//! lets go of it, so a pair can be released while a thread still builds with its modules.

use super::{Cache, Maker};
use crate::rsx::shader_cache::Id;
use crate::rsx::vulkan::lists::variants::Variant;
use std::ffi::{CStr, CString};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Stage {
    Vertex = 0,
    Fragment = 1,
}

impl Stage {
    const fn name(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Fragment => "fragment",
        }
    }
}

/// A shader module.
pub struct Shader {
    maker: Arc<dyn Maker>,
    pub module: u64,
    pub id: Id,
}

impl Shader {
    /// Translates `hlsl`, or finds it translated. `how` ends the message when it can't.
    pub fn new(
        maker: &Arc<dyn Maker>,
        hlsl: &CStr,
        stage: Stage,
        words: &mut [u32],
        how: &str,
    ) -> Option<Arc<Self>> {
        match maker.shader(hlsl, stage, words) {
            Ok((module, id)) => Some(Arc::new(Self {
                maker: Arc::clone(maker),
                module,
                id,
            })),
            Err(why) => {
                let stage = stage.name();
                eprintln!("[RSX vulkan] engine: {stage} translation failed{how}: {why}");
                None
            }
        }
    }
}

impl Drop for Shader {
    fn drop(&mut self) {
        self.maker.destroy_shader(self.module);
    }
}

/// Vertex, fragment.
pub type Pair = [Arc<Shader>; 2];

pub fn ids(pair: &Pair) -> [Id; 2] {
    pair.each_ref().map(|s| s.id)
}

/// Where a vertex shader comes from.
pub enum Vertex {
    Text(CString),
    /// A specialisation draws with its pair's own.
    Made(Arc<Shader>),
}

/// A pair's programs to translate.
pub struct Translation {
    pub vertex: Vertex,
    pub fragment: CString,
    /// The modules, `None` when one can't be made, and the milliseconds it took.
    pub made: OnceLock<(Option<Pair>, u32)>,
}

impl Translation {
    pub const fn new(vertex: Vertex, fragment: CString) -> Self {
        Self {
            vertex,
            fragment,
            made: OnceLock::new(),
        }
    }

    pub fn run(&self, maker: &Arc<dyn Maker>, words: &mut [u32]) {
        const HOW: &str = " (background)";
        let from = Instant::now();
        let vertex = match &self.vertex {
            Vertex::Text(t) => Shader::new(maker, t, Stage::Vertex, words, HOW),
            Vertex::Made(s) => Some(Arc::clone(s)),
        };
        let pair = vertex.and_then(|vertex| {
            let fragment = Shader::new(maker, &self.fragment, Stage::Fragment, words, HOW)?;
            Some([vertex, fragment])
        });
        let _ = self.made.set((pair, ms(from)));
    }
}

/// A pipeline to build.
pub struct Build {
    pub variant: Variant,
    pub shaders: Pair,
    /// `None` when the driver can't make it, and the milliseconds it took.
    pub made: OnceLock<(Option<Pipeline>, u32)>,
}

impl Build {
    pub const fn new(variant: Variant, shaders: Pair) -> Self {
        Self {
            variant,
            shaders,
            made: OnceLock::new(),
        }
    }

    /// On thread `worker`, whose own cache it goes in.
    pub fn run(&self, maker: &Arc<dyn Maker>, worker: usize) {
        let from = Instant::now();
        let modules = self.shaders.each_ref().map(|s| s.module);
        let made = maker.pipeline(&self.variant, modules, Cache::Worker(worker));
        let made = made.ok().map(|handle| Pipeline {
            maker: Arc::clone(maker),
            handle: AtomicU64::new(handle),
        });
        let _ = self.made.set((made, ms(from)));
    }
}

/// A pipeline no draw has yet.
pub struct Pipeline {
    maker: Arc<dyn Maker>,
    handle: AtomicU64,
}

impl Pipeline {
    /// It is the caller's now.
    pub fn take(&self) -> u64 {
        self.handle.swap(0, Ordering::Relaxed)
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        let handle = self.take();
        if handle != 0 {
            self.maker.destroy_pipeline(handle);
        }
    }
}

fn ms(from: Instant) -> u32 {
    u32::try_from(from.elapsed().as_millis()).unwrap_or(u32::MAX)
}
