//! The pipelines made so far, and the one a draw takes. A pipeline is made once for each
//! [`Key`]; a failure is kept too, so that a pair which cannot be translated is not tried again
//! at every draw.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char};
use std::hash::{BuildHasherDefault, Hasher};
use std::ptr::null;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering::Relaxed};
use std::sync::{PoisonError, RwLock};

use super::current::{Fragment, Programs, Vertex};
use super::key::{Baked, Fnv, Guest, Identity, Key, Modes};
use super::text::{self, CAPACITY, Inputs, Text, Variant, generate, sampled_units};
use crate::rsx::be_proxy::backend::{Backend, Enum};
use crate::rsx::dispatch::Rsx;
use crate::rsx::draw::coherence::BE_RGBA8 as RGBA8;
use crate::rsx::draw::diag::{self, counts::count, hitch::ticks, shader_dump};
use crate::rsx::draw::render_state::RenderState;
use crate::rsx::fp_decompile as fp;
use crate::rsx::hlsl_memo;
use crate::rsx::texmask::{self, Masks};
use crate::rsx::vertex_fetch::Layout;

const SHADER_CONTROL: u32 = 0x1D60;
const SHADER_PACKER: u32 = 0x1FEC;
const USER_CLIP_PLANE_CONTROL: u32 = 0x1478;
const BRANCH_BITS: u32 = 0x1FF8;

/// The most pipelines kept.
pub const MOST: usize = 8192;
/// A pipeline used in this many last frames (about 5 s) is never retired.
const RECENT: u32 = 300;
const ALL_UNITS: u32 = 0xFFFF;

/// `rsx_ps_replace_fn`: the fragment program's hash and the text translated from it.
pub type ReplacePs = unsafe extern "C" fn(u64, *const c_char) -> *const c_char;
/// `rsx_vs_replace_fn`: both programs' hashes and texts.
pub type ReplaceVs = unsafe extern "C" fn(u64, u64, *const c_char, *const c_char) -> *const c_char;
/// Sets the backend's program record: the inputs and both programs, or nulls to clear it.
pub type Record = unsafe extern "C" fn(*const Inputs, *const u8, *const u8);

/// A game's own shaders. Set from any thread, before the engine starts too.
#[derive(Clone, Copy, Default)]
pub struct Hooks {
    pub vs: Option<ReplaceVs>,
    pub ps: Option<ReplacePs>,
}

pub static HOOKS: RwLock<Hooks> = RwLock::new(Hooks { vs: None, ps: None });
/// Part of every key: a game gives each setting its shaders depend on another one.
pub static SALT: AtomicU64 = AtomicU64::new(0);
/// The salt in the key of the pipeline being made, which a hook goes by: [`SALT`] may be another
/// one by then.
pub static BUILDING: AtomicU64 = AtomicU64::new(0);
/// 0 when the backend's pixel shaders cannot write buffers: a replacement that writes the flash
/// lights is not used then.
#[allow(non_upper_case_globals, reason = "the C's name")]
#[unsafe(no_mangle)]
pub static rsx_draw_engine_fx_lights_ok: AtomicI32 = AtomicI32::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Texture modes are constants of the draw. `RSX_FP_DYNAMIC_TEX=0` bakes them into the text.
    pub dynamic: bool,
    /// `RSX_FP_SRGB_OUT=0`: colour is never packed as sRGB.
    pub srgb: bool,
    /// `PS3RECOMP_ENG_USER_CLIP=0`: the user clip planes are ignored.
    pub clip: bool,
}

impl Config {
    pub fn new(var: impl Fn(&str) -> Option<String>) -> Self {
        let on = |name| var(name).is_none_or(|v| !v.starts_with('0'));
        Self {
            dynamic: on("RSX_FP_DYNAMIC_TEX"),
            srgb: on("RSX_FP_SRGB_OUT"),
            clip: on("PS3RECOMP_ENG_USER_CLIP"),
        }
    }
}

/// What a draw asks a pipeline for, besides its programs and registers.
#[derive(Clone, Copy)]
pub struct Ask<'a> {
    pub state: &'a RenderState,
    pub format: Enum,
    pub targets: u32,
    /// The unit of the depth bounds test, plus 1.
    pub bounds: u32,
    pub variant: Variant,
    pub frame: u32,
}

/// `rsx_program_pipeline`: the pipeline of a draw and what the rest of the draw needs to know of
/// it. `constants` is good until the programs are read again.
#[repr(C)]
#[derive(Debug)]
pub struct Found {
    pub handle: u32,
    /// The built-in pair.
    pub fixed: u32,
    /// The units its text samples; all of them for the built-in pair.
    pub sampled: u32,
    /// The draw packs its colour as sRGB.
    pub srgb: u32,
    /// It reads `rsx_fx_params`.
    pub fx: u32,
    /// Bit 0: its vertex program sways; bit 1: it marks foliage.
    pub wind: u32,
    /// The fragment program's name for tools, 0 for the built-in one.
    pub hash: u64,
    pub constants: *const [u32; 4],
    pub n_constants: u32,
    /// The texture modes it was looked up for.
    pub masks: Masks,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<Masks>() == 192 && size_of::<Found>() == 240);

impl Default for Found {
    fn default() -> Self {
        Self {
            handle: 0,
            fixed: 1,
            sampled: 0,
            srgb: 0,
            fx: 0,
            wind: 0,
            hash: 0,
            constants: null(),
            n_constants: 0,
            masks: Masks::default(),
        }
    }
}

struct Pipeline {
    key: Key,
    /// 0 when it could not be made.
    handle: u32,
    hash: u64,
    /// The frame of its last lookup. Frames wrap, so only its distance from now means anything.
    used: u32,
    sampled: u16,
    fixed: bool,
    fx: bool,
    wind: u8,
}

/// Keys are hashes already.
#[derive(Default)]
struct Spread(u64);

impl Hasher for Spread {
    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 29
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u64(&mut self, word: u64) {
        self.0 = self.0.rotate_left(32) ^ word;
    }
}

/// The pass that turns a depth buffer into a colour target has a pipeline of its own.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DepthAsColor {
    NotMade,
    Failed,
    Made(u32),
}

pub struct Pipelines {
    pub config: Config,
    record: Option<Record>,
    all: Vec<Pipeline>,
    index: HashMap<Key, usize, BuildHasherDefault<Spread>>,
    /// The last lookup without and with a [`Variant`], and where each was found: a draw like the
    /// one before is answered by comparing.
    last: [Option<(Identity, usize)>; 2],
    masks: Masks,
    /// `tex_gen_all` and `vtex_gen` of `masks`.
    masks_of: Option<(u32, u32)>,
    depth_as_color: DepthAsColor,
    /// Volumes told about.
    volumes: Vec<u32>,
    /// Lines written: pipelines, failures, retirements.
    said: [u32; 3],
    #[cfg(test)]
    pub hashed: u32,
}

fn has_volumes(be: &Backend) -> bool {
    be.texture_create_3d.is_some() && be.texture_upload_3d.is_some()
}

/// `SET_USER_CLIP_PLANE_CONTROL` holds four bits a plane: 1 keeps what is below it, 2 what is
/// above. The same as two bits a plane.
fn clip_planes(control: u32) -> u32 {
    (0..6)
        .map(|p| (p, control >> (p * 4) & 0xF))
        .filter(|&(_, op)| op == 1 || op == 2)
        .fold(0, |key, (p, op)| key | op << (p * 2))
}

impl Pipelines {
    #[must_use]
    pub fn new(config: Config, record: Option<Record>) -> Self {
        Self {
            config,
            record,
            all: Vec::new(),
            index: HashMap::default(),
            last: [None; 2],
            masks: Masks::default(),
            masks_of: None,
            depth_as_color: DepthAsColor::NotMade,
            volumes: Vec::new(),
            said: [0; 3],
            #[cfg(test)]
            hashed: 0,
        }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.all.len()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.all.is_empty()
    }

    /// The registers start over (a capture is loaded): what was kept by their generation numbers
    /// goes, the pipelines stay. Frames count from 0 again after `frame`, and each pipeline
    /// stays as old as it was.
    pub fn reset(&mut self, frame: u32) {
        self.masks_of = None;
        self.last = [None; 2];
        for p in &mut self.all {
            p.used = p.used.wrapping_sub(frame);
        }
    }

    /// Hands every pipeline back to the backend.
    pub fn clear(&mut self, be: &Backend) {
        let pass = match self.depth_as_color {
            DepthAsColor::Made(handle) => handle,
            _ => 0,
        };
        for handle in self.all.drain(..).map(|p| p.handle).chain([pass]) {
            release(be, handle);
        }
        self.index.clear();
        self.last = [None; 2];
        self.depth_as_color = DepthAsColor::NotMade;
    }

    /// The texture modes the registers ask for, computed again when one was written.
    pub fn masks(&mut self, rsx: &Rsx) -> &Masks {
        let of = Some((rsx.tex_gen_all, rsx.vtex_gen));
        if self.masks_of != of {
            self.masks_of = of;
            self.masks = texmask::compute(&rsx.regs, self.config.dynamic);
            self.masks.t3d &= !self.masks.cube;
            if self.masks.dim3 != 0 {
                self.tell_volumes(rsx);
            }
        }
        &self.masks
    }

    #[cold]
    fn tell_volumes(&mut self, rsx: &Rsx) {
        for u in (0..16).filter(|u| self.masks.dim3 >> u & 1 != 0) {
            let t = rsx.texture(u);
            let name = t.offset ^ t.depth << 20 ^ t.format << 8;
            if self.volumes.len() == 16 || self.volumes.contains(&name) {
                continue;
            }
            self.volumes.push(name);
            eprintln!(
                "[rsx engine] 3D texture on unit {u}: {}:0x{:08X} {}x{}x{} pitch {} fmt 0x{:02X} \
                 wrap {:08X} filter {:08X} border {:08X} -> {}",
                t.location,
                t.offset,
                t.width,
                t.height,
                t.depth,
                t.pitch,
                t.format,
                t.wrap,
                t.filter,
                t.border_color,
                if self.masks.t3d >> u & 1 != 0 {
                    "stacked slices"
                } else {
                    "first slice only (swizzled or dynamic modes off)"
                }
            );
        }
    }

    /// The highest unit that is free for the depth bounds test's copy of the depth buffer: not
    /// read by the program, nor declared as a cube or a volume. None without one.
    pub fn free_unit(&mut self, program: &Fragment, rsx: &Rsx, be: &Backend) -> Option<u32> {
        let m = self.masks(rsx);
        let volume = if has_volumes(be) { m.volume } else { 0 };
        let busy = fp::texture_units(&program.code) | m.cube | volume;
        (0..16).rev().find(|u| busy >> u & 1 == 0)
    }

    fn identity(
        &self,
        pair: Option<(&Vertex, &Fragment)>,
        rsx: &Rsx,
        be: &Backend,
        layout: &Layout,
        ask: &Ask,
    ) -> Identity {
        let m = &self.masks;
        let volume = if has_volumes(be) { m.volume } else { 0 };
        let control = rsx.reg(SHADER_CONTROL);
        Identity {
            // Once: a hook is told the same one that is in the key.
            salt: SALT.load(Relaxed),
            guest: pair.map(|(v, f)| Guest {
                vertex: v.hash,
                branch_bits: v.branches.then(|| rsx.reg(BRANCH_BITS)),
                fragment: f.hash,
                exports: control & 0x4E,
                cube: m.cube,
                volume,
                vtex: m.vtex,
                clip_planes: if self.config.clip {
                    clip_planes(rsx.reg(USER_CLIP_PLANE_CONTROL))
                } else {
                    0
                },
                bounds: ask.bounds,
                modes: if self.config.dynamic {
                    Modes::Dynamic {
                        stacked_3d: m.t3d,
                        variant: ask.variant,
                    }
                } else {
                    let deep = m.unnorm & volume;
                    Modes::Baked(Baked {
                        unnorm: m.unnorm,
                        dim: m.dim,
                        depth: std::array::from_fn(|u| {
                            if deep >> u & 1 == 0 {
                                0
                            } else {
                                rsx.texture(u as u32).depth
                            }
                        }),
                        biased: m.biased,
                        gamma: m.gamma,
                    })
                },
                srgb_out: self.srgb(rsx, ask.format),
                shadow: m.shadow,
                shadow_func: m.func,
            }),
            layout_mask: layout.mask,
            stride: layout.stride,
            format: ask.format,
            targets: ask.targets,
            state: Identity::state(ask.state),
        }
    }

    /// Only 8-bit targets are packed as sRGB, and never by a program that exports 32-bit
    /// registers: those bytes are no colour.
    fn srgb(&self, rsx: &Rsx, format: Enum) -> bool {
        self.config.srgb
            && rsx.reg(SHADER_PACKER) & 1 != 0
            && format == RGBA8
            && rsx.reg(SHADER_CONTROL) & 0x40 == 0
    }

    /// The pipeline for a draw, made when there is none yet. False without one, and `out` is
    /// then as it was: what an earlier lookup of the same draw found still holds.
    pub fn get(
        &mut self,
        programs: &Programs,
        rsx: &Rsx,
        be: &Backend,
        ask: &Ask,
        out: &mut Found,
    ) -> bool {
        self.masks(rsx);
        let pair = programs.pair();
        if pair.is_some_and(|(_, f)| f.hash == 0) {
            return false;
        }
        let id = self.identity(pair, rsx, be, programs.layout(), ask);
        let which = usize::from(ask.variant.any());
        let at = match &self.last[which] {
            Some((last, at)) if *last == id => *at,
            _ => {
                #[cfg(test)]
                {
                    self.hashed += 1;
                }
                let key = id.key();
                let at = match self.index.get(&key) {
                    Some(&at) => at,
                    None => {
                        if self.all.len() >= MOST && !self.retire(be, ask.frame) {
                            return false;
                        }
                        let made = self.make(programs, rsx, be, ask, &id, key);
                        self.all.push(made);
                        self.index.insert(key, self.all.len() - 1);
                        self.all.len() - 1
                    }
                };
                self.last[which] = Some((id, at));
                at
            }
        };
        let p = &mut self.all[at];
        p.used = ask.frame;
        if p.handle == 0 {
            return false;
        }
        let constants = pair.map_or(&[][..], |(_, f)| &f.constants);
        out.handle = p.handle;
        out.fixed = u32::from(p.fixed);
        out.sampled = u32::from(p.sampled);
        out.fx = u32::from(p.fx);
        out.wind = u32::from(p.wind);
        out.hash = p.hash;
        out.constants = constants.as_ptr();
        out.n_constants = constants.len() as u32;
        out.masks = self.masks;
        out.srgb = u32::from(self.srgb(rsx, ask.format));
        true
    }

    /// Makes room: hands back the quarter that was not used for the longest, but nothing used
    /// lately. False when that is nothing.
    #[cold]
    fn retire(&mut self, be: &Backend, frame: u32) -> bool {
        let age = |p: &Pipeline| frame.wrapping_sub(p.used);
        let mut ages: Vec<u32> = self.all.iter().map(age).collect();
        ages.sort_unstable_by(|a, b| b.cmp(a));
        // The oldest quarter's newest use.
        let cutoff = ages[ages.len() / 4];
        let before = self.all.len();
        self.all.retain(|p| {
            let old = age(p) >= cutoff && age(p) > RECENT;
            if old {
                release(be, p.handle);
            }
            !old
        });
        self.last = [None; 2];
        self.index.clear();
        self.index
            .extend(self.all.iter().enumerate().map(|(i, p)| (p.key, i)));
        let gone = before - self.all.len();
        if self.said[2] < 16 {
            self.said[2] += 1;
            eprintln!(
                "[rsx engine] pipeline table full: retired {gone} not used for a while ({} kept)",
                self.all.len()
            );
        }
        gone != 0
    }

    fn inputs(
        &self,
        id: &Identity,
        pair: Option<(&Vertex, &Fragment)>,
        rsx: &Rsx,
        ask: &Ask,
    ) -> Inputs {
        let (Some(g), Some((v, f))) = (&id.guest, pair) else {
            return Inputs {
                version: text::VERSION,
                fixed: 1,
                ..Inputs::default()
            };
        };
        let m = &self.masks;
        Inputs {
            version: text::VERSION,
            fixed: 0,
            vp_bytes: v.code(rsx).len() as u32,
            fp_bytes: f.code.len() as u32,
            vtex_mask: m.vtex,
            layout_mask: id.layout_mask,
            branch_bits: g.branch_bits.unwrap_or(0),
            fp_ctrl: rsx.reg(SHADER_CONTROL),
            cube_mask: m.cube,
            shadow_mask: m.shadow,
            biased_mask: m.biased,
            dyn_tex: u32::from(self.config.dynamic),
            t3d: m.t3d,
            srgb_out: u32::from(g.srgb_out),
            gamma_mask: m.gamma,
            alpha_test: u32::from(ask.state.alpha_test_enable != 0),
            alpha_func: ask.state.alpha_func,
            unnorm_mask: m.unnorm,
            unnorm_dim: std::array::from_fn(|u| {
                let baked = !self.config.dynamic && m.unnorm >> u & 1 != 0;
                let depth = if baked {
                    rsx.texture(u as u32).depth
                } else {
                    1
                };
                [m.dim[u][0], m.dim[u][1], depth.max(1)]
            }),
            shadow_func: m.func,
            vol_mask: g.volume,
            ucp: g.clip_planes,
            dbz: g.bounds,
            wpos_grid: [0; 2],
        }
    }

    #[cold]
    fn make(
        &mut self,
        programs: &Programs,
        rsx: &Rsx,
        be: &Backend,
        ask: &Ask,
        id: &Identity,
        key: Key,
    ) -> Pipeline {
        let from = ticks();
        let pair = programs.pair();
        let (vertex, fragment) = pair.map_or((&[][..], &[][..]), |(v, f)| (v.code(rsx), &f.code));
        let hash = pair.map_or(0, |(_, f)| f.hash);
        let constants = pair.map_or(0, |(_, f)| f.constants.len());
        let inputs = self.inputs(id, pair, rsx, ask);
        // The recorded inputs do not say which text a replaced texture had.
        let variant = match &id.guest {
            Some(Guest {
                modes: Modes::Dynamic { variant, .. },
                ..
            }) => *variant,
            _ => Variant::default(),
        };
        let mut text = translated(&inputs, vertex, fragment, variant);
        if text.constants as usize != constants {
            text.fi = -1;
        }
        let mut replaced = variant.any();
        if let (Some((v, _)), true) = (pair, text.ok()) {
            BUILDING.store(id.salt, Relaxed);
            replaced |= replace(&mut text, v.hash, hash, self.config.dynamic);
        }
        let strings = (CString::new(&*text.vs), CString::new(&*text.ps));
        let mut handle = 0;
        if let (true, Some(create), (Ok(vs), Ok(ps))) = (text.ok(), be.pipeline_create, &strings) {
            let record = self.record.filter(|_| !replaced);
            let code = |c: &[u8]| if pair.is_some() { c.as_ptr() } else { null() };
            if let Some(record) = record {
                // SAFETY: only sets the pointers; all are good until they are cleared below.
                unsafe { record(&raw const inputs, code(vertex), code(fragment)) };
            }
            let layout = programs.layout();
            let backend = ticks();
            // SAFETY: the backend's own function; it keeps none of the pointers.
            handle = unsafe {
                create(
                    be.user,
                    vs.as_ptr(),
                    ps.as_ptr(),
                    std::ptr::from_ref(ask.state).cast(),
                    std::ptr::from_ref(layout).cast(),
                    layout.stride,
                    ask.format,
                    ask.targets,
                )
            };
            count!(pipeline_backend_ticks, ticks().wrapping_sub(backend));
            if let Some(record) = record {
                // SAFETY: as above.
                unsafe { record(null(), null(), null()) };
            }
        }
        if diag::on(diag::flag::SHADERS) {
            let (offset, location) = rsx.fragment_program();
            let fragment = pair.is_some().then_some(shader_dump::Fragment {
                code: fragment,
                location,
                offset,
                control: rsx.reg(SHADER_CONTROL),
                hash,
            });
            diag::watchers::shader_made(text.vs.as_bytes(), text.ps.as_bytes(), fragment, handle);
        }
        count!(pipelines);
        count!(pipeline_ticks, ticks().wrapping_sub(from));
        self.tell(key.key, handle, &text, &inputs, constants, id);
        Pipeline {
            key,
            handle,
            hash,
            used: ask.frame,
            sampled: if pair.is_some() {
                sampled_units(&text.ps) | text.bounds as u16
            } else {
                ALL_UNITS as u16
            },
            fixed: pair.is_none(),
            fx: pair.is_some() && text.ps.contains("rsx_fx_params"),
            wind: if pair.is_none() || !text.vs.contains("ph_wind(") {
                0
            } else {
                1 | u8::from(text.vs.contains("// ph_wind_mark")) << 1
            },
        }
    }

    /// The first pipelines, and failures: each drops every draw that uses it for the rest of the
    /// run.
    fn tell(
        &mut self,
        key: u64,
        handle: u32,
        text: &Text,
        inputs: &Inputs,
        constants: usize,
        id: &Identity,
    ) {
        let [made, failed, _] = &mut self.said;
        if *made >= 32 && (handle != 0 || *failed >= 64) {
            return;
        }
        *made += 1;
        *failed += u32::from(handle == 0);
        eprintln!(
            "[rsx engine] pipeline #{} {key:016x}: {} vp {} ({} instrs), fp {} ({} bytes, ctrl \
             0x{:X}), {}/{constants} constants, rt fmt {} x{}, vtx mask 0x{:X} stride {} -> {}",
            self.all.len(),
            if inputs.fixed != 0 {
                "built-in"
            } else {
                "guest"
            },
            text.vi,
            inputs.vp_bytes / 16,
            text.fi,
            inputs.fp_bytes,
            inputs.fp_ctrl,
            text.constants,
            id.format,
            id.targets,
            id.layout_mask,
            id.stride,
            if handle != 0 {
                "ok"
            } else {
                "FAILED (draw dropped)"
            }
        );
    }

    /// The pipeline that writes a depth buffer's bytes as colour, tried once.
    pub fn depth_as_color(&mut self, be: &Backend) -> Option<u32> {
        if self.depth_as_color == DepthAsColor::NotMade {
            self.depth_as_color = make_depth_as_color(be).map_or_else(
                || {
                    eprintln!(
                        "[rsx engine] depth-as-colour pipeline FAILED; such reads stay guest memory"
                    );
                    DepthAsColor::Failed
                },
                DepthAsColor::Made,
            );
        }
        match self.depth_as_color {
            DepthAsColor::Made(handle) => Some(handle),
            _ => None,
        }
    }
}

fn make_depth_as_color(be: &Backend) -> Option<u32> {
    let vs = CString::new(text::DEPTH_AS_COLOR_VS).ok()?;
    let ps = CString::new(text::DEPTH_AS_COLOR_PS).ok()?;
    let state = RenderState {
        color_mask: 0x0101_0101,
        ..RenderState::default()
    };
    let layout = Layout::new(1);
    // SAFETY: the backend's own function; it keeps none of the pointers.
    let handle = unsafe {
        (be.pipeline_create?)(
            be.user,
            vs.as_ptr(),
            ps.as_ptr(),
            (&raw const state).cast(),
            (&raw const layout).cast(),
            layout.stride,
            RGBA8,
            1,
        )
    };
    (handle != 0).then_some(handle)
}

fn release(be: &Backend, handle: u32) {
    if let (Some(release), true) = (be.pipeline_release, handle != 0) {
        // SAFETY: the backend's own function and handle.
        unsafe { release(be.user, handle) };
    }
}

/// The text for `inputs`, from the start's look through the recorded programs when it made it.
fn translated(inputs: &Inputs, vertex: &[u8], fragment: &[u8], variant: Variant) -> Text {
    let mut key = hlsl_memo::key([inputs.bytes(), vertex, fragment]);
    if variant.any() {
        let units = u64::from(variant.layered) | u64::from(variant.msdf) << 32;
        key = Fnv(key ^ 0x7EC7).u64(units).0;
    }
    let kept = hlsl_memo::get(key);
    if let (Some(text), false) = (&kept, hlsl_memo::checking()) {
        return text.clone();
    }
    let text = generate(inputs, vertex, fragment, variant);
    if kept.is_some() {
        hlsl_memo::check(key, &text);
    }
    text
}

/// Asks the game for its own text; true when it gave any. The vertex program first, so that a
/// game can go by the pixel shader as it was translated and then change both.
fn replace(text: &mut Text, vertex: u64, fragment: u64, dynamic: bool) -> bool {
    let hooks = *HOOKS.read().unwrap_or_else(PoisonError::into_inner);
    let given = |p: *const c_char| {
        // SAFETY: a hook gives null or a C string that is good until it is called again.
        let s = (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) })?;
        (!s.is_empty() && s.count_bytes() < CAPACITY).then(|| s.to_string_lossy().into_owned())
    };
    let Ok(ps) = CString::new(&*text.ps) else {
        return false;
    };
    let mut any = false;
    if let (Some(hook), Ok(vs)) = (hooks.vs, CString::new(&*text.vs)) {
        // SAFETY: the hook's contract (`rsx_vs_replace_fn`).
        let own = given(unsafe { hook(vertex, fragment, vs.as_ptr(), ps.as_ptr()) });
        if let Some(own) = own {
            text.vs = own;
            any = true;
        }
    }
    // Replacements are written for the constants of the dynamic texture modes.
    if let (Some(hook), true) = (hooks.ps, dynamic) {
        // SAFETY: the hook's contract (`rsx_ps_replace_fn`).
        let own = given(unsafe { hook(fragment, ps.as_ptr()) });
        let lights = rsx_draw_engine_fx_lights_ok.load(Relaxed) != 0;
        if let Some(own) = own.filter(|t| lights || !t.contains("rsx_fx_lights")) {
            text.ps = own;
            any = true;
        }
    }
    any
}
