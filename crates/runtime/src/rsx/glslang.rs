//! HLSL to SPIR-V through glslang, for the Vulkan backend: what drives glslang, and no more. The
//! cache in front of it is [`super::shader_cache`], whose `SALT` changes with anything here that
//! changes the words.
//!
//! - Vulkan 1.0 client, SPIR-V 1.0: the backend creates a 1.0 instance and promises to run on
//!   1.0-level drivers.
//! - Texture and sampler registers are shifted apart, because Vulkan has one binding namespace per
//!   set.
//! - The vertex stage flips Y: D3D clip space is +y up.
//!
//! This is glslang's C interface as of 16.6, which the program that links this library provides.

use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

/// `RSX_SPIRV_TEXTURE_BINDING` and `RSX_SPIRV_SAMPLER_BINDING`.
const TEXTURE_BINDING: c_uint = 16;
const SAMPLER_BINDING: c_uint = 48;

/// Why a text gave no program.
#[derive(Debug)]
pub enum Failed {
    /// It does not parse.
    Unreadable(String),
    Other(String),
}

#[repr(C)]
struct Version {
    major: c_int,
    minor: c_int,
    patch: c_int,
    flavour: *const c_char,
}

/// `glslang_input_t`.
#[repr(C)]
struct Input {
    language: c_int,
    stage: c_int,
    client: c_int,
    client_version: c_int,
    target_language: c_int,
    target_language_version: c_int,
    code: *const c_char,
    default_version: c_int,
    default_profile: c_int,
    force_default_version_and_profile: c_int,
    forward_compatible: c_int,
    messages: c_int,
    resource: *const c_void,
    /// The include callbacks and their context: none.
    callbacks: [*const c_void; 4],
}

/// `glslang_spv_options_t`.
#[repr(C)]
#[derive(Default)]
struct SpvOptions {
    generate_debug_info: bool,
    strip_debug_info: bool,
    disable_optimizer: bool,
    optimize_size: bool,
    optimize_performance: bool,
    disassemble: bool,
    validate: bool,
    emit_nonsemantic_shader_debug_info: bool,
    emit_nonsemantic_shader_debug_source: bool,
    compile_only: bool,
    optimize_allow_expanded_id_bound: bool,
    /// Three strings, none given.
    overrides: [Option<&'static c_char>; 3],
    emit_source_file_name: bool,
}

const SOURCE_HLSL: c_int = 2;
const CLIENT_VULKAN: c_int = 1;
const TARGET_SPV: c_int = 1;
const VULKAN_1_0: c_int = 1 << 22;
const SPV_1_0: c_int = 1 << 16;
const NO_PROFILE: c_int = 1;
/// The SPIR-V and Vulkan rules, and HLSL.
const MESSAGES: c_int = 1 << 3 | 1 << 4 | 1 << 6;
const AUTO_MAP_BINDINGS_AND_LOCATIONS: c_int = 1 | 2;
const RESOURCE_SAMPLER: c_int = 0;
const RESOURCE_TEXTURE: c_int = 1;
const STAGE_VERTEX: c_int = 0;
const STAGE_FRAGMENT: c_int = 4;
const STAGE_COMPUTE: c_int = 5;

#[repr(C)]
struct RawShader([u8; 0]);
#[repr(C)]
struct RawProgram([u8; 0]);

unsafe extern "C" {
    fn glslang_get_version(version: *mut Version);
    fn glslang_initialize_process() -> c_int;
    fn glslang_default_resource() -> *const c_void;

    fn glslang_shader_create(input: *const Input) -> *mut RawShader;
    fn glslang_shader_delete(shader: *mut RawShader);
    fn glslang_shader_set_preamble(shader: *mut RawShader, s: *const c_char);
    fn glslang_shader_set_entry_point(shader: *mut RawShader, s: *const c_char);
    fn glslang_shader_set_invert_y(shader: *mut RawShader, y: bool);
    fn glslang_shader_shift_binding(shader: *mut RawShader, resource: c_int, base: c_uint);
    fn glslang_shader_set_options(shader: *mut RawShader, options: c_int);
    fn glslang_shader_set_preprocessed_code(shader: *mut RawShader, code: *const c_char);
    fn glslang_shader_parse(shader: *mut RawShader, input: *const Input) -> c_int;
    fn glslang_shader_get_info_log(shader: *mut RawShader) -> *const c_char;

    fn glslang_program_create() -> *mut RawProgram;
    fn glslang_program_delete(program: *mut RawProgram);
    fn glslang_program_add_shader(program: *mut RawProgram, shader: *mut RawShader);
    fn glslang_program_link(program: *mut RawProgram, messages: c_int) -> c_int;
    fn glslang_program_map_io(program: *mut RawProgram) -> c_int;
    fn glslang_program_get_info_log(program: *mut RawProgram) -> *const c_char;
    fn glslang_program_SPIRV_generate_with_options(
        program: *mut RawProgram,
        stage: c_int,
        options: *mut SpvOptions,
    );
    fn glslang_program_SPIRV_get_size(program: *mut RawProgram) -> usize;
    fn glslang_program_SPIRV_get_ptr(program: *mut RawProgram) -> *const u32;
    fn glslang_program_SPIRV_get_messages(program: *mut RawProgram) -> *const c_char;
}

/// `what`, and glslang's own words where it has some.
///
/// # Safety
/// `detail` is null or a string.
unsafe fn log(what: &str, detail: *const c_char) -> String {
    let detail = if detail.is_null() {
        c""
    } else {
        // SAFETY: the caller's contract.
        unsafe { CStr::from_ptr(detail) }
    };
    if detail.is_empty() {
        what.to_owned()
    } else {
        format!("{what}: {}", detail.to_string_lossy())
    }
}

/// "major.minor.patch" and the flavour.
pub fn version() -> String {
    let mut v = Version {
        major: 0,
        minor: 0,
        patch: 0,
        flavour: std::ptr::null(),
    };
    // SAFETY: a plain fill of the struct; the flavour is null or a string of glslang's own.
    let flavour = unsafe {
        glslang_get_version(&raw mut v);
        if v.flavour.is_null() {
            c""
        } else {
            CStr::from_ptr(v.flavour)
        }
    };
    let flavour = flavour.to_string_lossy();
    format!("{}.{}.{}{flavour}", v.major, v.minor, v.patch)
}

struct Shader(*mut RawShader);

impl Drop for Shader {
    fn drop(&mut self) {
        // SAFETY: made by `glslang_shader_create`, and this is its owner.
        unsafe { glslang_shader_delete(self.0) };
    }
}

struct Program(*mut RawProgram);

impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: made by `glslang_program_create`, and this is its owner.
        unsafe { glslang_program_delete(self.0) };
    }
}

/// The SPIR-V of a text whose entry point is `main`. `stage` is `RSX_SHADER_STAGE_*`.
pub fn translate(hlsl: &CStr, stage: i32) -> Result<Vec<u32>, Failed> {
    static STARTED: OnceLock<bool> = OnceLock::new();
    // Once, whichever thread translates first: the render thread, the builders, the pre-warm.
    // SAFETY: a plain call.
    if !STARTED.get_or_init(|| unsafe { glslang_initialize_process() } != 0) {
        return Err(Failed::Other("glslang does not start".to_owned()));
    }
    let stage = match stage {
        0 => STAGE_VERTEX,
        2 => STAGE_COMPUTE,
        _ => STAGE_FRAGMENT,
    };
    let input = Input {
        language: SOURCE_HLSL,
        stage,
        client: CLIENT_VULKAN,
        client_version: VULKAN_1_0,
        target_language: TARGET_SPV,
        target_language_version: SPV_1_0,
        code: hlsl.as_ptr(),
        default_version: 100,
        default_profile: NO_PROFILE,
        force_default_version_and_profile: 0,
        forward_compatible: 0,
        messages: MESSAGES,
        // SAFETY: a constant table of glslang's.
        resource: unsafe { glslang_default_resource() },
        callbacks: [std::ptr::null(); 4],
    };
    // SAFETY: `input` and the strings outlive the shader, which outlives the program (locals drop
    // in reverse). Each log is the object's own and copied before it goes, and so are the words.
    unsafe {
        let shader = glslang_shader_create(&raw const input);
        if shader.is_null() {
            return Err(Failed::Other("glslang takes no such shader".to_owned()));
        }
        let shader = Shader(shader);
        // SPIR-V FragCoord.w is 1/w (FXC's SV_POSITION.w is w): tells the FP decompiler's
        // _rsx_inv_w helper which one it gets.
        glslang_shader_set_preamble(shader.0, c"#define RSX_FRAGCOORD_W_IS_RCP 1\n".as_ptr());
        glslang_shader_set_entry_point(shader.0, c"main".as_ptr());
        glslang_shader_set_options(shader.0, AUTO_MAP_BINDINGS_AND_LOCATIONS);
        glslang_shader_shift_binding(shader.0, RESOURCE_TEXTURE, TEXTURE_BINDING);
        glslang_shader_shift_binding(shader.0, RESOURCE_SAMPLER, SAMPLER_BINDING);
        glslang_shader_set_invert_y(shader.0, stage == STAGE_VERTEX);
        // The parser preprocesses too. This is where the C interface takes its text from, so
        // glslang's separate preprocessing pass need not run.
        glslang_shader_set_preprocessed_code(shader.0, hlsl.as_ptr());
        if glslang_shader_parse(shader.0, &raw const input) == 0 {
            let l = log("HLSL parse", glslang_shader_get_info_log(shader.0));
            return Err(Failed::Unreadable(l));
        }
        let program = Program(glslang_program_create());
        let failed = |what| {
            let l = log(what, glslang_program_get_info_log(program.0));
            Err(Failed::Other(l))
        };
        glslang_program_add_shader(program.0, shader.0);
        if glslang_program_link(program.0, MESSAGES) == 0 {
            return failed("HLSL link");
        }
        if glslang_program_map_io(program.0) == 0 {
            return failed("HLSL io map");
        }
        // The optimizer stays on: it runs the HLSL legalization passes.
        let mut options = SpvOptions::default();
        glslang_program_SPIRV_generate_with_options(program.0, stage, &raw mut options);
        let n = glslang_program_SPIRV_get_size(program.0);
        if n == 0 {
            let l = log(
                "SPIR-V generation",
                glslang_program_SPIRV_get_messages(program.0),
            );
            return Err(Failed::Other(l));
        }
        Ok(std::slice::from_raw_parts(glslang_program_SPIRV_get_ptr(program.0), n).to_vec())
    }
}
