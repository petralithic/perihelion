//! In-process HLSL compute to SPIR-V through glslang (feature `compile`), the counterpart of
//! `glslangValidator -V -D -S comp -e main --target-env vulkan1.2 -g0`: a renderer builds the
//! effect shaders at startup with no external tool. Debug names are stripped
//! (`strip_names`), since `MoltenVK`'s `SPIRV-Cross` otherwise clashes block names in Metal
//! argument buffers.

use crate::strip_names;
use glslang::{
    Compiler, CompilerOptions, ShaderInput, ShaderMessage, ShaderSource, ShaderStage,
    SourceLanguage, SpirvVersion, Target, VulkanVersion,
};

/// Compiles one flattened HLSL compute shader with entry point `main` (as
/// `perihelion_rt::effects::compute_source` makes) for Vulkan 1.2.
///
/// # Errors
/// glslang's log when parsing or linking fails, or when glslang can't be started.
pub fn hlsl_compute(src: &str) -> Result<Vec<u32>, String> {
    let compiler = Compiler::acquire().ok_or("glslang failed to start")?;
    let source = ShaderSource::from(src.to_owned());
    let options = CompilerOptions {
        source_language: SourceLanguage::HLSL,
        target: Target::Vulkan {
            version: VulkanVersion::Vulkan1_2,
            spirv_version: SpirvVersion::SPIRV1_5,
        },
        messages: ShaderMessage::DEFAULT | ShaderMessage::READ_HLSL,
        version_profile: None,
    };
    let input = ShaderInput::new(
        &source,
        ShaderStage::Compute,
        &options,
        None::<&[(&str, Option<&str>)]>,
        None,
    )
    .map_err(|e| e.to_string())?;
    let mut builder = glslang::Shader::new(compiler, input);
    builder.entry_point("main");
    let shader = builder.parse().map_err(|e| e.to_string())?;
    let mut program = compiler.create_program();
    program.add_shader(&shader);
    let words = program
        .compile(ShaderStage::Compute)
        .map_err(|e| e.to_string())?;
    Ok(strip_names(&words))
}

#[cfg(test)]
mod tests {
    use super::*;
    use perihelion_rt::effects::{ENTRIES, compute_source};

    /// Every effect entry compiles in process for the software backend, to a SPIR-V module
    /// with no debug names.
    #[test]
    fn every_entry_compiles_in_process() {
        for (file, entries) in ENTRIES {
            for entry in *entries {
                let src = compute_source(file, entry, &["PH_RT_SW"]).unwrap();
                let words = hlsl_compute(&src).unwrap_or_else(|e| panic!("{file} {entry}: {e}"));
                assert_eq!(words[0], 0x0723_0203, "{file} {entry}: SPIR-V magic");
                validate(&words, &format!("{file} {entry}"));
                let mut i = 5;
                while i < words.len() {
                    let op = words[i] & 0xffff;
                    assert!(op != 5 && op != 6, "{file} {entry}: a debug name is left");
                    i += (words[i] >> 16) as usize;
                }
            }
        }
    }

    /// spirv-val (Vulkan 1.2) where SPIRV-Tools is installed.
    fn validate(words: &[u32], what: &str) {
        let p = std::env::temp_dir().join(format!("rt-vk-{}.spv", std::process::id()));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&p, bytes).unwrap();
        let o = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.2"])
            .arg(&p)
            .output();
        let _ = std::fs::remove_file(&p);
        if let Ok(o) = o {
            assert!(
                o.status.success(),
                "{what}: {}",
                String::from_utf8_lossy(&o.stderr)
            );
        }
    }

    #[test]
    fn a_broken_shader_reports_glslang_log() {
        let e = hlsl_compute("[numthreads(1,1,1)] void main() { nope(); }").unwrap_err();
        assert!(e.contains("nope"), "{e}");
    }
}
