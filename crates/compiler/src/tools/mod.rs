//! ps3recomp's lift-preparation tools, ported from Python: each writes the files its Python
//! counterpart wrote, byte for byte, so the lift they feed is unchanged.
//!
//! - [`ppu_loader`]: `tools/ppu_loader.py` (function table, image, loader and import JSON).
//! - [`prx`]: `tools/lift_prx.py` (a PRX relocated for lifting, its seeds and tables).
//! - [`spu_image`]: `tools/spu_elf.py`, `tools/extract_spu_images.py` and
//!   `tools/wrap_spu_elf.py` (embedded SPU ELF images).
//! - [`spu_disasm`]: `tools/spu_disasm.py` (SPU instruction decoding).
//! - [`spu_functions`]: `tools/find_spu_functions.py` (SPU function boundaries).
//! - [`spu_lifter`]: `tools/spu_lifter.py` (SPU code to C).
//! - [`spu_workloads`]: `tools/build_spu_workloads.py` (per-image lifts and the workload
//!   registry); [`spu_pipeline`] is its `--input` discovery (`tools/spu_program_pipeline.py`).
//! - [`spu_jobmods`]: `tools/lift_jobmods.py` (WWS job modules embedded in a program).
//! - [`hle_nids`]: `tools/gen_hle_nids.py` (the HLE NID registration unit).
//! - [`pyjson`]: JSON as Python's `json.dump` writes it.

pub mod hle_nids;
pub mod ppu_loader;
pub mod prx;
pub mod pyjson;
pub mod spu_image;

pub mod spu_disasm;
pub mod spu_functions;
pub mod spu_jobmods;
pub mod spu_lifter;
pub mod spu_pipeline;
pub mod spu_workloads;
