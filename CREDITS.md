# Credits and sources

Perihelion is GPL-3.0-or-later (only `crates/upscale-link`, which programs under any licence may use, is MIT or Apache-2.0), so code from these GPL-3, MIT and Apache-2.0 projects can come in. Keep each file's original notice and add a row when code from a new project lands. Never copy from GPL-2.0-only projects such as RPCS3 (read them for behavior only).

| Project | License | What we use or study |
| --- | --- | --- |
| [sp00nznet/ps3recomp](https://github.com/sp00nznet/ps3recomp) | MIT | The PS3 runtime and lifter that A Crack in Time's port runs on. Ported to Rust piece by piece. |
| [HighDrexler/RACiT](https://github.com/HighDrexler/RACiT) | MIT | Its runtime patch for ps3recomp (A Crack in Time's port, with Aphelion's work on it), now part of `ps3recomp/`. Notice in `ps3recomp/LICENSE.RACiT`. |
| [AsobiCodes/rac-rs](https://github.com/AsobiCodes/rac-rs) | GPL-3.0-or-later | Rust PS2 Ratchet & Clank 1 translation: formats, engine and game crates. |
| [sneid1/ratchet3-pc-remaster](https://github.com/sneid1/ratchet3-pc-remaster) | GPL-3.0-or-later | Rust PS2 EE translator, runtime and formats for Up Your Arsenal. |
| [ran-j/PS2Recomp](https://github.com/ran-j/PS2Recomp) | GPL-3.0 | PS2 recompiler design and runtime. |
| [RoyalAce22/CellGov](https://github.com/RoyalAce22/CellGov) | MIT / Apache-2.0 | Deterministic Rust PPU/SPU interpreter for checking recompiled output. |
| [jorjbarbosa/ferrum-recomp](https://github.com/jorjbarbosa/ferrum-recomp) | Apache-2.0 | PowerPC to Rust translation structure. |
| [encounter/powerpc-rs](https://github.com/encounter/powerpc-rs) | Apache-2.0 | PPC64 decoder. |
| [nothings/stb](https://github.com/nothings/stb) (`stb_truetype`) | MIT / public domain | Glyph conventions and curve flattening, reimplemented for cellFont in `crates/runtime/src/libs/font/face.rs`. |
| [RPCS3](https://github.com/RPCS3/rpcs3) | GPL-2.0-only | No code. The 96 values the SPU's `frest` and `frsqest` instructions return (the two tables in `spu_helpers.h` and `crates/runtime/src/spu/float.rs`) are hardware constants, taken from RPCS3's published tables. |
| [envytools/envytools](https://github.com/envytools/envytools) | MIT | The NV40-family tiled-memory address math (`nvhw/tile.c`) behind the RSX tiling (`crates/runtime/src/rsx/tiling`). Notice in that file. |
| [Barlow](https://github.com/jpt/barlow) by Jeremy Tribby | SIL Open Font License 1.1 | The Settings menu's lettering (`crates/runtime/assets/fonts`, with its license). |
