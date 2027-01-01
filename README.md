<h1><img src="docs/brand/wordmark.svg" alt="Perihelion" width="460"></h1>

A static recompiler for PlayStation games, written in Rust, with a runtime that is part Rust and part C so far. It turns a game's executable into native code for macOS, Windows, Linux and Android, and gives it a runtime that stands in for the console: system calls, threads, timing, audio, input and graphics.

It's general-purpose. Any game can build on it, and [Aphelion](https://github.com/petralithic/aphelion), the Ratchet & Clank engine and launcher, is its first user. Perihelion is the closest point of an orbit and Aphelion the farthest.

## Crates

| Crate | What it is |
| --- | --- |
| `crates/compiler` | Reads the game's executable and modules and lifts their code to native code, one backend per CPU. |
| `crates/runtime` | The console stand-in the lifted code runs on, one module per system service. |

## Backends, in order

1. PS3: Cell PPU (PowerPC 64) and SPU, with SPURS jobs and RSX graphics. Starts from the MIT ps3recomp runtime and lifter, ported to Rust piece by piece.
2. PS2: Emotion Engine (MIPS R5900), VU and GS, drawing on the existing GPL-3 Rust PS2 work.
3. PS1: MIPS R3000 and the GPU.
4. PS4: x86-64 Jaguar and its system libraries.
5. PS5: x86-64 Zen 2.

## Rules

- No game files in this repo, its issues or releases. Players lift their own copy.
- New code is Rust, latest stable. The recompiler is Rust; parts of the runtime (graphics, sound, SPU and system calls, under `ps3recomp/`) are still C and C++ from ps3recomp, ported piece by piece. The code it makes from a game is C++, compiled on the player's machine. Code from other projects keeps its notice and is listed in [CREDITS.md](CREDITS.md). Contributors sign the [Contributor License Agreement](CLA.md) once; see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

GNU GPL, version 3 or later, with a permission to combine it with the graphics makers' upscaling libraries. See [LICENSE](LICENSE) and [LICENSE-EXCEPTION.md](LICENSE-EXCEPTION.md). Code from other projects keeps its own notice and is listed in [CREDITS.md](CREDITS.md). Contributors sign the [Contributor License Agreement](CLA.md) once; see [CONTRIBUTING.md](CONTRIBUTING.md).
