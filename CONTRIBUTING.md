# Contributing

Pull requests are welcome. Before one can be merged you sign the [Contributor License Agreement](CLA.md) once, by commenting on your pull request with the exact sentence the CLA check asks for. It covers all your later contributions too.

The agreement lets the project change its licence in the future without tracking down every contributor. You keep the copyright in your work.

Never include anything from a game (executables, lifted or decompiled code, PRX modules, archives, audio, video, textures, models or keys). Players build each game on their own machines from their own copy.

## What belongs here

Perihelion knows nothing about any one game. Hooks, patches and function maps for a game live in that game's own project, such as [Aphelion](https://github.com/petralithic/aphelion), and reach the runtime through documented extension points. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains the parts and the design they are moving to.

## Pull requests

- Turn on the hooks once per clone: `git config core.hooksPath .githooks`. They stop pushes to `main` or over a release tag.
- One concern per pull request, on a branch from current `main`. Look through the open ones first.
- Before you ask for a review, run `cargo fmt`, `cargo clippy` and `cargo test` in the crates you touched. Say in the description what you ran and what you saw.
- For a speed change, give numbers from before and after.

## Code

- New code is Rust, on the latest stable version. Platform code is Kotlin on Android and Swift on Apple platforms.
- A change to a C, C++ or Python file in `ps3recomp/` ports that file to Rust behind the same C interface, checked against the old code. Redesign it for Rust instead of translating line by line, and update docs/ARCHITECTURE.md in the same pull request.
- It builds and runs on macOS, Windows, Linux and Android.
- `unsafe` stays behind small, documented boundaries, panics never cross into C, and state shared between threads uses atomics or locks.
- Code from GPL-3.0, MIT and Apache-2.0 projects can come in, with its notice kept and an entry in [CREDITS.md](CREDITS.md) in the same commit. Nothing from GPL-2.0-only projects such as RPCS3: read those for behaviour only.
