# SPU differential test: RPCS3's SPU interpreter as an oracle (local only)

`tests/spu_diff.rs` compares our SPU interpreter (`crates/runtime/src/spu/interp`) and the C our SPU
lifter writes with RPCS3's own SPU interpreter, one instruction at a time. It is ignored by
default and needs a local RPCS3 checkout with the `3rdparty/asmjit/asmjit` submodule:

```sh
RPCS3_SRC=/path/to/rpcs3 cargo test -p perihelion-ctests --test spu_diff -- --ignored
```

**This directory contains no RPCS3 code, and nothing built from it ever ships.**

- The test reads the interpreter's handlers out of that checkout when it runs and writes them to
  its scratch directory under `target/tmp`, which is ignored by Git and removed when the test
  passes.
- `oracle.h`, `oracle_run.inc` and `oracle_shim.h` are our own: the narrow C interface the test
  calls, and the stand-ins for the parts of RPCS3 the extracted handlers reference.
- Nothing in the runtime or the tools includes or links any of it.

RPCS3 is GPL-2.0-only. Never commit the extracted source, never copy it into this directory, and
never link the oracle into anything but the test's own binaries.
