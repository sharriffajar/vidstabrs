# vidstabrs

**Pure-Rust 2-pass video stabilization engine** targeting drop-in `libvidstab.so.1.1` C ABI compatibility for FFmpeg (`vidstabdetect` / `vidstabtransform`), with zero OpenMP (`libgomp.so.1`) dependencies.

- **Design Doc:** [docs/designs/vidstab_pure_rust_engine.md](docs/designs/vidstab_pure_rust_engine.md)
- **Roadmap:** [docs/ROADMAP.md](docs/ROADMAP.md)
- **Locked ABI Symbols:** [docs/abi_symbols_lock.txt](docs/abi_symbols_lock.txt) (74 `vs*` symbols audited from `/lib/x86_64-linux-gnu/libvidstab.so.1.1`)
- **License:** Dual-licensed under MIT or Apache-2.0.

## Workspace Structure

- **`crates/vidstabrs`**: Public facade crate (`#![forbid(unsafe_code)]`).
- **`crates/vidstabrs-core`**: Pure-Rust motion detection, `.trf` serialization, transform smoothing, and affine frame warping (`#![forbid(unsafe_code)]`).
- **`crates/vidstabrs-capi`**: Drop-in `libvidstab.so.1.1` C ABI layer (`cdylib` + `rlib`, `SONAME libvidstab.so.1.1`). All `unsafe` code is isolated here.
- **`crates/vidstabrs-diff-test`**: Dev-only differential harness comparing `vidstabrs` against system `libvidstab.so.1.1`.
