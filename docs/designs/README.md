# Design Docs

Index dokumen desain untuk `vidstabrs` (pure-Rust drop-in `libvidstab.so.1.1` 2-pass video stabilization engine):

- [vidstab_pure_rust_engine.md](vidstab_pure_rust_engine.md): Arsitektur workspace 4 crate (`vidstabrs-core`, `vidstabrs-capi`, `vidstabrs-diff-test`, facade `vidstabrs`), audit penuh 74 simbol `libvidstab.so.1.1` (termasuk subset inti FFmpeg `vidstabdetect` / `vidstabtransform`), desain algoritma block-matching + smoothing + bilinear/bicubic warp, rencana `vidstabrs-gpu` (`wgpu`), dan `LD_PRELOAD` ke FFmpeg.
