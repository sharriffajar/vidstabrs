# Roadmap vidstabrs

Status per 2026-12-27. Versi workspace target awal `0.1.0` (pra-rilis).

Legenda:

- `[x]` selesai dan sudah diverifikasi
- `[ ]` belum selesai atau sengaja ditunda

## Fase 0: Fondasi, Kontrak ABI & Differential Test Harness

- [x] **Audit simbol sistem `libvidstab.so.1.1`** : seluruh **74 simbol `vs*`** dari `/lib/x86_64-linux-gnu/libvidstab.so.1.1` dikunci di [abi_symbols_lock.txt](abi_symbols_lock.txt). FFmpeg lokal terkonfirmasi built dengan `--enable-libvidstab`.
- [x] **Dokumen arsitektur & desain** : [vidstab_pure_rust_engine.md](designs/vidstab_pure_rust_engine.md) memetakan trust boundary, Pass 1 (motion detect), Pass 2 (transform/warp), format `.trf`, dan strategi `wgpu`.
- [x] **Skeleton workspace 4 crate inti** : `vidstabrs-core` (`#![forbid(unsafe_code)]`), `vidstabrs-capi` (`cdylib` + `rlib`, target `SONAME libvidstab.so.1.1`), `vidstabrs-diff-test`, dan facade `vidstabrs`.
- [x] **Verifikasi layout `#[repr(C)]` & probe `dlopen`** : ukuran/offset `VSMotionDetectConfig` (48B), `VSTransformConfig` (88B), `VSFrameInfo` (28B), `VSFrame`, `VSTransform` (56B), `VSVector` (16B), dan `VSArray` (16B) terkunci & terverifikasi langsung terhadap `/lib/x86_64-linux-gnu/libvidstab.so.1.1` + `scripts/dlopen_probe.c` (`/proc/self/maps`, `libgomp=absent`).

## Fase 1: Engine Stabilisasi 2-Pass (`vidstabrs-core`)

- [x] **Pass 1: Local motion detection** : `box_blur_luma`, `init_fields`, `field_contrast`, multi-scale coarse+fine SAD search, threshold `mincontrast`, virtual tripod mode, dan ekspor/parser `.trf` kompatibel (`VID.STAB 1` ASCII + legacy).
- [x] **Global transform estimation & smoothing** : `simple_motions_to_transform`, Huber iteratively-reweighted `motions_to_transform`, Gaussian/Avg/OptimalL1 path smoothing, tripod mode, batas `maxshift` / `maxangle`, dan static/adaptive `optzoom`.
- [x] **Pass 2: Motion-compensated frame warp** : interpolasi `zero`, `linear`, `bilinear`, dan `bicubic` plus opsi border `keep` / `crop` (nilai netral UV=128) untuk format planar & packed.

## Fase 2: Drop-In `libvidstab.so.1.1` & Validasi FFmpeg `LD_PRELOAD`

- [x] **Ekspor simbol inti FFmpeg + kompatibilitas penuh 74 simbol terkunci** di `crates/vidstabrs-capi` (`SONAME libvidstab.so.1.1`, tanpa `libgomp.so.1`, seluruh `unsafe` terkarantina) + `getInterpolationTypeName` dan 6 konstanta `VS_*` / pointer `vs_*` runtime.
- [x] **Corpus parity (`vidstabrs-diff-test`)** : 5 skenario (`handheld_jitter`, `synthetic_pan`, `rotation_wobble`, `luminance_flicker`, `low_contrast`) dengan oracle terisolasi `/lib/x86_64-linux-gnu/libvidstab.so.1.1`. Pada 3/4 skenario bergetar, stabilitas MAD `vidstabrs` mengungguli `libvidstab.so.1.1` sistem (`handheld_jitter`: 19.95 → 2.14 vs sys 4.10; `synthetic_pan`: 8.25 → 6.75 vs sys 7.44; `luminance_flicker`: 12.68 → 1.30 vs sys 3.41).
- [x] **Laporan diff HTML interaktif** : `report.json` + `report.html` dengan SVG trajectory chart `(dx, dy)` perbandingan `sys` vs `rs`.
- [x] **Smoke test live FFmpeg `LD_PRELOAD`** : Pass 1 (`vidstabdetect`), Pass 2 (`vidstabtransform`), dan cross-compat 2 arah (`sys .trf -> rs transform` & `rs .trf -> sys transform`) lulus exit 0.
- [x] **Hardening tests** : frame ganjil/kecil (1×1 s/d 65×49 across semua pixel format), stride ekstrem/slice kosong, input `.trf` korup, format invalid, virtual tripod & adaptive zoom (`crates/vidstabrs-core/tests/hardening.rs`).

## Fase 3: Performa CPU & Backend GPU (`vidstabrs-gpu`)

- [x] **`ScratchPool` & multi-thread frame warp** (`#![forbid(unsafe_code)]`, `std::thread::scope`, tanpa `libgomp.so.1`) di [pool.rs](file:///root/vidstabrs/crates/vidstabrs-core/src/pool.rs) — bit-exact dengan single-thread & upgrade fixed-point 16.16 zero-drift untuk 4K/8K.
- [x] **`vidstabrs-gpu` (`#![forbid(unsafe_code)]`, `wgpu`)** : WGSL compute shader untuk Pass 1 local motion SAD grid (`motion_sad.wgsl`), Pass 2 bicubic affine warp (`warp_bicubic.wgsl`), dan persistent `WarpSession` (zero per-frame GPU allocation). Terverifikasi langsung di **Colab Tesla T4 (Vulkan 1.3 via `libEGL_nvidia.so.0`)**:
  - **1080p (1920×1080, bicubic):** CPU 1T `114.29 ms` → CPU 2T `75.30 ms` (1.52×) → GPU alloc/frame `4.35 ms` (26.28×) → **`WarpSession` `1.24 ms` (92.07× vs 1T, 805.6 FPS)** → pure kernel `0.384 ms` (297.3×, 2,602 FPS), `mean_diff = 0.4920`.
  - **4K (3840×2160, bicubic):** CPU 1T `465.77 ms` → CPU 2T `301.72 ms` (1.54×) → GPU alloc/frame `26.12 ms` (17.83×) → **`WarpSession` `13.09 ms` (35.57× vs 1T, 76.4 FPS)** → pure kernel `3.092 ms` (150.6×, 323 FPS), `mean_diff = 0.8192`.
  - **Pass 1 SAD grid (66 fields, non-periodic):** 1080p `26.50 ms` (**66/66 exact**), 4K `59.34 ms` (**66/66 exact**).

## Opsional & Rilis (`crates.io` / `nvm.web.id`)

- [x] **WASM Motion Vector Visualizer (`crates/vidstabrs-web`, `web/`)** : `#![forbid(unsafe_code)]` via `wasm-bindgen`, API `analyze_trf_json`, `detect_motion_rgba_json`, dan `warp_rgba`, plus UI interaktif `web/index.html` (siap di-deploy ke `https://nvm.web.id/vidstabrs/studio/`).
- [x] **CI & rilis lintas platform** : GitHub Actions (`.github/workflows/ci.yml`), prebuilt `libvidstab.so.1.1` di GitHub Release `v0.1.0`, dan keempat crate `0.1.0` terpublikasi di **crates.io**.
- [ ] **Integrasi ke ekosistem NVM** : halaman `nvm.web.id/vidstabrs/` dan pembaruan node `flt-vidstab` di `/notes/ffmpeg-rust-rewrite-map/` dari *True Blindspot* ke *NVM Lab Shipped [C-ABI Drop-In]*.
