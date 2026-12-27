# Roadmap vidstabrs

Status per 2026-12-27. Versi workspace target awal `0.1.0` (pra-rilis).

Legenda:

- `[x]` selesai dan sudah diverifikasi
- `[ ]` belum selesai atau sengaja ditunda

## Fase 0: Fondasi, Kontrak ABI & Differential Test Harness

- [x] **Audit simbol sistem `libvidstab.so.1.1`** : seluruh **74 simbol `vs*`** dari `/lib/x86_64-linux-gnu/libvidstab.so.1.1` dikunci di [abi_symbols_lock.txt](abi_symbols_lock.txt). FFmpeg lokal terkonfirmasi built dengan `--enable-libvidstab`.
- [x] **Dokumen arsitektur & desain** : [vidstab_pure_rust_engine.md](designs/vidstab_pure_rust_engine.md) memetakan trust boundary, Pass 1 (motion detect), Pass 2 (transform/warp), format `.trf`, dan strategi `wgpu`.
- [x] **Skeleton workspace 4 crate inti** : `vidstabrs-core` (`#![forbid(unsafe_code)]`), `vidstabrs-capi` (`cdylib` + `rlib`, target `SONAME libvidstab.so.1.1`), `vidstabrs-diff-test`, dan facade `vidstabrs`.
- [ ] **Verifikasi layout `#[repr(C)]` & probe `dlopen`** : kunci ukuran/offset `VSMotionDetectConfig`, `VSTransformConfig`, `VSFrameInfo`, `VSFrame`, dan `VSTransform` terhadap header `vid.stab` + `scripts/dlopen_probe.c` (`/proc/self/maps`, tanpa `libgomp.so.1`).

## Fase 1: Engine Stabilisasi 2-Pass (`vidstabrs-core`)

- [ ] **Pass 1: Local motion detection** : deteksi kontras field (SAD grid), local translation/rotation matching, pyramidal search, threshold `mincontrast`, serta ekspor format `.trf` kompatibel (`TRF 1`).
- [ ] **Global transform estimation & smoothing** : konversi `LocalMotions -> VSTransform` (dx, dy, da, zoom), Gaussian low-pass smoothing, tripod mode, dan batas `maxshift` / `maxangle`.
- [ ] **Pass 2: Motion-compensated frame warp** : interpolasi `zero`, `linear`, `bilinear`, dan `bicubic` plus opsi border `keep` / `crop` / `black` dan adaptive zoom.

## Fase 2: Drop-In `libvidstab.so.1.1` & Validasi FFmpeg `LD_PRELOAD`

- [ ] **Ekspor simbol inti FFmpeg + kompatibilitas penuh 74 simbol terkunci** di `crates/vidstabrs-capi` (`SONAME libvidstab.so.1.1`, tanpa `libgomp.so.1`, seluruh `unsafe` terkarantina).
- [ ] **Corpus parity (`vidstabrs-diff-test`)** : synthetic pan, handheld jitter, rotation wobble, luminance flicker, dan low-contrast frame. Target: error estimasi dx/dy <= 0.25 px, sudut <= 0.005 rad, PSNR frame stabilized >= 40 dB vs `libvidstab.so.1.1` sistem.
- [ ] **Laporan diff HTML interaktif** : `report.json` + `report.html` dengan visualisasi trajectory `(dx, dy, da)` sebelum/sesudah smoothing.
- [ ] **Smoke test live FFmpeg `LD_PRELOAD`** : jalankan Pass 1 (`vidstabdetect`) dan Pass 2 (`vidstabtransform`) melalui `LD_PRELOAD=./target/release/libvidstab.so.1.1 ffmpeg ...`.
- [ ] **Hardening & fuzzing** : parser `.trf` korup, frame kosong/ganjil, stride ekstrem, null pointer, tanpa panic/OOM.

## Fase 3: Performa CPU & Backend GPU (`vidstabrs-gpu`, opsional)

- [ ] **`ScratchPool` & multi-thread frame warp** (`#![forbid(unsafe_code)]`, tanpa `libgomp.so.1`).
- [ ] **`vidstabrs-gpu` (`#![forbid(unsafe_code)]`, `wgpu`)** : WGSL compute shader untuk local motion SAD grid (Pass 1) dan bicubic affine warp (Pass 2), target >= 10x CPU pada 4K.

## Opsional & Rilis (`crates.io` / `nvm.web.id`)

- [ ] **WASM Motion Vector Visualizer (`crates/vidstabrs-web`, `web/`)** : preview vektor gerak & kurva smoothing langsung di `https://nvm.web.id/vidstabrs/studio/`.
- [ ] **CI & rilis lintas platform** : GitHub Actions, `cargo-deny`, biner prebuilt `libvidstab.so.1.1`, publikasi **crates.io**.
- [ ] **Integrasi ke ekosistem NVM** : halaman `nvm.web.id/vidstabrs/` dan pembaruan node `flt-vidstab` di `/notes/ffmpeg-rust-rewrite-map/` dari *True Blindspot* ke *NVM Lab Shipped [C-ABI Drop-In]*.
