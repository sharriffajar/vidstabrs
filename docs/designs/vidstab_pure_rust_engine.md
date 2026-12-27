# Desain Arsitektur `vidstabrs`: Pure-Rust Drop-In `libvidstab.so.1.1`

Status: **Draft Awal (2026-12-27)**
Target SONAME: **`libvidstab.so.1.1`**
Konsumen utama: FFmpeg (`vf_vidstabdetect.c` & `vf_vidstabtransform.c`, `--enable-libvidstab`).

## 1. Tujuan & Nilai Strategis

`libvidstab` adalah salah satu **top-tier blindspot** di ekosistem Rust multimedia: algoritma 2-pass yang sangat terisolasi, tidak punya dependensi eksternal selain `libc`/`libm`/`libgomp`, dan dipakai langsung oleh FFmpeg.

`vidstabrs` menggantikan `libvidstab.so.1.1` secara drop-in (`LD_PRELOAD`), menghilangkan **`libgomp.so.1`**, dan menyediakan jalur aman (`#![forbid(unsafe_code)]`) untuk CPU maupun akselerasi `wgpu`.

## 2. Struktur Workspace (4 Crate)

| Crate | Trust Boundary | Tanggung Jawab |
| --- | --- | --- |
| `crates/vidstabrs` | `#![forbid(unsafe_code)]` | Facade publik Rust. |
| `crates/vidstabrs-core` | `#![forbid(unsafe_code)]` | Local motion detector, `.trf` parser/writer, transform estimator & Gaussian smoother, affine frame warper. |
| `crates/vidstabrs-capi` | `unsafe` terkarantina | `cdylib` + `rlib` (`SONAME libvidstab.so.1.1`), layout `#[repr(C)]`, dan seluruh 74 simbol `vs*`. |
| `crates/vidstabrs-diff-test` | Dev-only CLI | Differential harness melawan `/lib/x86_64-linux-gnu/libvidstab.so.1.1` + visualizer kurva `(dx, dy, da)`. |

## 3. Arsitektur 2-Pass

### Pass 1: Motion Detection (`vidstabdetect`)
1. Konversi frame YUV420P/YUV422P/YUV444P (fokus plane Y) dan pilih patch field dengan kontras lokal >= `mincontrast`.
2. Hitung local motion `(dx, dy)` per field via multi-scale pyramidal SAD search.
3. Simpan catatan `LocalMotions` ke file `.trf` kompatibel `TRF 1`.

### Pass 2: Stabilization & Transform (`vidstabtransform`)
1. Baca `.trf`, estimasi global affine transform `(dx, dy, da, zoom)` per frame dengan rejection outlier.
2. Terapkan smoothing low-pass (Gaussian kernel) atau `tripod` mode dengan adaptive zoom (`optzoom`) dan batas `maxshift`/`maxangle`.
3. Warp setiap plane gambar menggunakan interpolasi `linear`, `bilinear`, atau `bicubic`.

## 4. Smoke Test Live FFmpeg `LD_PRELOAD`

```bash
LD_PRELOAD=./target/release/libvidstab.so.1.1 ffmpeg -y -i jitter.mp4 \
  -vf "vidstabdetect=shakiness=5:accuracy=15:result=/tmp/vs.trf" -f null -
LD_PRELOAD=./target/release/libvidstab.so.1.1 ffmpeg -y -i jitter.mp4 \
  -vf "vidstabtransform=input=/tmp/vs.trf:smoothing=10" /tmp/stable.mp4
```
