# LOOM End-to-End Benchmarks (Measured)

All numbers below come directly from verified local runs (no estimates or extrapolated projections).

## Environment
- Python: `3.12.0` (`av 17.0.1`, `numpy 2.4.6`, `opencv-python 4.10.0.84`, `vtracer 1.0.0`, `zstandard 0.25.0`, `scipy 1.17.0`, `scikit-image 0.26.0`, `Pillow 12.2.0`)
- Renderer fingerprint: `loom-cpu/1.0` (`fixedGrid=16`, `antialias=2`, `cubicTolerance=0.25`)
- Color pipeline: native `yuv420p`, `bt709`, `tv` limited range, `left` chroma siting, `decodeThreads=1`
- Temp raw `.loomplanes` files deleted immediately after verification.

## 1. Real Multi-Cut 1080p Clip (`slice 816:840`, 24 frames)

- Source: `1920x1080`, `24000/1001 fps`, H.264 `yuv420p`, `bt709`, `tv`, `1,085` frames total
- Slice: `816:840` (`24` frames; `14` detected shots `shot.000`..`shot.013`, covering rapid 1-frame cuts and a tracked motion shot)
- Raw uncompressed native `yuv420p` slice size: `74,649,600 B` (`71.19 MiB`)

### Same-Domain Comparison (`v1` polygon baseline vs `LOOM T2` vs `LOOM Full Exact`)

| Method | Native PSNR (Y/U/V) | Mean Luma SSIM | `max_err` | SHA-256 Exact | Storage |
| --- | ---: | ---: | ---: | ---: | ---: |
| **v1 baseline** (320×180 `k=6` polygon JSON, native 1080p) | `16.3063 dB` (`14.86 / 25.37 / 21.53`) | `0.655398` | `226` | `0 / 24` | `490,922 B` (full 1085f JSON) |
| **LOOM T2 only** (`layers` mode, zero residual) | `17.5214 dB` (`16.23 / 25.57 / 20.89`) | `0.617751` | `215` | `0 / 24` | `14,474,498 B` (`M`, `13.80 MiB`) |
| **LOOM Full Exact** (`T2 + T3` verified) | **`inf`** (`inf / inf / inf`) | **`1.000000`** | **`0`** | **`24 / 24`** | `48,148,813 B` (`M+R`, `45.92 MiB`) |

**Delta (`LOOM T2` vs `v1` baseline):**
- Pooled Native PSNR: **`+1.2151 dB`** (`16.3063 -> 17.5214 dB`)
- Mean Luma SSIM: **`-0.037647`** (`0.655398 -> 0.617751`) — honest trade-off: on fine lineart/halftones and rapid 1-frame cuts, VTracer palette quantization drops low-contrast detail into `T3` residual.

### Exact Storage Breakdown
- Model bytes (`M` = `shots/` + `t1/shots.json`): **`14,474,498 B`** (`13.80 MiB`)
- Residual bytes (`R` = `t3/residual.zstpack` + `t3/residual.index.json`): **`33,674,315 B`** (`32.11 MiB`; `33,666,832 B` zstpack + `7,483 B` index)
- Combined `M + R`: **`48,148,813 B`** (`45.92 MiB`)
- Residual storage share `R / (M + R)`: **`69.94%`** *(storage share, **not** "% explained")*
- Real H.264 MV side-data (`t1/mvs.*`): `729,115 B` (`712.0 KiB`)
- Total pack directory size: `49,029,112 B` (`46.76 MiB`)
- Compression vs raw uncompressed YUV420p (`M + R`): **`1.55x`** (`74,649,600 / 48,148,813`)

### Stage Wall-Clock Timings (`816:840`, 24 frames)
- `decompile` (`--mode graph+exact --budget-mib 256`): `321.91 s`
- `reconstruct` (`--mode exact`): `72.64 s`
- `verify` (`--all`, independent PyAV decode): `17.77 s` (`74,649,600` total Y/U/V samples, `sse=0`, `mismatchCount=0`)

## 2. Portability Proof (2nd Real H.264 1080p MP4, `slice 0:6`)

- Source: `1920x1080`, `24000/1001 fps`, H.264 `yuv420p`, `bt709`, `tv`, `1,085` frames total
- Slice: `0:6` (`6` frames)
- Verification: **`PASS` — `6 / 6` SHA-256 exact**, `max_err = 0`, `mismatchCount = 0`, `nativePSNR = inf`, `meanLumaSSIM = 1.0`, `sse = 0` across `18,662,400` Y/U/V samples.
- Storage: `M = 1,522,762 B`, `R = 5,998,186 B` (`payloadBytes = 5,996,260 B`), `M+R = 7,520,948 B`, `R/(M+R) = 79.75%`, MV side-data `392,550 B`, total pack `8,054,668 B`.
- Wall-clock timings: `decompile = 55.33 s`, `reconstruct = 15.41 s`, `verify = 3.66 s`.

## 3. Standalone Preview Bundle Benchmarks (24 frames)
- 7-mode standalone HTML inspector (`ref`, `layers`, `mvs`, `residual`, `exact`, `diff`, `wire`, JPEG-640 base64): `10.83 MiB`
- 2×2 synced showcase MP4 (`1280x720`, H.264 `yuv420p`, `bt709`, `+faststart`, `12 fps`, `72` frames / `6.000 s`): `6.91 MiB` (`7,240,562 B`)
- Reuse a single `Renderer` and `ExactReader` instance when exporting multiple frames to avoid repeated per-frame initialization overhead.

## 4. Self-Contained Pure-Vector Progression (`v2 -> v3 -> v4 -> v5 -> EXACT`)

Measured on real 1080p→720p footage (same codec/CRF, `y>=70` HUD excluded for sharpness/saturation/flicker metrics):

### 120-Frame Multi-Cut Slice (`f0780:0900`, 20 shots)

| Version | Mean PSNR | Mean SSIM | `flicker_index` | Sobel Ratio | Laplacian Ratio | Sat Retention | MP4 (`720p`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2` (per-frame `k=14`, rotating seed) | `20.10 dB` | — | `6.703` | — | — | — | `4.84 MB` |
| `v3` (shot-locked `k=16` + 3f ink) | `18.54 dB` | — | `3.959` | — | — | — | `4.69 MB` |
| `v4` (`640×360` `k=48`, `INTER_NEAREST ×2`) | `30.99 dB` | `0.8856` | `0.863` | `0.783` | `1.626` | `-1.52 S` | `3.68 MB` |
| **`v5` (`1280×720` `k=64` Sobel-filtered median)** | **`30.39 dB`** | **`0.8854`** | **`0.701`** | **`0.971`** | **`1.176`** | **`99.7%` (`-0.88 S`)** | **`3.99 MB`** |
| **`EXACT` (`T3` zstd-3 mod-256)** | **`inf`** | **`1.0000`** | **`0`** | **`1.000`** | **`1.000`** | **`100.0%`** | `9.22 MB` *(A/B)* |

- `v5` self-contained replay proof: `9,070,185` total vector ops (`47.65 MB` zstd L6, `208.91 MB` raw) verified **`120 / 120` SHA-256 EXACT** via standalone decoder (zero reference video opened).
- `EXACT` 120f proof: `373,248,000` Y/U/V samples verified **`max_err = 0`**, `120 / 120` SHA-256 matched (`137.49 MB` pack vs `355.96 MB` raw YUV420p = `2.589x`).

### Full 1,085-Frame Run (`45.254 s`, 117 shots, `vector_v5.py` streaming mode)

- **Quality:** `mean_psnr_db = 31.22 dB` (min `27.79`, max `42.98`), `mean_ssim = 0.8745`, **`sat_retention_pct = 100.0%`** (`87.8 / 87.8`), **`flicker_index = 0.583`**.
- **Output MP4 sizes:** `33.00 MB` (`1280×720` + audio, down from `39.06 MB` in `v2`) | `58.75 MB` (`1280×1440` A/B + audio).
- **Intra-only vector IR:** `119,367,938` ops (`avg 110,016.5 ops/frame`), `555.84 MB` zstd L6 (`2,417.81 MB` raw). Note: intra-only stores every frame's full op list; temporal op-diff/dedup per shot is the recommended next step for compact archival IR.

## 5. Compact `LMV6` Compression Sweep (120f `f0780:0900`, `1280×720`)

| Variant | IR (`.ir.zst`) | Ratio vs `v5` | Mean PSNR | Mean SSIM | Sat Retention | Proof / Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `v5` (`LMV5`, contour ops + zstd L6) | `47.65 MB` | `1.00×` | `30.39 dB` | `0.8854` | `99.7%` | `120/120 SHA-256 EXACT` |
| `v5_compact` (lossless zigzag delta + zstd L15) | `36.90 MB` | `1.29×` | `30.23 dB` | `0.8866` | `100.0%` | `132.48 MB` raw (`-36.6%`) |
| `v6_nodust` (`drop_dots=True`, `min_area=2`) | `14.96 MB` | `3.19×` | `21.51 dB` | `0.7478` | `94.4%` | **Rejected** (`-8.7 dB` hole/stroke loss) |
| **`v6` (`LMV6` `K=64`, `margin_sq=80`, `temporal-XOR + zstd L19`)** | **`16.14 MB`** | **`2.95×`** | **`30.40 dB`** | **`0.8898`** | **`100.3%`** | **`120/120 SHA-256 EXACT` (`3.3s` decode)** |
| `v6` (`K=64`, `margin_sq=160`, `temporal-XOR + zstd L19`) | `14.74 MB` | `3.23×` | `29.93 dB` | `0.8699` | `100.4%` | Higher flicker (`1.158` vs `0.912`) |
| `v6` (`K=64`, `margin_sq=240`, `temporal-XOR + zstd L19`) | `13.92 MB` | `3.42×` | `29.55 dB` | `0.8570` | `100.4%` | Higher flicker (`1.329` vs `0.912`) |

- `temporal-XOR` consistently beat `mod_delta` (`16.14` vs `16.28 MB`) and `mod_delta_row` (`16.63 MB`) at `zstd L19`.
- Playable outputs (120f): `4.07 MB` (`only_code` MP4) and `6.37 MB` (`ref_vs_code` A/B MP4).

### Full 1,085-Frame Run (`45.254 s`, 117 shots, `vector_v6.py`, `zstd L12`, multi-threaded)

- **IR size:** **`555.84 MB` (`v5`) → `152.12 MB` (`v6`)** (**`3.65×` smaller / `-72.6%`!**), `953.64 MB` raw (vs `2,417.81 MB` in `v5`).
- **Quality:** `mean_psnr_db = 31.28 dB` (min `27.77`, max `44.78`), **`sat_retention_pct = 100.6%`**.
- **Standalone zero-reference proof:** **`1085 / 1085` SHA-256 EXACT** decoded in **`17.55 s`** (`442.9 s` encode).
