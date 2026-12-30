---
name: loom
description: "Video-to-Code compiler and bit-exact verifier: decompiles H.264/yuv420p MP4s into editable SVG+JSON scene graphs, extracts real H.264 motion vectors, encodes zstd modulo-256 residuals, verifies max_err=0 native-plane reconstruction, and serves a 7-mode loopback inspector. Use when decompiling MP4 videos into code, extracting real codec motion vectors, or proving bit-exact reconstruction. NOT for creating videos (studio), static logo SVG tracing (folio), or APK/firmware RE (xray)."
license: MIT
compatibility: Python 3.10+, FFmpeg/ffprobe, av (PyAV), numpy, opencv-python, vtracer, zstandard, Pillow, scikit-image
---

# LOOM — Video-to-Code Compiler & Bit-Exact Verifier

Decompiles H.264 `yuv420p` MP4s into layered, editable SVG + JSON scene graphs (`loom/1`), real H.264 motion-vector side-data, and optional zstd modulo-256 native-plane residuals that reconstruct bit-exactly (`max_err=0`, SHA-256 matched) without touching the source MP4.

## Scope & Trigger Context

- **Use LOOM** when asked to turn an MP4/H.264 video into editable code/layers, inspect real codec motion vectors (`MOTION_VECTORS`), measure honest vector-vs-residual fidelity (`R/(M+R)`), restyle a single layer while invalidating stale proofs, or prove bit-exact (`max_err=0`) frame reconstruction.
- **Sibling Boundaries**:
  - **`STUDIO`** creates new code-driven videos/MVs from briefs or rigs.
  - **`FOLIO`** traces static logos/rasters to clean standalone SVG.
  - **`XRAY`** reverse-engineers APKs, binaries, firmware, and BLE protocols.

## Verified Paths, Commands & Schemas

- **Package root:** `scripts/loom/` (invoke with `PYTHONPATH=scripts python -B -m loom ...`; schema: [`scripts/loom/schema.json`](scripts/loom/schema.json)).
- **Subcommands:**
  - `decompile <input.mp4> -o <pack> [--mode graph|graph+exact] [--frames START:END] [--budget-mib N] [--overwrite]`
  - `reconstruct <pack> --mode exact|layers --out <file.loomplanes|-> [--overwrite]`
  - `verify <pack> --reference <input.mp4> --reconstructed <file.loomplanes|-> [--all]`
  - `restyle <pack> --layer <shot_id/layer_id> --fill <#rrggbb> -o <out_pack> [--overwrite]`
  - `inspect <pack> [--reference <input.mp4>] [--port 0]`
  - **Self-contained pure-vector v5 mode:** `python -B scripts/loom/vector_v5.py encode <input.mp4> --out-dir <out> [--start 0 --end N] [--k 64] [--mp4]` and standalone zero-reference replay `python -B scripts/loom/vector_v5.py render <out>/vector_v5.ir.zst --hashes <out>/hashes.json [--out-mp4 <replay.mp4>]`.
  - **Compact self-contained LMV6 mode (2.95× smaller than v5, same/better quality):** `python -B scripts/loom/vector_v6.py encode <input.mp4> --out-dir <out> [--start 0 --end N] [--k 64] [--zstd-level 19] [--mp4] [--cmp-mp4]` and standalone zero-reference replay `python -B scripts/loom/vector_v6.py render <out>/vector_v6.ir.zst --hashes <out>/hashes_v6.json [--out-mp4 <replay.mp4>]`.
- **Core contract:** `loom/1` separates **T0** (container/frame SHA-256 tables), **T1** (shots + real H.264 MVs), **T2** (SVG/JSON editable layers), and **T3** (`loom-residual/1` zstd-3 modulo-256 deltas). Exactness is verified strictly on active native `yuv420p` planes via pinned `loom-cpu/1.0`.

## Proven Fast-Path Workflows

### 1. One-Minute Synthetic Try-It-Yourself (`demo_synth`)
Run from the `loom/` skill directory (PowerShell: set `$env:PYTHONPATH = "scripts"` first; Bash: prefix `PYTHONPATH=scripts`):

```sh
python -B examples/demo_synth/generate.py --out demo --wrap-mp4
python -B -m loom decompile demo/demo.mp4 -o demo-pack --mode graph+exact --budget-mib 32
python -B -m loom reconstruct demo-pack --mode exact --out demo.loomplanes
python -B -m loom verify demo-pack --reference demo/demo.mp4 --reconstructed demo.loomplanes --all
python -B -m loom inspect demo-pack --reference demo/demo.mp4 --port 0
```

### 2. Real Footage Slice Workflow
Start with a short slice (`--frames 0:12` or `816:840`) to check `M`, `R`, `R/(M+R)`, and wall-clock time before running longer segments. Use `--mode graph` to skip `t3/` residual storage entirely when only editable vectors and motion vectors are needed.

### 3. Safe Single-Layer Restyle
```sh
python -B -m loom restyle demo-pack --layer 000/l0001 --fill "#e74525" -o demo-edited
```
LOOM automatically deletes `t3/` and `reports/verify.json`, marks `exact.status = "invalidated"`, and blocks `--mode exact` reconstruction on the edited pack so stale proofs can never mask edits.

### 4. Standalone Self-Test
```sh
python -B -m unittest discover -s tests -v
```
Expected: **10/10 PASS** (covers fixture determinism, VFR/B-frame wrappers, modulo-256 delta vectors, full exact reconstruction, residual byte corruption, index length tamper, compound hole retention, restyle invalidation, truncated stream, and timestamp swap).

### 5. Self-Contained Pure-Vector v5 & Compact LMV6 Modes (Zero Residual)
Use `vector_v5.py` when you need explicit drawable polygon/stroke ops, or `vector_v6.py` (`temporal-XOR + zstd L19`) when you want **2.95× smaller archival IR** (`16.14 MB` vs `47.65 MB` at 120f `720p`) with identical/higher quality (`30.40 dB`, `0.8898` SSIM, `100.3%` sat) and fast standalone replay:
```sh
python -B scripts/loom/vector_v6.py encode <input.mp4> --out-dir <out> --start 0 --end 120 --k 64 --mp4
python -B scripts/loom/vector_v6.py render <out>/vector_v6.ir.zst --hashes <out>/hashes_v6.json
```

## Dead-Ends, Pitfalls & Verified Fixes

1. **`v.codec_context.export_mvs = True` in PyAV 17** -> `AttributeError`; container-level option is silently ignored -> Set `v.codec_context.options = {'flags2': '+export_mvs'}` on the video stream before decoding, then read `frame.side_data.get('MOTION_VECTORS').to_ndarray()`.
2. **`vtracer.convert_image_to_svg_py` signature changes in `vtracer 1.0.0`** -> Older kwarg examples fail -> Use `vtracer.convert_bytes` with explicit `vtracer.Config`.
3. **Uncaught `zstd.ZstdError` on corrupt `residual.zstpack`** -> Crashes with raw traceback instead of clean data rejection -> Catch `zstd.ZstdError` and wrap into `ValueError` so CLI exits with code `1` cleanly.
4. **Trusting browser Canvas2D/WebGL for exactness proof** -> GPU AA, float shaders, and color management drift by ±1 LSB -> Treat `inspect` HTML Canvas strictly as a preview; only `loom verify` on native Y/U/V planes earns `max_err=0` / exact status.
5. **Windows PowerShell 5.1 binary piping (`reconstruct --out - | verify --reconstructed -`)** -> PS 5.1 corrupts binary stdout pipes via text re-encoding -> Write to a temp `.loomplanes` file on Windows and delete it immediately after `verify` completes.
6. **VTracer palette quantization drops fine lineart/halftone detail** -> `T2` alone can show lower luma SSIM on dense lineart and 1-frame cuts (e.g., `0.618` vs `0.655` baseline while PSNR rose `+1.22 dB`) -> Always inspect `layers` vs `exact` side by side and report `R/(M+R)` honestly as *storage share*, never "% explained".
7. **Tracing at `640×360` then `INTER_NEAREST ×2` to `1280×720`** -> Staircase 2px edges and lost fine halftone/linework (`Sobel 0.783`, `Laplacian 1.626`) -> Trace directly at target resolution (`1280×720`), drawing `fillPoly(..., LINE_AA)` and 1px thin strokes/dots via `polylines(..., thickness=1, LINE_8)`.
8. **Per-frame `k-means` with `mean` BGR or rotating seed** -> Boiling flicker (`6.703`) and desaturated highlights (`-5.86` on `S>80`) -> Lock `K=64` Lab palette once per hard-cut shot (fixed `seed=0`), exclude top-25% Sobel edge pixels during fitting, take per-cluster `median` BGR, and apply temporal hysteresis (`margin_sq=80.0`).
9. **Saving only palette + polygon counts in `.json.zst`** -> NOT self-contained (cannot replay without source MP4) -> Serialize every drawable op into binary delta-encoded `.ir.zst` and prove `sha256(render(IR)) == sha256(direct)` with zero reference video access.
10. **Accumulating 1,000+ stacked frames in RAM** -> OOM/swap risk on laptops -> Use 2-pass streaming (`320×180` shot detection first, then one shot at a time piped straight to FFmpeg and `zstd.stream_writer`).
11. **Dropping 1px `OP_LINE` ops to shrink `LMV5` IR** -> Outer `RETR_CCOMP` contours skip holes and 1px strokes, crashing PSNR (`30.23 → 21.51 dB`) -> Use `vector_v6.py` (`temporal-XOR` label-plane + `zstd L19`) instead, achieving `2.95×` smaller IR (`16.14 MB` vs `47.65 MB`) with higher PSNR/SSIM.
12. **Sibling `loom/inspect.py` shadowing stdlib `inspect`** -> Direct `python scripts/loom/vector_v5.py` fails on `import numpy` -> Pop `_self_dir` from `sys.path` before importing `cv2`/`numpy`.

## Token-Saving Shortcuts

- Always decompile short slices (`--frames START:END`) first before committing to full-clip encoding.
- Delete temporary `.loomplanes` files right after `verify` — they store raw uncompressed Y/U/V planes (`~3.1 MiB/frame` at 1080p).
- Reuse one `Renderer` and one `ExactReader` instance when exporting multiple inspector frames instead of rebuilding per frame.
- Use `--mode graph` when you only want SVG layers, shot boundaries, and real H.264 MV tracks.
- Never claim `exact` after editing `shots/` or running `restyle`.

## Reference Sub-Modules

- [`references/codec-anatomy.md`](references/codec-anatomy.md) — First-principles MP4/ISOBMFF, H.264/HEVC/AV1, Dual-Representation Theorem, and scene graph IR comparison.
- [`references/format.md`](references/format.md) — `loom/1` Tier 0–3 layout, `schema.json` constraints, CLI flags, `LOOMPLN1` binary format, determinism rules, and viewer API endpoints.
- [`references/benchmarks.md`](references/benchmarks.md) — Measured 1080p real-clip benchmarks, storage breakdown, wall-clock timings, and portability proof.
- [`examples/demo_synth/`](examples/demo_synth/) — Zero-download deterministic synthetic H.264 fixture (compound ring hole, flash, hold, cut, B-frames, optional VFR).

## Weekly Update Check (Read-Only)
- When starting a session on this skill, check if a newer version exists once per week (read-only `git ls-remote` / API check; never auto-pull or overwrite local edits without asking).

## Feedback & Learning (Opt-In)
- **Private feedback (opt-in):** Missing/outdated `~/.config/arsenal/feedback.json` means **off**; never interrupt work or send raw prompts, transcripts, files, IDs, or telemetry. Only when the user explicitly reports a skill issue/improvement while opted in, run `python -B ~/.config/arsenal/report_feedback.py --skill LOOM --kind correction|bug|feature|learning --title "..." --summary "..." [--fix "..."] --submit` (revoke with `--consent off`).

## Auto-Fix First

- **Auto-fix first:** When hitting solvable local blockers (GPU/WebGPU/headless fallback flags like `--use-angle=swiftshader`, Windows DPI `device_scale_factor=1`, `EPERM` lock retry, stale sync/lock drift, missing venv path), diagnose, fix, and verify automatically before reporting — never stop to ask back. (Still never bypass auth/anti-bot/security checks or run destructive/paid actions without consent.)
