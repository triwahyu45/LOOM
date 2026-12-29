# LOOM — Video-to-Code Compiler & Bit-Exact Verifier

Decompiles H.264 `yuv420p` MP4 videos into editable SVG + JSON scene graphs (`loom/1`), real H.264 motion vectors, optional zstd modulo-256 native-plane residuals for bit-exact reconstruction (`max_err=0`, SHA-256 matched), and a self-contained pure-vector **v5** IR encoder/decoder.

## Features

- **Layered Scene Graph (`loom/1`)**: Separates **T0** (container/frame SHA-256), **T1** (shots + real H.264 MVs), **T2** (SVG/JSON editable layers), and **T3** (zstd modulo-256 residual deltas).
- **Bit-Exact Verification**: Deterministic CPU reconstruction (`loom-cpu/1.0`) proving `max_err=0` on active native `yuv420p` planes without touching the source MP4.
- **Self-Contained Pure-Vector v5 (`scripts/loom/vector_v5.py`)**: Two-pass low-RAM streaming encoder using shot-locked `K=64` Sobel-filtered median palettes, temporal hysteresis, `RETR_CCOMP` painter-order polygons (`LINE_AA`), and 1px thin strokes (`LINE_8`), with standalone zero-reference SHA-256-verified replay.
- **7-Mode Loopback Inspector**: Interactive local Canvas2D viewer served on `127.0.0.1` for inspecting layers, motion vectors, and diffs.

## Quick Start

Requires Python 3.10+, FFmpeg/ffprobe, `av` (PyAV), `numpy`, `opencv-python`, `vtracer`, `zstandard`, `Pillow`, and `scikit-image`.

```sh
# 1. Synthetic demo + exact proof
PYTHONPATH=scripts python -B examples/demo_synth/generate.py --out demo --wrap-mp4
PYTHONPATH=scripts python -B -m loom decompile demo/demo.mp4 -o demo-pack --mode graph+exact --budget-mib 32
PYTHONPATH=scripts python -B -m loom reconstruct demo-pack --mode exact --out demo.loomplanes
PYTHONPATH=scripts python -B -m loom verify demo-pack --reference demo/demo.mp4 --reconstructed demo.loomplanes --all

# 2. Self-contained pure-vector v5 encode & zero-reference replay
python -B scripts/loom/vector_v5.py encode input.mp4 --out-dir out --start 0 --end 120 --k 64 --mp4
python -B scripts/loom/vector_v5.py render out/vector_v5.ir.zst --hashes out/hashes.json
```

## Benchmarks (120 frames, 1280×720)

| Mode | Mean PSNR | SSIM | Saturation | Flicker | IR (`.zst`) | Proof |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure-Vector `v2` (per-frame `k=14`) | 20.10 dB | — | — | 6.703 | — | — |
| Pure-Vector `v4` (`640×360` `k=48`) | 30.99 dB | 0.8856 | — | 0.863 | non-standalone | — |
| **Pure-Vector `v5` (`1280×720` `k=64`)** | **30.39 dB** | **0.8854** | **99.7%** | **0.701** | **47.65 MB** | **120/120 SHA-256** |
| **Compact `v6` (`LMV6` `temporal-XOR`, `k=64`)** | **30.40 dB** | **0.8898** | **100.3%** | **0.912** | **16.14 MB** | **120/120 SHA-256 (3.3s)** |
| **Full 1,085f `v5`** | **31.22 dB** | **0.8745** | **100.0%** | **0.583** | **555.84 MB** | streaming low-RAM |
| **Full 1,085f `v6` (`LMV6`, `zstd L12`)** | **31.28 dB** | — | **100.6%** | — | **152.12 MB** | **1085/1085 SHA-256 (17.55s)** |
| Exact (`T3` residual, 120f) | ∞ | 1.0000 | 100.0% | ref | 137.49 MB | `max_err=0` |

See [`references/benchmarks.md`](references/benchmarks.md) for full details.

## License

MIT — part of the [ARSENAL](https://github.com/triwahyu45/ARSENAL) skill suite.
