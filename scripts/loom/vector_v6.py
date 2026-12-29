"""Compact self-contained Pure-Palette v6 encoder & standalone zero-reference decoder.

Uses shot-locked Sobel-filtered median Lab palettes (K=64, uniform random sampling,
fixed seed=0), BLAS-accelerated temporal hysteresis, and streaming temporal-XOR
label-plane delta compression with zstd (LMV6).

Benchmarked at 120f 1280x720 against LMV5 (47.65 MB):
  - 16.14 MB (.ir.zst, 2.95x smaller, -66.1%)
  - 30.40 dB PSNR / 0.8898 SSIM / 100.3% saturation
  - 120/120 SHA-256 exact standalone zero-ref decode in 3.3s (incl. MP4 encode)

CLI:
  python -B scripts/loom/vector_v6.py encode INPUT.mp4 --out-dir OUT [--start 0 --end N] [--k 64] [--mp4] [--cmp-mp4]
  python -B scripts/loom/vector_v6.py render OUT/vector_v6.ir.zst --hashes OUT/hashes.json [--out-mp4 REPLAY.mp4]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import time
from pathlib import Path

# Prevent sibling loom/inspect.py from shadowing stdlib inspect when invoked directly.
_self_dir = str(Path(__file__).resolve().parent)
if sys.path and str(Path(sys.path[0]).resolve()) == _self_dir:
    sys.path.pop(0)

import cv2
import numpy as np
import zstandard as zstd

# Ensure sibling vector_v5 helpers import cleanly in both script and module modes.
_scripts_dir = str(Path(__file__).resolve().parent.parent)
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

from loom.vector_v5 import (  # noqa: E402
    _mean_sat,
    _psnr,
    assign_with_hysteresis,
    detect_shots,
    fit_shot_palette,
)

IR_MAGIC = b"LMV6"
IR_VERSION = 1
HDR_FMT = "<4sBBHHIIIIH"


def encode_video_v6(
    input_mp4: Path,
    out_dir: Path,
    start: int = 0,
    end: int | None = None,
    width: int = 1280,
    height: int = 720,
    k: int = 64,
    margin_sq: float = 80.0,
    zstd_level: int = 19,
    write_mp4: bool = False,
    write_cmp_mp4: bool = False,
) -> dict:
    """Two-pass low-RAM streaming LMV6 temporal-XOR encoder."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_mp4}")
    fps_val = cap.get(cv2.CAP_PROP_FPS) or 24.0
    fps_num, fps_den = (24000, 1001) if abs(fps_val - 23.976) < 0.05 else (round(fps_val * 1000), 1000)
    fps = fps_num / fps_den

    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    tiny_frames: list[np.ndarray] = []
    idx = start
    while end is None or idx < end:
        ok, bgr = cap.read()
        if not ok:
            break
        tiny_frames.append(cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA))
        idx += 1
    cap.release()
    n = len(tiny_frames)
    if n == 0:
        raise RuntimeError("No frames decoded in requested range")
    shots = detect_shots(tiny_frames)
    del tiny_frames

    ir_path = out_dir / "vector_v6.ir.zst"
    hashes_path = out_dir / "hashes_v6.json"
    stats_path = out_dir / "stats_v6.json"
    mp4_path = out_dir / "vector_v6_only_code.mp4"
    cmp_path = out_dir / "vector_v6_ref_vs_code.mp4"

    p_solo = p_cmp = None
    if write_mp4:
        p_solo = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-nostats",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
                "-r", f"{fps_num}/{fps_den}", "-i", "pipe:0",
                "-ss", str(start / fps), "-t", str(n / fps), "-i", str(input_mp4),
                "-map", "0:v:0", "-map", "1:a:0?",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", "-threads", "4", str(mp4_path),
            ],
            stdin=subprocess.PIPE,
        )
    if write_cmp_mp4:
        p_cmp = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-nostats",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height * 2}",
                "-r", f"{fps_num}/{fps_den}", "-i", "pipe:0",
                "-ss", str(start / fps), "-t", str(n / fps), "-i", str(input_mp4),
                "-map", "0:v:0", "-map", "1:a:0?",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", "-threads", "4", str(cmp_path),
            ],
            stdin=subprocess.PIPE,
        )

    cctx = zstd.ZstdCompressor(level=zstd_level, threads=-1)
    raw_bytes = 0
    psnrs: list[float] = []
    sats_ref: list[float] = []
    sats_v6: list[float] = []
    hashes: list[str] = []

    cap = cv2.VideoCapture(str(input_mp4))
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    with open(ir_path, "wb") as fh:
        with cctx.stream_writer(fh, closefd=False) as zw:
            hdr = struct.pack(HDR_FMT, IR_MAGIC, IR_VERSION, 1, width, height, fps_num, fps_den, start, n, len(shots))
            zw.write(hdr)
            raw_bytes += len(hdr)
            for s, e in shots:
                shot_fr = []
                for _ in range(e - s):
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    shot_fr.append(cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA))
                centers_lab, centers_bgr = fit_shot_palette(shot_fr, k=k)
                k_use = len(centers_bgr)
                sh = b"SH" + struct.pack("<IIH", s, e, k_use) + centers_bgr.astype(np.uint8).tobytes()
                zw.write(sh)
                raw_bytes += len(sh)

                prev_labels = None
                for src in shot_fr:
                    lab_f = cv2.cvtColor(src, cv2.COLOR_BGR2LAB)
                    labels = assign_with_hysteresis(lab_f, centers_lab, prev_labels=prev_labels, margin_sq=margin_sq)
                    delta = labels if prev_labels is None else np.bitwise_xor(labels, prev_labels)
                    prev_labels = labels
                    chunk = delta.tobytes()
                    zw.write(chunk)
                    raw_bytes += len(chunk)

                    canvas = centers_bgr[labels].reshape(height, width, 3)
                    hashes.append(hashlib.sha256(canvas.tobytes()).hexdigest())
                    psnrs.append(_psnr(src, canvas))
                    sats_ref.append(_mean_sat(src))
                    sats_v6.append(_mean_sat(canvas))
                    if p_solo is not None and p_solo.stdin is not None:
                        p_solo.stdin.write(canvas.tobytes())
                    if p_cmp is not None and p_cmp.stdin is not None:
                        p_cmp.stdin.write(np.vstack([src, canvas]).tobytes())
    cap.release()

    for p in (p_solo, p_cmp):
        if p is not None:
            assert p.stdin is not None
            p.stdin.close()
            if p.wait() != 0:
                raise RuntimeError("ffmpeg encode failed")

    hashes_path.write_text(
        json.dumps({"schema": "loom-v6-sha256", "ir": ir_path.name, "frames": n, "sha256": hashes}, indent=2),
        encoding="utf-8",
    )
    stats = {
        "frames": n,
        "shots": len(shots),
        "resolution": f"{width}x{height}",
        "k": k,
        "margin_sq": margin_sq,
        "zstd_level": zstd_level,
        "mean_psnr_db": round(float(np.mean(psnrs)), 2),
        "min_psnr_db": round(float(np.min(psnrs)), 2),
        "max_psnr_db": round(float(np.max(psnrs)), 2),
        "sat_retention_pct": round(100.0 * float(np.mean(sats_v6)) / max(1e-6, float(np.mean(sats_ref))), 1),
        "ir_raw_mb": round(raw_bytes / (1024 * 1024), 3),
        "ir_zst_mb": round(ir_path.stat().st_size / (1024 * 1024), 3),
        "elapsed_s": round(time.time() - t0, 2),
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def render_ir_v6(ir_path: Path, hashes_path: Path | None = None, out_mp4: Path | None = None) -> dict:
    """Standalone zero-reference LMV6 decoder — never opens any source video."""
    t0 = time.time()
    dctx = zstd.ZstdDecompressor()
    with open(ir_path, "rb") as fh:
        with dctx.stream_reader(fh) as zr:
            raw = zr.read()
    mv = memoryview(raw)
    magic, version, mode_id, width, height, fps_num, fps_den, _start, n_frames, n_shots = struct.unpack_from(HDR_FMT, mv, 0)
    if magic != IR_MAGIC or version != IR_VERSION or mode_id != 1:
        raise ValueError(f"Unsupported LMV6 header: {magic!r} v{version} mode={mode_id}")
    pos = struct.calcsize(HDR_FMT)

    expected = None
    if hashes_path is not None:
        hobj = json.loads(hashes_path.read_text(encoding="utf-8"))
        expected = hobj["sha256"]
        if len(expected) != n_frames:
            raise ValueError("Hash count mismatch against LMV6 header")

    p_enc = None
    if out_mp4 is not None:
        p_enc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-nostats",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
                "-r", f"{fps_num}/{fps_den}", "-i", "pipe:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-movflags", "+faststart", "-threads", "4", str(out_mp4),
            ],
            stdin=subprocess.PIPE,
        )

    n_px = width * height
    matched = 0
    f_done = 0
    for _ in range(n_shots):
        if bytes(mv[pos:pos + 2]) != b"SH":
            raise ValueError(f"Expected SH marker at offset {pos}")
        pos += 2
        s, e, k_use = struct.unpack_from("<IIH", mv, pos)
        pos += 10
        pal = np.frombuffer(mv, dtype=np.uint8, count=k_use * 3, offset=pos).reshape(k_use, 3)
        pos += k_use * 3
        prev = None
        for _ in range(e - s):
            chunk = np.frombuffer(mv, dtype=np.uint8, count=n_px, offset=pos)
            pos += n_px
            lb = chunk.copy() if prev is None else np.bitwise_xor(prev, chunk)
            prev = lb
            canvas = pal[lb].reshape(height, width, 3)
            if expected is not None:
                got = hashlib.sha256(canvas.tobytes()).hexdigest()
                if got != expected[f_done]:
                    raise AssertionError(f"SHA-256 mismatch at frame {f_done}")
                matched += 1
            if p_enc is not None and p_enc.stdin is not None:
                p_enc.stdin.write(canvas.tobytes())
            f_done += 1

    if p_enc is not None:
        assert p_enc.stdin is not None
        p_enc.stdin.close()
        if p_enc.wait() != 0:
            raise RuntimeError("ffmpeg replay encode failed")

    return {"frames": f_done, "sha_matched": matched, "elapsed_s": round(time.time() - t0, 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description="LOOM compact self-contained LMV6 temporal-XOR encoder/decoder")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("encode")
    pe.add_argument("input", type=Path)
    pe.add_argument("--out-dir", type=Path, required=True)
    pe.add_argument("--start", type=int, default=0)
    pe.add_argument("--end", type=int, default=None)
    pe.add_argument("--width", type=int, default=1280)
    pe.add_argument("--height", type=int, default=720)
    pe.add_argument("--k", type=int, default=64)
    pe.add_argument("--margin-sq", type=float, default=80.0)
    pe.add_argument("--zstd-level", type=int, default=19)
    pe.add_argument("--mp4", action="store_true")
    pe.add_argument("--cmp-mp4", action="store_true")

    pr = sub.add_parser("render")
    pr.add_argument("ir", type=Path)
    pr.add_argument("--hashes", type=Path, default=None)
    pr.add_argument("--out-mp4", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "encode":
        res = encode_video_v6(
            args.input, args.out_dir, args.start, args.end,
            args.width, args.height, args.k, args.margin_sq, args.zstd_level,
            args.mp4, args.cmp_mp4,
        )
        print(json.dumps(res))
    else:
        res = render_ir_v6(args.ir, args.hashes, args.out_mp4)
        print(f"SELF_CONTAINED_PROOF: {res['sha_matched']}/{res['frames']} SHA-256 EXACT | {res['elapsed_s']}s")


if __name__ == "__main__":
    main()
