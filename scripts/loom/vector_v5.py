"""Self-contained Pure-Vector v5 encoder & standalone zero-reference decoder.

Architecture (verified on 1,085-frame 1080p->720p footage):
  - Two-pass low-RAM streaming: Pass 1 detects hard-cut shots at 320x180
    (MAD + HSV Bhattacharyya); Pass 2 processes one shot at a time.
  - Per-shot locked K=64 Lab palette (fixed seed=0) excluding top-25% Sobel
    edge pixels, using per-cluster median BGR to preserve full saturation.
  - Temporal label hysteresis (margin_sq=80.0) inside each shot to crush flicker.
  - Painter-order RETR_CCOMP outer contours (fillPoly LINE_AA) + preserved 1px
    thin strokes/dots (polylines thickness=1, LINE_8).
  - Streams columnar delta-encoded int16/uint32 binary ops directly into a
    zstd-compressed .ir.zst file (zero reference video needed to replay).

CLI:
  python -B scripts/loom/vector_v5.py encode INPUT.mp4 --out-dir OUT [--start 0 --end N] [--k 64] [--mp4]
  python -B scripts/loom/vector_v5.py render OUT/vector_v5.ir.zst --hashes OUT/hashes.json [--out-mp4 REPLAY.mp4]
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

IR_MAGIC = b"LV5S"
IR_VERSION = 1
OP_POLY = 1
OP_LINE = 0


def detect_shots(frames_tiny: list[np.ndarray]) -> list[tuple[int, int]]:
    """Split frames into contiguous hard-cut shots using MAD + HSV Bhattacharyya."""
    n = len(frames_tiny)
    if n == 0:
        return []
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_tiny]
    hists = []
    for f in frames_tiny:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
        cv2.normalize(h, h, alpha=1.0, norm_type=cv2.NORM_L1)
        hists.append(h)

    cuts = [0]
    for i in range(1, n):
        mad = float(cv2.absdiff(grays[i], grays[i - 1]).mean())
        hdist = float(cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_BHATTACHARYYA))
        if (mad > 20.0 and hdist > 0.24) or mad > 36.0:
            cuts.append(i)
    return [(cuts[i], cuts[i + 1] if i + 1 < len(cuts) else n) for i in range(len(cuts))]


def fit_shot_palette(frames_bgr: list[np.ndarray], k: int = 64, max_samples: int = 80000) -> tuple[np.ndarray, np.ndarray]:
    """Fit one deterministic Lab palette per shot excluding top-25% Sobel edge pixels."""
    n = len(frames_bgr)
    idxs = list(range(n)) if n <= 6 else sorted(set(np.linspace(0, n - 1, 6, dtype=int).tolist()))
    lab_chunks = []
    bgr_chunks = []
    for idx in idxs:
        fr = frames_bgr[idx]
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        thr = float(np.percentile(mag, 75))
        flat_mask = mag <= max(thr, 1e-3)
        if flat_mask.sum() < 100:
            flat_mask = np.ones_like(gray, dtype=bool)
        lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
        lab_chunks.append(lab[flat_mask])
        bgr_chunks.append(fr[flat_mask])

    all_lab = np.vstack(lab_chunks)
    all_bgr = np.vstack(bgr_chunks)
    if len(all_lab) > max_samples:
        rng = np.random.default_rng(0)
        pick = rng.choice(len(all_lab), size=max_samples, replace=False)
        all_lab = all_lab[pick]
        all_bgr = all_bgr[pick]

    pts_lab = all_lab.astype(np.float32)
    unique_count = len(np.unique(all_bgr, axis=0)) if len(all_bgr) <= 4096 else k
    k_use = max(1, min(k, len(pts_lab), unique_count))

    cv2.setRNGSeed(0)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 16, 0.5)
    _, ids, centers_lab = cv2.kmeans(pts_lab, k_use, None, crit, 2, cv2.KMEANS_PP_CENTERS)

    order = np.argsort(centers_lab[:, 0])
    centers_lab = centers_lab[order].astype(np.float32)
    inv = np.empty(k_use, dtype=np.int32)
    for new_i, old_i in enumerate(order):
        inv[old_i] = new_i
    mapped = inv[ids.ravel()]

    centers_bgr = np.zeros((k_use, 3), dtype=np.uint8)
    for ci in range(k_use):
        m = mapped == ci
        if np.any(m):
            centers_bgr[ci] = np.median(all_bgr[m], axis=0).astype(np.uint8)
    return centers_lab, centers_bgr


def assign_with_hysteresis(
    lab_f: np.ndarray,
    centers_lab: np.ndarray,
    prev_labels: np.ndarray | None = None,
    margin_sq: float = 80.0,
) -> np.ndarray:
    """Assign each pixel to nearest palette entry, keeping prev_labels unless delta beats margin."""
    pts = lab_f.reshape(-1, 3).astype(np.float32)
    c_norm2 = np.sum(centers_lab * centers_lab, axis=1)
    n = pts.shape[0]
    out = np.empty(n, dtype=np.uint8)
    chunk = 65536
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        p = pts[i0:i1]
        d_rel = c_norm2[None, :] - 2.0 * (p @ centers_lab.T)
        best = np.argmin(d_rel, axis=1).astype(np.uint8)
        if prev_labels is not None:
            pv = np.minimum(prev_labels[i0:i1], len(centers_lab) - 1)
            idx_r = np.arange(i1 - i0)
            switch = (d_rel[idx_r, pv] - d_rel[idx_r, best]) > margin_sq
            out[i0:i1] = np.where(switch, best, pv)
        else:
            out[i0:i1] = best
    return out


def trace_frame_ops(labels_2d: np.ndarray, k: int) -> tuple[int, list[tuple[int, int, np.ndarray]]]:
    """Extract painter-order RETR_CCOMP outer polygons + 1px strokes/dots."""
    counts = np.bincount(labels_2d.ravel(), minlength=k)
    order = np.argsort(-counts)
    bg_idx = int(order[0])
    ops: list[tuple[int, int, np.ndarray]] = []
    for ci in order[1:]:
        if counts[ci] == 0:
            continue
        mask = (labels_2d == ci).astype(np.uint8) * 255
        contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            continue
        hier = hier[0]
        i = 0
        while i != -1:
            cnt = contours[i]
            pts = cnt.reshape(-1, 2).astype(np.int16)
            if len(pts) >= 3 and cv2.contourArea(cnt) >= 1.0:
                ops.append((int(ci), OP_POLY, pts))
            else:
                ops.append((int(ci), OP_LINE, pts))
            i = hier[i][0]
    return bg_idx, ops


def render_ops(width: int, height: int, palette_bgr: np.ndarray, bg_idx: int, ops: list[tuple[int, int, np.ndarray]]) -> np.ndarray:
    """Render pure vector ops onto a solid blank canvas."""
    bg = tuple(int(v) for v in palette_bgr[bg_idx])
    canvas = np.full((height, width, 3), bg, dtype=np.uint8)
    for pal_idx, is_poly, pts in ops:
        col = tuple(int(v) for v in palette_bgr[pal_idx])
        if is_poly and len(pts) >= 3:
            cv2.fillPoly(canvas, [pts.astype(np.int32)], col, lineType=cv2.LINE_AA)
        elif len(pts) >= 1:
            cv2.polylines(canvas, [pts.astype(np.int32)], False, col, thickness=1, lineType=cv2.LINE_8)
    return canvas


def pack_frame_ops(bg_idx: int, ops: list[tuple[int, int, np.ndarray]]) -> bytes:
    """Pack frame ops as columnar delta-encoded int16/uint32 bytes."""
    n_ops = len(ops)
    meta = bytearray()
    pt_counts = np.empty(n_ops, dtype=np.uint16)
    deltas = []
    for i, (pal_idx, is_poly, pts) in enumerate(ops):
        meta.append(pal_idx & 0xFF)
        meta.append(1 if is_poly else 0)
        p = pts.astype(np.int16).reshape(-1, 2)
        pt_counts[i] = len(p)
        if len(p) == 0:
            continue
        d = np.empty_like(p)
        d[0] = p[0]
        if len(p) > 1:
            d[1:] = p[1:] - p[:-1]
        deltas.append(d)
    delta_bytes = np.vstack(deltas).astype("<i2").tobytes() if deltas else b""
    hdr = struct.pack("<BII", bg_idx & 0xFF, n_ops, len(delta_bytes))
    return b"FR" + hdr + bytes(meta) + pt_counts.astype("<u2").tobytes() + delta_bytes


def unpack_frame_ops(buf: memoryview, pos: int) -> tuple[int, list[tuple[int, int, np.ndarray]], int]:
    """Unpack one frame record from streaming LV5S payload."""
    if bytes(buf[pos:pos + 2]) != b"FR":
        raise ValueError(f"Expected FR marker at offset {pos}")
    pos += 2
    bg_idx, n_ops, delta_len = struct.unpack_from("<BII", buf, pos)
    pos += 9
    meta = buf[pos:pos + 2 * n_ops]
    pos += 2 * n_ops
    pt_counts = np.frombuffer(buf, dtype="<u2", count=n_ops, offset=pos)
    pos += 2 * n_ops
    total_pts = int(pt_counts.sum())
    if delta_len != total_pts * 4:
        raise ValueError("Corrupt LV5S frame delta byte length")
    pts_flat = np.frombuffer(buf, dtype="<i2", count=total_pts * 2, offset=pos).reshape(total_pts, 2) if total_pts else np.zeros((0, 2), dtype=np.int16)
    pos += delta_len

    ops: list[tuple[int, int, np.ndarray]] = []
    cursor = 0
    for i in range(n_ops):
        pal_idx = int(meta[2 * i])
        is_poly = int(meta[2 * i + 1])
        cnt = int(pt_counts[i])
        if cnt > 0:
            p = np.cumsum(pts_flat[cursor:cursor + cnt].astype(np.int32), axis=0).astype(np.int16)
        else:
            p = np.zeros((0, 2), dtype=np.int16)
        cursor += cnt
        ops.append((pal_idx, is_poly, p))
    return bg_idx, ops, pos


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.9 if mse < 1e-6 else float(10.0 * np.log10((255.0 ** 2) / mse))


def _mean_sat(bgr: np.ndarray) -> float:
    return float(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1].mean())


def encode_video(
    input_mp4: Path,
    out_dir: Path,
    start: int = 0,
    end: int | None = None,
    width: int = 1280,
    height: int = 720,
    k: int = 64,
    margin_sq: float = 80.0,
    zstd_level: int = 6,
    write_mp4: bool = False,
) -> dict:
    """Two-pass streaming Pure-Vector v5 encoder."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(input_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_mp4}")
    fps_val = cap.get(cv2.CAP_PROP_FPS) or 24.0
    fps_num, fps_den = (24000, 1001) if abs(fps_val - 23.976) < 0.05 else (round(fps_val * 1000), 1000)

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

    ir_path = out_dir / "vector_v5.ir.zst"
    hashes_path = out_dir / "hashes.json"
    stats_path = out_dir / "stats.json"
    mp4_path = out_dir / "vector_v5_only_code.mp4"

    p_enc = None
    if write_mp4:
        p_enc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-nostats",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
                "-r", f"{fps_num}/{fps_den}", "-i", "pipe:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-movflags", "+faststart", "-threads", "4", str(mp4_path),
            ],
            stdin=subprocess.PIPE,
        )

    cctx = zstd.ZstdCompressor(level=zstd_level)
    raw_bytes = 0
    psnrs: list[float] = []
    sats_ref: list[float] = []
    sats_v5: list[float] = []
    op_counts: list[int] = []
    hashes: list[str] = []

    cap = cv2.VideoCapture(str(input_mp4))
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    with open(ir_path, "wb") as fh:
        with cctx.stream_writer(fh, closefd=False) as zw:
            hdr = struct.pack("<4sHHHIIIIH", IR_MAGIC, IR_VERSION, width, height, fps_num, fps_den, start, n, len(shots))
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
                    prev_labels = labels
                    bg_idx, ops = trace_frame_ops(labels.reshape(height, width), k_use)
                    canvas = render_ops(width, height, centers_bgr, bg_idx, ops)
                    chunk = pack_frame_ops(bg_idx, ops)
                    zw.write(chunk)
                    raw_bytes += len(chunk)

                    hashes.append(hashlib.sha256(canvas.tobytes()).hexdigest())
                    psnrs.append(_psnr(src, canvas))
                    sats_ref.append(_mean_sat(src))
                    sats_v5.append(_mean_sat(canvas))
                    op_counts.append(len(ops))
                    if p_enc is not None and p_enc.stdin is not None:
                        p_enc.stdin.write(canvas.tobytes())
    cap.release()

    if p_enc is not None:
        assert p_enc.stdin is not None
        p_enc.stdin.close()
        if p_enc.wait() != 0:
            raise RuntimeError("ffmpeg encode failed")

    hashes_path.write_text(
        json.dumps({"schema": "loom-v5-sha256", "ir": ir_path.name, "frames": n, "sha256": hashes}, indent=2),
        encoding="utf-8",
    )
    stats = {
        "frames": n,
        "shots": len(shots),
        "resolution": f"{width}x{height}",
        "k": k,
        "mean_psnr_db": round(float(np.mean(psnrs)), 2),
        "sat_retention_pct": round(100.0 * float(np.mean(sats_v5)) / max(1e-6, float(np.mean(sats_ref))), 1),
        "avg_ops": round(float(np.mean(op_counts)), 1),
        "total_ops": int(sum(op_counts)),
        "ir_raw_mb": round(raw_bytes / (1024 * 1024), 3),
        "ir_zst_mb": round(ir_path.stat().st_size / (1024 * 1024), 3),
        "elapsed_s": round(time.time() - t0, 2),
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def render_ir(ir_path: Path, hashes_path: Path | None = None, out_mp4: Path | None = None) -> dict:
    """Standalone zero-reference decoder — never opens any source video."""
    t0 = time.time()
    dctx = zstd.ZstdDecompressor()
    with open(ir_path, "rb") as fh:
        with dctx.stream_reader(fh) as zr:
            raw = zr.read()
    buf = memoryview(raw)
    magic, version, width, height, fps_num, fps_den, _start, n_frames, n_shots = struct.unpack_from("<4sHHHIIIIH", buf, 0)
    if magic != IR_MAGIC or version != IR_VERSION:
        raise ValueError(f"Unsupported IR header: {magic!r} v{version}")
    pos = struct.calcsize("<4sHHHIIIIH")

    expected = None
    if hashes_path is not None:
        hobj = json.loads(hashes_path.read_text(encoding="utf-8"))
        expected = hobj["sha256"]
        if len(expected) != n_frames:
            raise ValueError("Hash count mismatch against IR header")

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

    matched = 0
    f_done = 0
    for _ in range(n_shots):
        if bytes(buf[pos:pos + 2]) != b"SH":
            raise ValueError(f"Expected SH marker at offset {pos}")
        pos += 2
        s, e, k_use = struct.unpack_from("<IIH", buf, pos)
        pos += 10
        pal = np.frombuffer(buf, dtype=np.uint8, count=k_use * 3, offset=pos).reshape(k_use, 3)
        pos += k_use * 3
        for _ in range(e - s):
            bg_idx, ops, pos = unpack_frame_ops(buf, pos)
            canvas = render_ops(width, height, pal, bg_idx, ops)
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
    ap = argparse.ArgumentParser(description="LOOM self-contained pure-vector v5 encoder/decoder")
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
    pe.add_argument("--zstd-level", type=int, default=6)
    pe.add_argument("--mp4", action="store_true")

    pr = sub.add_parser("render")
    pr.add_argument("ir", type=Path)
    pr.add_argument("--hashes", type=Path, default=None)
    pr.add_argument("--out-mp4", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "encode":
        res = encode_video(
            args.input, args.out_dir, args.start, args.end,
            args.width, args.height, args.k, args.margin_sq, args.zstd_level, args.mp4,
        )
        print(json.dumps(res))
    else:
        res = render_ir(args.ir, args.hashes, args.out_mp4)
        print(f"SELF_CONTAINED_PROOF: {res['sha_matched']}/{res['frames']} SHA-256 EXACT | {res['elapsed_s']}s")


if __name__ == "__main__":
    main()
