"""LOOM read-only local HTTP Inspector server and standalone HTML exporter.

Stdlib-only server module binding strictly to loopback (127.0.0.1 / localhost / ::1).
Core LOOM modules (probe, motion, layers, raster, residual) and scientific libs
are imported lazily inside functions so importing `loom.inspect` never fails.
"""

from __future__ import annotations

import argparse
import base64
import collections
import html
import io
import json
import mimetypes
import os
import re
import struct
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

VIEWER_DIR = Path(__file__).resolve().parent / "viewer"

ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
ALLOWED_MODES = frozenset({"ref", "layers", "mvs", "residual", "exact", "diff", "wire"})
SAFE_SHOT_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SAFE_ORD_RE = re.compile(r"^\d{1,9}$")
MAX_CACHE_ENTRIES = 64
MAX_CACHE_BYTES = 32 * 1024 * 1024
DEFAULT_MAX_PREVIEW_WIDTH = 1280

STATIC_ALLOWLIST = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
}

_MV_STRUCT = struct.Struct("<iHHhhhhIiii")  # 36 bytes? fallback only if loom.motion absent
# Locked contract order: source,w,h,src_x,src_y,dst_x,dst_y,flags,motion_x,motion_y,motion_scale
_MV_DTYPE_NAMES = (
    "source",
    "w",
    "h",
    "src_x",
    "src_y",
    "dst_x",
    "dst_y",
    "flags",
    "motion_x",
    "motion_y",
    "motion_scale",
)


def _is_loopback_host(host: str) -> bool:
    return (host or "").strip().lower() in ALLOWED_LOOPBACK_HOSTS


def _safe_join(root: Path, *parts: str) -> Path:
    root_resolved = root.resolve()
    candidate = root_resolved.joinpath(*parts).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise PermissionError(f"Path escapes pack root: {parts!r}") from exc
    return candidate


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _read_jsonl_index(path: Path) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    if not path.is_file():
        return result
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ordinal = rec.get("ordinal", rec.get("frame_ordinal", rec.get("display_ordinal", idx)))
            try:
                ord_int = int(ordinal)
            except (TypeError, ValueError):
                ord_int = idx
            result[ord_int] = rec
    return result


def _file_size_or_zero(path: Path) -> int:
    try:
        return path.stat().st_size if path.is_file() else 0
    except OSError:
        return 0


def _dir_size(path: Path) -> int:
    if not path.is_dir():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def _to_png_bytes(rgb_array: Any, max_width: int = DEFAULT_MAX_PREVIEW_WIDTH) -> bytes:
    """Encode an HxWx3 uint8 RGB numpy array to bounded PNG bytes."""
    import numpy as np
    from PIL import Image

    arr = np.asarray(rgb_array)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        img = Image.fromarray(arr, mode="L").convert("RGB")
    elif arr.shape[2] == 4:
        img = Image.fromarray(arr[:, :, :3], mode="RGB")
    else:
        img = Image.fromarray(arr, mode="RGB")
    if max_width > 0 and img.width > max_width:
        scale = max_width / float(img.width)
        new_h = max(1, int(round(img.height * scale)))
        img = img.resize((max_width, new_h), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def _placeholder_png(width: int, height: int, title: str, subtitle: str = "") -> bytes:
    """Generate a clean dark diagnostic PNG without failing when optional backends are absent."""
    from PIL import Image, ImageDraw

    w = max(320, min(int(width or 640), 1280))
    h = max(180, min(int(height or 360), 720))
    img = Image.new("RGB", (w, h), (18, 22, 30))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(12, 12), (w - 13, h - 13)], outline=(52, 62, 82), width=2)
    draw.text((28, h // 2 - 20), title, fill=(224, 232, 245))
    if subtitle:
        draw.text((28, h // 2 + 8), subtitle, fill=(142, 156, 180))
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def _yuv420_to_rgb(y: Any, u: Any, v: Any, color_cfg: dict[str, Any] | None = None) -> Any:
    """Convert native 8-bit YUV420p active planes to RGB uint8 honoring matrix/range."""
    import cv2
    import numpy as np

    h, w = y.shape
    u_up = cv2.resize(u, (w, h), interpolation=cv2.INTER_NEAREST)
    v_up = cv2.resize(v, (w, h), interpolation=cv2.INTER_NEAREST)

    cfg = color_cfg or {}
    matrix = str(cfg.get("matrix", cfg.get("colorspace", "bt709"))).lower()
    crange = str(cfg.get("range", cfg.get("color_range", "tv"))).lower()
    full_range = crange in {"pc", "full", "jpeg"}

    yf = y.astype(np.float32)
    uf = u_up.astype(np.float32) - 128.0
    vf = v_up.astype(np.float32) - 128.0

    if not full_range:
        yf = (yf - 16.0) * (255.0 / 219.0)
        uf = uf * (255.0 / 224.0)
        vf = vf * (255.0 / 224.0)

    if "601" in matrix or "smpte170" in matrix or "bt470" in matrix:
        kr, kb = 0.299, 0.114
    else:
        # Default BT.709
        kr, kb = 0.2126, 0.0722
    kg = 1.0 - kr - kb

    r = yf + (2.0 * (1.0 - kr)) * vf
    b = yf + (2.0 * (1.0 - kb)) * uf
    g = yf - (2.0 * kb * (1.0 - kb) / kg) * uf - (2.0 * kr * (1.0 - kr) / kg) * vf

    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _compute_plane_metrics(a_yuv: tuple[Any, Any, Any], b_yuv: tuple[Any, Any, Any]) -> dict[str, Any]:
    """Compute unscaled native-plane PSNR, luma SSIM (7x7), and max absolute error."""
    import numpy as np

    ay, au, av = a_yuv
    by, bu, bv = b_yuv

    dy = ay.astype(np.int16) - by.astype(np.int16)
    du = au.astype(np.int16) - bu.astype(np.int16)
    dv = av.astype(np.int16) - bv.astype(np.int16)

    max_err_y = int(np.max(np.abs(dy)))
    max_err_u = int(np.max(np.abs(du)))
    max_err_v = int(np.max(np.abs(dv)))
    max_err = max(max_err_y, max_err_u, max_err_v)

    sse = float(
        np.sum(dy.astype(np.float64) ** 2)
        + np.sum(du.astype(np.float64) ** 2)
        + np.sum(dv.astype(np.float64) ** 2)
    )
    count = float(dy.size + du.size + dv.size)
    mse = sse / count if count > 0 else 0.0
    if mse == 0.0:
        psnr: float | None = None  # infinity represented explicitly as null + exact flag
        psnr_inf = True
    else:
        import math

        psnr = round(10.0 * math.log10((255.0 * 255.0) / mse), 4)
        psnr_inf = False

    ssim_val: float | None = None
    try:
        from skimage.metrics import structural_similarity

        ssim_val = round(float(structural_similarity(ay, by, win_size=7, data_range=255)), 6)
    except Exception:
        ssim_val = None

    return {
        "psnr": psnr,
        "psnr_inf": psnr_inf,
        "ssim": ssim_val,
        "max_err": max_err,
        "max_err_planes": {"y": max_err_y, "u": max_err_u, "v": max_err_v},
        "mse": round(mse, 6),
    }


def _colorize_abs_error(err_u8: Any) -> Any:
    """Map uint8 abs native error (0..255) to a high-contrast heatmap RGB array."""
    import cv2
    import numpy as np

    scaled = np.clip(err_u8.astype(np.float32) * 4.0, 0, 255).astype(np.uint8)
    # Use INFERNO for perceptual clarity of small errors, keeping exact 0 pure black.
    heat_bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    heat_bgr[err_u8 == 0] = (0, 0, 0)
    return cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)


def _signed_residual_rgb(x_y: Any, b_y: Any, gain: int = 16) -> Any:
    """Signed residual X' - B centered at neutral gray 128, scaled by gain."""
    import numpy as np

    signed = x_y.astype(np.int16) - b_y.astype(np.int16)
    vis = np.clip(128 + signed * int(gain), 0, 255).astype(np.uint8)
    return np.stack([vis, vis, vis], axis=-1)


def _parse_svg_path_bbox(d: str) -> list[float] | None:
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", d or "")]
    if len(nums) < 2:
        return None
    xs = nums[0::2]
    ys = nums[1::2]
    if not xs or not ys:
        return None
    return [min(xs), min(ys), max(xs), max(ys)]


class _ByteLRU:
    """Bounded in-memory byte cache for rendered frame PNGs."""

    def __init__(self, max_entries: int = MAX_CACHE_ENTRIES, max_bytes: int = MAX_CACHE_BYTES) -> None:
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._total = 0
        self._lock = threading.Lock()
        self._data: collections.OrderedDict[str, tuple[bytes, dict[str, str]]] = collections.OrderedDict()

    def get(self, key: str) -> tuple[bytes, dict[str, str]] | None:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            self._data.move_to_end(key)
            return item

    def put(self, key: str, payload: bytes, headers: dict[str, str]) -> None:
        size = len(payload)
        if size > self._max_bytes:
            return
        with self._lock:
            old = self._data.pop(key, None)
            if old is not None:
                self._total -= len(old[0])
            self._data[key] = (payload, headers)
            self._total += size
            while len(self._data) > self._max_entries or self._total > self._max_bytes:
                _, (evicted, _) = self._data.popitem(last=False)
                self._total -= len(evicted)


class LoomPackContext:
    """Read-only accessor and lazy frame renderer for a LOOM pack directory."""

    def __init__(self, pack_dir: str | Path, ref_path: str | Path | None = None) -> None:
        self.pack_dir = Path(pack_dir).resolve()
        if not self.pack_dir.is_dir():
            raise FileNotFoundError(f"Pack directory not found: {self.pack_dir}")
        self.ref_path = Path(ref_path).resolve() if ref_path else None
        if self.ref_path is not None and not self.ref_path.is_file():
            self.ref_path = None

        self.manifest: dict[str, Any] = _read_json(_safe_join(self.pack_dir, "manifest.json"), {}) or {}
        self.verify_report: dict[str, Any] = _read_json(_safe_join(self.pack_dir, "reports", "verify.json"), {}) or {}
        self.benchmark_report: dict[str, Any] = (
            _read_json(_safe_join(self.pack_dir, "reports", "benchmark.json"), {}) or {}
        )
        self.frames_meta: dict[int, dict[str, Any]] = _read_jsonl_index(
            _safe_join(self.pack_dir, "t0", "frames.jsonl")
        )
        self.shots_raw: Any = _read_json(_safe_join(self.pack_dir, "t1", "shots.json"), None)
        self.shots: list[dict[str, Any]] = self._normalize_shots(self.shots_raw)
        self.residual_index: dict[str, Any] | None = _read_json(
            _safe_join(self.pack_dir, "t3", "residual.index.json"), None
        )
        self.mvs_index: dict[str, Any] | None = _read_json(
            _safe_join(self.pack_dir, "t1", "mvs.index.json"), None
        )

        self._layers_cache: dict[str, dict[str, Any]] = {}
        self._ref_lock = threading.Lock()
        self._ref_frames: collections.OrderedDict[int, tuple[Any, Any, Any]] = collections.OrderedDict()
        self._exact_lock = threading.Lock()
        self._exact_frames: collections.OrderedDict[int, tuple[Any, Any, Any]] = collections.OrderedDict()
        self._base_lock = threading.Lock()
        self._base_frames: collections.OrderedDict[str, tuple[Any, Any, Any]] = collections.OrderedDict()
        self.png_cache = _ByteLRU()

        self.width, self.height = self._detect_dimensions()
        self.ordinals: list[int] = self._detect_ordinals()
        self.color_cfg: dict[str, Any] = self._detect_color_cfg()
        self.storage = self._compute_storage_summary()

    def _detect_dimensions(self) -> tuple[int, int]:
        stream = self.manifest.get("stream") or self.manifest.get("video") or {}
        w = self.manifest.get("width") or stream.get("width") or 640
        h = self.manifest.get("height") or stream.get("height") or 360
        try:
            return int(w), int(h)
        except (TypeError, ValueError):
            return 640, 360

    def _detect_ordinals(self) -> list[int]:
        if self.frames_meta:
            return sorted(self.frames_meta.keys())
        frame_range = self.manifest.get("frame_range") or self.manifest.get("frames_range") or self.manifest.get("selection")
        if isinstance(frame_range, dict) and "start" in frame_range and "end" in frame_range:
            return list(range(int(frame_range["start"]), int(frame_range["end"])))
        if isinstance(frame_range, list) and len(frame_range) == 2:
            return list(range(int(frame_range[0]), int(frame_range[1])))
        if isinstance(self.manifest.get("frame_count"), int):
            return list(range(int(self.manifest["frame_count"])))
        if self.shots:
            s_min = min(int(s["start"]) for s in self.shots)
            s_max = max(int(s["end"]) for s in self.shots)
            return list(range(s_min, s_max))
        return []

    def _detect_color_cfg(self) -> dict[str, Any]:
        stream = self.manifest.get("stream") or self.manifest.get("video") or {}
        color = self.manifest.get("color") or stream.get("color") or {}
        if isinstance(color, dict) and color:
            return color
        return {
            "matrix": stream.get("colorMatrix") or stream.get("color_space") or stream.get("matrix") or "bt709",
            "range": stream.get("colorRange") or stream.get("color_range") or stream.get("range") or "tv",
            "primaries": stream.get("colorPrimaries") or stream.get("color_primaries") or "bt709",
            "transfer": stream.get("colorTransfer") or stream.get("color_transfer") or "bt709",
            "chroma": stream.get("chromaLocation") or stream.get("chroma_location") or "left",
        }

    def _normalize_shots(self, raw: Any) -> list[dict[str, Any]]:
        if isinstance(raw, dict):
            items = raw.get("shots") or raw.get("items") or []
        elif isinstance(raw, list):
            items = raw
        else:
            items = []
        normalized: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            sid = str(item.get("id", item.get("shot_id", f"{idx:03d}")))
            start = int(item.get("start", item.get("start_frame", item.get("start_ordinal", 0))))
            if "end" in item:
                end = int(item["end"])
            elif "end_frame" in item:
                end = int(item["end_frame"])
            elif "end_ordinal" in item:
                end = int(item["end_ordinal"])
            else:
                end = start + int(item.get("count", item.get("frame_count", 1)))
            normalized.append(
                {
                    "id": sid,
                    "start": start,
                    "end": end,
                    "start_pts": item.get("start_pts"),
                    "end_pts": item.get("end_pts"),
                    "cut_reason": item.get("cut_reason", item.get("reason", "")),
                    "camera_model": item.get("camera_model", item.get("model", "")),
                    "layer_count": item.get("layer_count"),
                }
            )
        if not normalized:
            shots_dir = _safe_join(self.pack_dir, "shots")
            if shots_dir.is_dir():
                for child in sorted(shots_dir.iterdir()):
                    if child.is_dir() and child.name.startswith("shot."):
                        sid = child.name[5:]
                        normalized.append(
                            {
                                "id": sid,
                                "start": 0,
                                "end": max(1, len(self.frames_meta)),
                                "start_pts": None,
                                "end_pts": None,
                                "cut_reason": "",
                                "camera_model": "",
                                "layer_count": None,
                            }
                        )
        return normalized

    def _compute_storage_summary(self) -> dict[str, Any]:
        m_bytes = _dir_size(_safe_join(self.pack_dir, "shots")) + _file_size_or_zero(
            _safe_join(self.pack_dir, "t1", "shots.json")
        )
        r_bytes = _file_size_or_zero(_safe_join(self.pack_dir, "t3", "residual.zstpack")) + _file_size_or_zero(
            _safe_join(self.pack_dir, "t3", "residual.index.json")
        )
        mv_bytes = _file_size_or_zero(_safe_join(self.pack_dir, "t1", "mvs.zstpack")) + _file_size_or_zero(
            _safe_join(self.pack_dir, "t1", "mvs.index.json")
        )
        total = m_bytes + r_bytes
        r_share = round(r_bytes / total, 6) if total > 0 else 0.0
        return {
            "m_bytes": m_bytes,
            "r_bytes": r_bytes,
            "mv_bytes": mv_bytes,
            "r_share": r_share,
            "r_share_label": "storage share (not % explained)",
        }

    def is_edited(self) -> bool:
        if self.manifest.get("edited") is True:
            return True
        if self.manifest.get("restyle_parent") or self.manifest.get("restyled_from") or self.manifest.get("edit"):
            return True
        exact_info = self.manifest.get("exact")
        if isinstance(exact_info, dict) and str(exact_info.get("status", "")).lower() == "invalidated":
            return True
        status = str(self.manifest.get("mode", "")).lower()
        return status == "edited"

    def has_residual(self) -> bool:
        if self.is_edited():
            return False
        pack_path = _safe_join(self.pack_dir, "t3", "residual.zstpack")
        idx_path = _safe_join(self.pack_dir, "t3", "residual.index.json")
        return pack_path.is_file() and idx_path.is_file()

    def is_exact_verified(self) -> bool:
        if self.is_edited() or not self.has_residual():
            return False
        vr = self.verify_report
        if not isinstance(vr, dict) or not vr:
            return False
        # Strict loom-core contract (#399)
        if vr.get("pass") is not True:
            return False
        if str(vr.get("mode", "")).lower() != "exact":
            return False
        frame_count = vr.get("frameCount")
        expected_count = vr.get("expectedFrameCount")
        sha_matches = vr.get("shaMatches")
        mismatch_count = vr.get("mismatchCount", vr.get("mismatch_count"))
        max_err = vr.get("max_err")
        if not all(isinstance(v, int) for v in (frame_count, expected_count, sha_matches, mismatch_count, max_err)):
            return False
        if frame_count <= 0 or frame_count != expected_count or sha_matches != frame_count:
            return False
        return max_err == 0 and mismatch_count == 0

    def has_mvs(self) -> bool:
        return _safe_join(self.pack_dir, "t1", "mvs.index.json").is_file() and _safe_join(
            self.pack_dir, "t1", "mvs.zstpack"
        ).is_file()

    def shot_for_ordinal(self, ordinal: int) -> dict[str, Any] | None:
        for s in self.shots:
            if int(s["start"]) <= ordinal < int(s["end"]):
                return s
        return self.shots[0] if self.shots else None

    def normalize_shot_id(self, raw_shot: str) -> str:
        sid = raw_shot.strip()
        if sid.startswith("shot."):
            sid = sid[5:]
        if not SAFE_SHOT_RE.fullmatch(sid):
            raise ValueError(f"Invalid shot id: {raw_shot!r}")
        return sid

    def get_layers(self, raw_shot: str, with_paths: bool = True) -> dict[str, Any]:
        sid = self.normalize_shot_id(raw_shot)
        if sid not in self._layers_cache:
            shot_dir = _safe_join(self.pack_dir, "shots", f"shot.{sid}")
            layers_path = _safe_join(shot_dir, "layers.json")
            data = _read_json(layers_path, None)
            if data is None:
                raise FileNotFoundError(f"No layers.json for shot {sid}")
            self._layers_cache[sid] = data
        raw = self._layers_cache[sid]
        data = dict(raw) if isinstance(raw, dict) else {"nodes": raw}
        nodes = data.get("nodes") or data.get("layers") or []
        enriched_nodes: list[dict[str, Any]] = []
        shot_dir = _safe_join(self.pack_dir, "shots", f"shot.{sid}")
        for node in nodes:
            if not isinstance(node, dict):
                continue
            item = dict(node)
            if with_paths and not item.get("d"):
                asset = item.get("asset") or item.get("path") or ""
                if isinstance(asset, str) and asset.endswith(".svg") and ".." not in asset:
                    try:
                        svg_path = _safe_join(shot_dir, asset)
                        if svg_path.is_file():
                            svg_text = svg_path.read_text(encoding="utf-8", errors="ignore")
                            ds = re.findall(r'd="([^"]+)"', svg_text)
                            if ds:
                                item["paths_d"] = ds
                                item["d"] = ds[0]
                                item["subpath_count"] = sum(d.count("M") + d.count("m") for d in ds)
                    except (OSError, PermissionError):
                        pass
            if not item.get("bbox") and item.get("d"):
                bb = _parse_svg_path_bbox(item["d"])
                if bb:
                    item["bbox"] = bb
            enriched_nodes.append(item)
        data["shot_id"] = sid
        data["nodes"] = enriched_nodes
        return data

    def public_manifest(self) -> dict[str, Any]:
        fps = self.manifest.get("fps")
        stream = self.manifest.get("stream") or self.manifest.get("video") or {}
        if fps is None:
            fps = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "24/1"
        has_ref = self.ref_path is not None
        has_res = self.has_residual()
        edited = self.is_edited()
        exact_verified = self.is_exact_verified()
        return {
            "format": self.manifest.get("format", "loom/1"),
            "width": self.width,
            "height": self.height,
            "fps": fps,
            "color": self.color_cfg,
            "frame_count": len(self.ordinals),
            "frame_ordinals": self.ordinals,
            "frame_min": self.ordinals[0] if self.ordinals else 0,
            "frame_max": self.ordinals[-1] if self.ordinals else 0,
            "shot_count": len(self.shots),
            "has_ref": has_ref,
            "has_mvs": self.has_mvs(),
            "has_residual": has_res,
            "has_exact": has_res and not edited,
            "exact_verified": exact_verified,
            "is_edited": edited,
            "modes": {
                "ref": {"enabled": has_ref, "reason": "" if has_ref else "Reference video not attached"},
                "layers": {"enabled": True, "reason": ""},
                "mvs": {"enabled": self.has_mvs(), "reason": "" if self.has_mvs() else "No MV side-data in pack"},
                "residual": {
                    "enabled": has_res,
                    "reason": "Edited pack invalidates T3 residual"
                    if edited
                    else ("" if has_res else "Graph-only pack (no T3 residual)"),
                },
                "exact": {
                    "enabled": has_res and not edited,
                    "verified": exact_verified,
                    "reason": "Edited pack invalidates exact proof"
                    if edited
                    else ("" if has_res else "Graph-only pack (no T3 correction)"),
                },
                "diff": {
                    "enabled": has_ref,
                    "reason": "" if has_ref else "Reference video not attached",
                },
                "wire": {"enabled": True, "reason": ""},
            },
            "storage": self.storage,
            "verify": {
                "status": "PASS"
                if exact_verified
                else ("INVALIDATED" if edited else self.verify_report.get("status", "UNVERIFIED")),
                "pass": bool(self.verify_report.get("pass", False)),
                "mode": self.verify_report.get("mode"),
                "frame_count": self.verify_report.get("frameCount"),
                "expected_frame_count": self.verify_report.get("expectedFrameCount"),
                "sha_matches": self.verify_report.get("shaMatches"),
                "max_err": self.verify_report.get("max_err"),
                "mismatch_count": self.verify_report.get("mismatchCount", self.verify_report.get("mismatch_count")),
                "pooled_psnr": self.verify_report.get("nativePSNR", self.verify_report.get("pooled_psnr")),
                "mean_ssim": self.verify_report.get("meanLumaSSIM", self.verify_report.get("mean_ssim")),
            },
        }

    def _planes_to_rgb(self, planes: tuple[Any, Any, Any]) -> Any:
        try:
            from loom import raster as loom_raster  # type: ignore

            fn = getattr(loom_raster, "planes_to_rgb", None)
            if callable(fn):
                stream = self.manifest.get("stream") or self.manifest.get("video") or self.color_cfg
                return fn(planes, stream)
        except Exception:
            pass
        return _yuv420_to_rgb(planes[0], planes[1], planes[2], self.color_cfg)

    def get_ref_yuv(self, ordinal: int) -> tuple[Any, Any, Any] | None:
        if self.ref_path is None:
            return None
        with self._ref_lock:
            cached = self._ref_frames.get(ordinal)
            if cached is not None:
                self._ref_frames.move_to_end(ordinal)
                return cached
        # Try lazy loom.probe helper first (loom-core contract: decode_video + active_planes)
        planes = None
        try:
            from loom import probe as loom_probe  # type: ignore

            decode_fn = getattr(loom_probe, "decode_video", None)
            active_fn = getattr(loom_probe, "active_planes", None)
            if callable(decode_fn) and callable(active_fn):
                for cur_ord, frame in decode_fn(str(self.ref_path), start=ordinal, end=ordinal + 1, export_mvs=False):
                    if int(cur_ord) == ordinal:
                        res = active_fn(frame)
                        if isinstance(res, tuple) and len(res) >= 3:
                            planes = (res[0], res[1], res[2])
                            break
        except Exception:
            planes = None

        if planes is None:
            # Independent PyAV sequential decode fallback
            import av
            import numpy as np

            with av.open(str(self.ref_path)) as container:
                vstream = next((s for s in container.streams if s.type == "video"), None)
                if vstream is None:
                    return None
                cur = 0
                for frame in container.decode(vstream):
                    if cur == ordinal:
                        arr_y = np.asarray(frame.planes[0], dtype=np.uint8)
                        arr_u = np.asarray(frame.planes[1], dtype=np.uint8)
                        arr_v = np.asarray(frame.planes[2], dtype=np.uint8)
                        w, h = frame.width, frame.height
                        y = arr_y.reshape(h, frame.planes[0].line_size)[:, :w].copy()
                        u = arr_u.reshape(h // 2, frame.planes[1].line_size)[:, : w // 2].copy()
                        v = arr_v.reshape(h // 2, frame.planes[2].line_size)[:, : w // 2].copy()
                        planes = (y, u, v)
                        break
                    cur += 1
        if planes is None:
            return None
        with self._ref_lock:
            self._ref_frames[ordinal] = planes
            while len(self._ref_frames) > 12:
                self._ref_frames.popitem(last=False)
        return planes

    def get_base_yuv(
        self,
        ordinal: int,
        hidden: frozenset[str] = frozenset(),
        solo: str | None = None,
    ) -> tuple[Any, Any, Any] | None:
        key = f"{ordinal}|{','.join(sorted(hidden))}|{solo or ''}"
        with self._base_lock:
            cached = self._base_frames.get(key)
            if cached is not None:
                self._base_frames.move_to_end(key)
                return cached
        planes = None
        try:
            from loom import raster as loom_raster  # type: ignore

            renderer_cls = getattr(loom_raster, "Renderer", None)
            if renderer_cls is not None:
                renderer = renderer_cls(self.pack_dir)
                hidden_set = set(hidden)
                if solo:
                    shot = self.shot_for_ordinal(ordinal)
                    if shot is not None:
                        ldata = self.get_layers(shot["id"], with_paths=False)
                        for n in ldata.get("nodes") or []:
                            nid = str(n.get("id", ""))
                            if nid and nid != solo:
                                hidden_set.add(nid)
                if hidden_set:
                    rgb = renderer.rgb(ordinal, hidden=tuple(sorted(hidden_set)))
                    import cv2

                    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
                    planes = (
                        ycrcb[:, :, 0],
                        cv2.resize(ycrcb[:, :, 2], (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA),
                        cv2.resize(ycrcb[:, :, 1], (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA),
                    )
                else:
                    res = renderer.planes(ordinal)
                    if isinstance(res, tuple) and len(res) >= 3:
                        planes = (res[0], res[1], res[2])
        except Exception:
            planes = None

        if planes is None:
            # Clean CPU fallback rendering shot palette/bboxes when rasterizer is unavailable
            planes = self._fallback_render_base_yuv(ordinal, hidden=hidden, solo=solo)

        if planes is not None:
            with self._base_lock:
                self._base_frames[key] = planes
                while len(self._base_frames) > 12:
                    self._base_frames.popitem(last=False)
        return planes

    def _fallback_render_base_yuv(
        self,
        ordinal: int,
        hidden: frozenset[str] = frozenset(),
        solo: str | None = None,
    ) -> tuple[Any, Any, Any]:
        import cv2
        import numpy as np

        shot = self.shot_for_ordinal(ordinal)
        rgb = np.full((self.height, self.width, 3), (20, 24, 34), dtype=np.uint8)
        if shot is not None:
            try:
                layer_data = self.get_layers(shot["id"], with_paths=False)
                palette = layer_data.get("palette") or {}
                nodes = sorted(layer_data.get("nodes") or [], key=lambda n: n.get("z", 0))
                for node in nodes:
                    nid = str(node.get("id", ""))
                    if solo and nid != solo:
                        continue
                    if nid in hidden or node.get("visible") is False:
                        continue
                    bbox = node.get("bbox")
                    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                        continue
                    x0, y0, x1, y1 = [int(round(float(v))) for v in bbox]
                    fill_role = node.get("fillRole") or node.get("fill") or ""
                    hex_col = fill_role
                    if isinstance(palette, dict) and fill_role in palette:
                        hex_col = palette[fill_role]
                    if isinstance(hex_col, str) and hex_col.startswith("#") and len(hex_col) == 7:
                        color = (int(hex_col[1:3], 16), int(hex_col[3:5], 16), int(hex_col[5:7], 16))
                    else:
                        color = (90, 140, 210)
                    alpha = float(node.get("opacity", 1.0))
                    x0c = max(0, min(self.width, x0))
                    y0c = max(0, min(self.height, y0))
                    x1c = max(0, min(self.width, x1))
                    y1c = max(0, min(self.height, y1))
                    if x1c > x0c and y1c > y0c:
                        sub = rgb[y0c:y1c, x0c:x1c].astype(np.float32)
                        col_arr = np.array(color, dtype=np.float32)
                        rgb[y0c:y1c, x0c:x1c] = np.clip(sub * (1 - alpha) + col_arr * alpha, 0, 255).astype(np.uint8)
            except Exception:
                pass
        ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
        y = ycrcb[:, :, 0]
        v = cv2.resize(ycrcb[:, :, 1], (self.width // 2, self.height // 2), interpolation=cv2.INTER_AREA)
        u = cv2.resize(ycrcb[:, :, 2], (self.width // 2, self.height // 2), interpolation=cv2.INTER_AREA)
        return (y, u, v)

    def get_exact_yuv(self, ordinal: int) -> tuple[Any, Any, Any] | None:
        if not self.has_residual():
            return None
        with self._exact_lock:
            cached = self._exact_frames.get(ordinal)
            if cached is not None:
                self._exact_frames.move_to_end(ordinal)
                return cached
        planes = None
        try:
            from loom import residual as loom_residual  # type: ignore

            reader_cls = getattr(loom_residual, "ExactReader", None)
            if reader_cls is not None:
                reader = reader_cls(self.pack_dir)
                res = reader.planes(ordinal)
                if isinstance(res, tuple) and len(res) >= 3:
                    planes = (res[0], res[1], res[2])
        except Exception:
            planes = None

        if planes is None:
            planes = self._fallback_reconstruct_exact(ordinal)

        if planes is not None:
            with self._exact_lock:
                self._exact_frames[ordinal] = planes
                while len(self._exact_frames) > 12:
                    self._exact_frames.popitem(last=False)
        return planes

    def _fallback_reconstruct_exact(self, ordinal: int) -> tuple[Any, Any, Any] | None:
        """Apply mod-256 residual directly from t3/residual.{index.json,zstpack}."""
        import numpy as np
        import zstandard as zstd

        idx = self.residual_index
        if not isinstance(idx, dict):
            return None
        entries = idx.get("frames") or idx.get("entries") or []
        entry = None
        for item in entries:
            if int(item.get("ordinal", -1)) == ordinal:
                entry = item
                break
        if entry is None:
            return None
        base = self.get_base_yuv(ordinal)
        if base is None:
            return None
        by, bu, bv = base
        if entry.get("all_zero") or entry.get("zero"):
            return (by.copy(), bu.copy(), bv.copy())

        pack_path = _safe_join(self.pack_dir, "t3", "residual.zstpack")
        offset = int(entry["offset"])
        length = int(entry["length"])
        expected_raw = by.size + bu.size + bv.size
        with pack_path.open("rb") as fh:
            fh.seek(offset)
            comp = fh.read(length)
        dctx = zstd.ZstdDecompressor()
        raw = dctx.decompress(comp, max_output_size=expected_raw)
        if len(raw) != expected_raw:
            return None
        buf = np.frombuffer(raw, dtype=np.uint8)
        if entry.get("row_delta"):
            # Row-delta decode resets at each plane/row boundary
            y_end = by.size
            u_end = y_end + bu.size
            dy = np.cumsum(buf[:y_end].reshape(by.shape).astype(np.int16), axis=1) & 255
            du = np.cumsum(buf[y_end:u_end].reshape(bu.shape).astype(np.int16), axis=1) & 255
            dv = np.cumsum(buf[u_end:].reshape(bv.shape).astype(np.int16), axis=1) & 255
            dy = dy.astype(np.uint8)
            du = du.astype(np.uint8)
            dv = dv.astype(np.uint8)
        else:
            y_end = by.size
            u_end = y_end + bu.size
            dy = buf[:y_end].reshape(by.shape)
            du = buf[y_end:u_end].reshape(bu.shape)
            dv = buf[u_end:].reshape(bv.shape)

        xy = ((by.astype(np.int16) + dy.astype(np.int16)) & 255).astype(np.uint8)
        xu = ((bu.astype(np.int16) + du.astype(np.int16)) & 255).astype(np.uint8)
        xv = ((bv.astype(np.int16) + dv.astype(np.int16)) & 255).astype(np.uint8)
        return (xy, xu, xv)

    def get_mvs(self, ordinal: int, max_arrows: int = 600) -> list[dict[str, Any]]:
        if not self.has_mvs():
            return []
        try:
            from loom import motion as loom_motion  # type: ignore

            for fn_name in ("read_mvs", "read_frame_mvs", "get_frame_mvs"):
                fn = getattr(loom_motion, fn_name, None)
                if callable(fn):
                    arr = fn(self.pack_dir, ordinal)
                    if arr is not None:
                        return self._format_mv_records(arr, max_arrows=max_arrows)
        except Exception:
            pass
        return self._fallback_read_mvs(ordinal, max_arrows=max_arrows)

    def _fallback_read_mvs(self, ordinal: int, max_arrows: int = 600) -> list[dict[str, Any]]:
        import numpy as np
        import zstandard as zstd

        idx = self.mvs_index
        if not isinstance(idx, dict):
            return []
        chunks = idx.get("chunks") or idx.get("frames") or []
        target = None
        for ch in chunks:
            if "ordinal" in ch and int(ch["ordinal"]) == ordinal:
                target = ch
                break
            if "start" in ch and "end" in ch and int(ch["start"]) <= ordinal < int(ch["end"]):
                target = ch
                break
        if target is None:
            return []
        pack_path = _safe_join(self.pack_dir, "t1", "mvs.zstpack")
        if not pack_path.is_file():
            return []
        offset = int(target.get("offset", 0))
        length = int(target.get("length", 0))
        if length <= 0:
            return []
        with pack_path.open("rb") as fh:
            fh.seek(offset)
            raw = zstd.ZstdDecompressor().decompress(fh.read(length))
        # Try explicit LE fixed-width layout:
        # source(i4),w(i2),h(i2),src_x(i2),src_y(i2),dst_x(i2),dst_y(i2),flags(u8),motion_x(i4),motion_y(i4),motion_scale(u2)
        dt = np.dtype(
            [
                ("source", "<i4"),
                ("w", "<u1"),
                ("h", "<u1"),
                ("src_x", "<i2"),
                ("src_y", "<i2"),
                ("dst_x", "<i2"),
                ("dst_y", "<i2"),
                ("flags", "<u8"),
                ("motion_x", "<i4"),
                ("motion_y", "<i4"),
                ("motion_scale", "<u2"),
            ]
        )
        if len(raw) % dt.itemsize == 0 and len(raw) > 0:
            arr = np.frombuffer(raw, dtype=dt)
            return self._format_mv_records(arr, max_arrows=max_arrows)
        return []

    def _format_mv_records(self, arr: Any, max_arrows: int = 600) -> list[dict[str, Any]]:
        n = len(arr)
        if n == 0:
            return []
        step = max(1, n // max_arrows) if max_arrows > 0 else 1
        out: list[dict[str, Any]] = []
        names = getattr(getattr(arr, "dtype", None), "names", None)
        for i in range(0, n, step):
            rec = arr[i]
            if names:
                scale = float(rec["motion_scale"]) if "motion_scale" in names else 1.0
                if scale == 0.0:
                    continue
                dx = float(rec["motion_x"]) / scale
                dy = float(rec["motion_y"]) / scale
                out.append(
                    {
                        "source": int(rec["source"]),
                        "dst_x": float(rec["dst_x"]),
                        "dst_y": float(rec["dst_y"]),
                        "dx": round(dx, 2),
                        "dy": round(dy, 2),
                        "w": int(rec["w"]) if "w" in names else 16,
                        "h": int(rec["h"]) if "h" in names else 16,
                    }
                )
            elif isinstance(rec, dict):
                scale = float(rec.get("motion_scale", 1.0))
                if scale == 0.0:
                    continue
                out.append(
                    {
                        "source": int(rec.get("source", -1)),
                        "dst_x": float(rec.get("dst_x", 0.0)),
                        "dst_y": float(rec.get("dst_y", 0.0)),
                        "dx": round(float(rec.get("motion_x", 0.0)) / scale, 2),
                        "dy": round(float(rec.get("motion_y", 0.0)) / scale, 2),
                        "w": int(rec.get("w", 16)),
                        "h": int(rec.get("h", 16)),
                    }
                )
        return out

    def render_mv_png(self, ordinal: int, max_width: int = DEFAULT_MAX_PREVIEW_WIDTH) -> bytes:
        import cv2
        import numpy as np

        ref = self.get_ref_yuv(ordinal)
        base = ref if ref is not None else self.get_base_yuv(ordinal)
        if base is not None:
            rgb = _yuv420_to_rgb(base[0], base[1], base[2], self.color_cfg)
            # Darken background slightly so colored arrows pop
            canvas = (rgb.astype(np.float32) * 0.42).astype(np.uint8)
        else:
            canvas = np.full((self.height, self.width, 3), (18, 22, 30), dtype=np.uint8)

        arrows = self.get_mvs(ordinal, max_arrows=500)
        for mv in arrows:
            x0 = int(round(mv["dst_x"]))
            y0 = int(round(mv["dst_y"]))
            x1 = int(round(mv["dst_x"] + mv["dx"]))
            y1 = int(round(mv["dst_y"] + mv["dy"]))
            if abs(mv["dx"]) < 0.25 and abs(mv["dy"]) < 0.25:
                continue
            # source < 0 = past reference (cyan), source > 0 = future reference (amber)
            color = (72, 219, 251) if mv["source"] < 0 else (255, 190, 64)
            cv2.arrowedLine(canvas, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA, tipLength=0.3)
        return _to_png_bytes(canvas, max_width=max_width)

    def render_wireframe_png(
        self,
        ordinal: int,
        hidden: frozenset[str] = frozenset(),
        solo: str | None = None,
        max_width: int = DEFAULT_MAX_PREVIEW_WIDTH,
    ) -> bytes:
        import cv2
        import numpy as np

        base = self.get_base_yuv(ordinal, hidden=hidden, solo=solo)
        if base is not None:
            rgb = _yuv420_to_rgb(base[0], base[1], base[2], self.color_cfg)
            canvas = (rgb.astype(np.float32) * 0.30).astype(np.uint8)
        else:
            canvas = np.full((self.height, self.width, 3), (14, 18, 26), dtype=np.uint8)

        shot = self.shot_for_ordinal(ordinal)
        if shot is not None:
            try:
                layer_data = self.get_layers(shot["id"], with_paths=True)
                nodes = sorted(layer_data.get("nodes") or [], key=lambda n: n.get("z", 0))
                for node in nodes:
                    nid = str(node.get("id", ""))
                    if solo and nid != solo:
                        continue
                    if nid in hidden:
                        continue
                    bbox = node.get("bbox")
                    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                        continue
                    x0, y0, x1, y1 = [int(round(float(v))) for v in bbox]
                    conf = float(node.get("confidence", 0.0))
                    is_hole = int(node.get("subpath_count", 1)) > 1
                    col = (64, 240, 170) if is_hole else (110, 178, 255)
                    cv2.rectangle(canvas, (x0, y0), (x1, y1), col, 1, cv2.LINE_AA)
                    label = f"{nid} z={node.get('z', 0)} c={conf:.2f}" + (" [HOLE]" if is_hole else "")
                    cv2.putText(
                        canvas,
                        label,
                        (max(2, x0 + 3), max(12, y0 + 13)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.38,
                        col,
                        1,
                        cv2.LINE_AA,
                    )
            except Exception:
                pass
        return _to_png_bytes(canvas, max_width=max_width)

    def get_metrics(self, ordinal: int) -> dict[str, Any]:
        meta = self.frames_meta.get(ordinal, {})
        shot = self.shot_for_ordinal(ordinal)
        base = self.get_base_yuv(ordinal)
        ref = self.get_ref_yuv(ordinal)
        exact = self.get_exact_yuv(ordinal) if self.has_residual() else None

        tier2_metrics: dict[str, Any] | None = None
        if ref is not None and base is not None:
            tier2_metrics = _compute_plane_metrics(ref, base)
        exact_metrics: dict[str, Any] | None = None
        if ref is not None and exact is not None:
            exact_metrics = _compute_plane_metrics(ref, exact)

        mv_list = self.get_mvs(ordinal, max_arrows=0) if self.has_mvs() else []
        past_cnt = sum(1 for m in mv_list if m["source"] < 0)
        fut_cnt = sum(1 for m in mv_list if m["source"] > 0)

        return {
            "ordinal": ordinal,
            "pts": str(meta.get("pts", "")),
            "dts": str(meta.get("dts", "")),
            "duration": str(meta.get("duration", "")),
            "time_base": str(meta.get("time_base", "")),
            "frame_type": str(meta.get("pict_type", meta.get("frame_type", meta.get("type", "?")))),
            "key_frame": bool(meta.get("key_frame", meta.get("key", False))),
            "shot_id": shot["id"] if shot else None,
            "tier2": tier2_metrics,
            "exact": exact_metrics,
            "exact_verified": self.is_exact_verified(),
            "is_edited": self.is_edited(),
            "has_ref": ref is not None,
            "has_mvs": self.has_mvs(),
            "mv_count": len(mv_list),
            "mv_source_counts": {"past": past_cnt, "future": fut_cnt},
            "storage": self.storage,
        }

    def render_frame_response(
        self,
        ordinal: int,
        mode: str,
        hidden: frozenset[str] = frozenset(),
        solo: str | None = None,
        gain: int = 16,
        max_width: int = DEFAULT_MAX_PREVIEW_WIDTH,
    ) -> tuple[int, str, bytes, dict[str, str]]:
        if mode not in ALLOWED_MODES:
            return (
                400,
                "application/json",
                json.dumps({"error": "invalid_mode", "mode": mode}).encode("utf-8"),
                {},
            )

        cache_key = f"{ordinal}|{mode}|{','.join(sorted(hidden))}|{solo or ''}|{gain}|{max_width}"
        cached = self.png_cache.get(cache_key)
        if cached is not None:
            return 200, "image/png", cached[0], cached[1]

        headers = {
            "X-Loom-Mode": mode,
            "X-Loom-Ordinal": str(ordinal),
            "X-Loom-Exact-Verified": "true" if self.is_exact_verified() else "false",
            "X-Loom-Edited": "true" if self.is_edited() else "false",
        }

        if mode == "ref":
            ref = self.get_ref_yuv(ordinal)
            if ref is None:
                return (
                    404,
                    "application/json",
                    json.dumps({"error": "reference_unavailable", "mode": "ref"}).encode("utf-8"),
                    headers,
                )
            png = _to_png_bytes(_yuv420_to_rgb(*ref, self.color_cfg), max_width=max_width)
        elif mode == "layers":
            base = self.get_base_yuv(ordinal, hidden=hidden, solo=solo)
            if base is None:
                png = _placeholder_png(self.width, self.height, "Tier-2 layers unavailable", f"ordinal {ordinal}")
            else:
                png = _to_png_bytes(_yuv420_to_rgb(*base, self.color_cfg), max_width=max_width)
        elif mode == "mvs":
            png = self.render_mv_png(ordinal, max_width=max_width)
        elif mode == "residual":
            if self.is_edited() or not self.has_residual():
                return (
                    409,
                    "application/json",
                    json.dumps(
                        {
                            "error": "residual_unavailable",
                            "reason": "Edited pack invalidates T3 residual"
                            if self.is_edited()
                            else "No T3 residual in pack",
                        }
                    ).encode("utf-8"),
                    headers,
                )
            base = self.get_base_yuv(ordinal)
            exact = self.get_exact_yuv(ordinal)
            if base is None or exact is None:
                return (
                    409,
                    "application/json",
                    json.dumps({"error": "residual_decode_failed", "ordinal": ordinal}).encode("utf-8"),
                    headers,
                )
            png = _to_png_bytes(_signed_residual_rgb(exact[0], base[0], gain=gain), max_width=max_width)
        elif mode == "exact":
            if self.is_edited() or not self.has_residual():
                return (
                    409,
                    "application/json",
                    json.dumps(
                        {
                            "error": "exact_unavailable",
                            "reason": "Edited pack invalidates exact proof"
                            if self.is_edited()
                            else "No T3 correction in pack",
                        }
                    ).encode("utf-8"),
                    headers,
                )
            exact = self.get_exact_yuv(ordinal)
            if exact is None:
                return (
                    409,
                    "application/json",
                    json.dumps({"error": "exact_decode_failed", "ordinal": ordinal}).encode("utf-8"),
                    headers,
                )
            png = _to_png_bytes(_yuv420_to_rgb(*exact, self.color_cfg), max_width=max_width)
        elif mode == "diff":
            ref = self.get_ref_yuv(ordinal)
            if ref is None:
                return (
                    404,
                    "application/json",
                    json.dumps({"error": "reference_unavailable", "mode": "diff"}).encode("utf-8"),
                    headers,
                )
            base = self.get_base_yuv(ordinal, hidden=hidden, solo=solo)
            if base is None:
                return (
                    500,
                    "application/json",
                    json.dumps({"error": "base_unavailable", "ordinal": ordinal}).encode("utf-8"),
                    headers,
                )
            import numpy as np

            err = np.abs(ref[0].astype(np.int16) - base[0].astype(np.int16)).astype(np.uint8)
            png = _to_png_bytes(_colorize_abs_error(err), max_width=max_width)
        elif mode == "wire":
            png = self.render_wireframe_png(ordinal, hidden=hidden, solo=solo, max_width=max_width)
        else:
            return (
                400,
                "application/json",
                json.dumps({"error": "invalid_mode", "mode": mode}).encode("utf-8"),
                headers,
            )

        self.png_cache.put(cache_key, png, headers)
        return 200, "image/png", png, headers


def _make_handler(ctx: LoomPackContext) -> type[BaseHTTPRequestHandler]:
    class LoomInspectorHandler(BaseHTTPRequestHandler):
        server_version = "LOOMInspector/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output quiet unless LOOM_INSPECT_LOG is enabled
            if os.environ.get("LOOM_INSPECT_LOG"):
                super().log_message(format, *args)

        def _send_security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self';",
            )

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            payload: bytes,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self._send_security_headers()
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(payload)

        def _send_json(self, status: int, data: Any, extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw, extra_headers)

        def _has_traversal(self, raw_path: str) -> bool:
            decoded = urllib.parse.unquote(raw_path)
            if "\x00" in decoded or "\\" in decoded or ".." in decoded:
                return True
            if "//" in raw_path:
                return True
            return False

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            raw_path = parsed.path
            if self._has_traversal(raw_path):
                self._send_json(400, {"error": "forbidden_path"})
                return

            # Static viewer assets (strict allowlist)
            if raw_path in STATIC_ALLOWLIST:
                filename, ctype = STATIC_ALLOWLIST[raw_path]
                asset_path = _safe_join(VIEWER_DIR, filename)
                if not asset_path.is_file():
                    self._send_json(404, {"error": "viewer_asset_missing", "asset": filename})
                    return
                self._send_bytes(200, ctype, asset_path.read_bytes())
                return

            qs = urllib.parse.parse_qs(parsed.query)

            # /api/manifest
            if raw_path == "/api/manifest":
                self._send_json(200, ctx.public_manifest())
                return

            # /api/shots
            if raw_path == "/api/shots":
                self._send_json(200, {"shots": ctx.shots})
                return

            # /api/layers/<shot>
            if raw_path.startswith("/api/layers/"):
                shot_part = raw_path[len("/api/layers/") :]
                if "/" in shot_part or not shot_part:
                    self._send_json(400, {"error": "invalid_shot"})
                    return
                try:
                    with_paths = qs.get("with_paths", ["1"])[0] != "0"
                    data = ctx.get_layers(shot_part, with_paths=with_paths)
                except ValueError:
                    self._send_json(400, {"error": "invalid_shot_id"})
                    return
                except FileNotFoundError:
                    self._send_json(404, {"error": "shot_not_found"})
                    return
                except PermissionError:
                    self._send_json(403, {"error": "forbidden"})
                    return
                self._send_json(200, data)
                return

            # /api/metrics/<ord>
            if raw_path.startswith("/api/metrics/"):
                ord_part = raw_path[len("/api/metrics/") :]
                if not SAFE_ORD_RE.fullmatch(ord_part):
                    self._send_json(400, {"error": "invalid_ordinal"})
                    return
                ordinal = int(ord_part)
                try:
                    self._send_json(200, ctx.get_metrics(ordinal))
                except Exception as exc:
                    self._send_json(500, {"error": "metrics_error", "detail": str(exc)})
                return

            # /api/frame/<ord>?mode=...
            if raw_path.startswith("/api/frame/"):
                ord_part = raw_path[len("/api/frame/") :]
                if not SAFE_ORD_RE.fullmatch(ord_part):
                    self._send_json(400, {"error": "invalid_ordinal"})
                    return
                ordinal = int(ord_part)
                mode = (qs.get("mode", ["layers"])[0] or "layers").lower()
                fmt = (qs.get("format", ["png"])[0] or "png").lower()
                hidden_raw = qs.get("hidden", [""])[0]
                hidden = frozenset(x.strip() for x in hidden_raw.split(",") if x.strip())
                solo_raw = qs.get("solo", [""])[0].strip()
                solo = solo_raw if solo_raw else None
                try:
                    gain = max(1, min(64, int(qs.get("gain", ["16"])[0])))
                except ValueError:
                    gain = 16
                try:
                    max_w = max(160, min(1920, int(qs.get("max_w", [str(DEFAULT_MAX_PREVIEW_WIDTH)])[0])))
                except ValueError:
                    max_w = DEFAULT_MAX_PREVIEW_WIDTH

                if fmt == "json" and mode == "mvs":
                    mvs = ctx.get_mvs(ordinal, max_arrows=600)
                    self._send_json(
                        200,
                        {
                            "ordinal": ordinal,
                            "width": ctx.width,
                            "height": ctx.height,
                            "has_mvs": ctx.has_mvs(),
                            "arrows": mvs,
                        },
                    )
                    return

                try:
                    status, ctype, payload, extra = ctx.render_frame_response(
                        ordinal, mode=mode, hidden=hidden, solo=solo, gain=gain, max_width=max_w
                    )
                except Exception as exc:
                    self._send_json(500, {"error": "render_error", "detail": str(exc)})
                    return
                self._send_bytes(status, ctype, payload, extra)
                return

            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "read_only_server"})

        def do_PUT(self) -> None:  # noqa: N802
            self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "read_only_server"})

        def do_DELETE(self) -> None:  # noqa: N802
            self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "read_only_server"})

    return LoomInspectorHandler


def create_server(
    pack_dir: str | Path,
    ref_path: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ThreadingHTTPServer:
    """Create a loopback-only ThreadingHTTPServer for a LOOM pack."""
    if not _is_loopback_host(host):
        raise ValueError(f"Refusing non-loopback bind host: {host!r} (allowed: 127.0.0.1, localhost, ::1)")
    ctx = LoomPackContext(pack_dir, ref_path=ref_path)
    handler = _make_handler(ctx)
    server = ThreadingHTTPServer((host, int(port)), handler)
    server.daemon_threads = True
    return server


def serve_pack(
    pack_dir: str | Path,
    reference: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
    open_browser: bool = False,
) -> None:
    """Serve the LOOM 7-mode Inspector locally until interrupted."""
    server = create_server(pack_dir, ref_path=reference, host=host, port=port)
    bound_host, bound_port = server.server_address[0], server.server_address[1]
    url = f"http://{bound_host}:{bound_port}/"
    print(f"LOOM Inspector serving {Path(pack_dir).resolve()} at {url}", flush=True)
    if open_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def export_standalone_html(
    pack_dir: str | Path,
    ref_path: str | Path | None,
    out_html: str | Path,
    max_frames: int = 192,
    max_width: int = 640,
) -> Path:
    """Export a compact single-file mobile-friendly HTML preview bundle (zero CDNs)."""
    ctx = LoomPackContext(pack_dir, ref_path=ref_path)
    manifest = ctx.public_manifest()
    selected = ctx.ordinals[: max(1, int(max_frames))] if ctx.ordinals else [0]

    modes_to_export = ["layers", "wire"]
    if manifest["has_ref"]:
        modes_to_export.insert(0, "ref")
        modes_to_export.append("diff")
    if manifest["has_mvs"]:
        modes_to_export.append("mvs")
    if manifest["has_exact"]:
        modes_to_export.append("exact")
        modes_to_export.append("residual")

    frames_payload: list[dict[str, Any]] = []
    for ordinal in selected:
        item: dict[str, Any] = {"ordinal": ordinal, "images": {}}
        for m in modes_to_export:
            status, ctype, raw, _ = ctx.render_frame_response(ordinal, mode=m, max_width=max_width)
            if status == 200 and ctype == "image/png":
                b64 = base64.b64encode(raw).decode("ascii")
                item["images"][m] = f"data:image/png;base64,{b64}"
        meta = ctx.frames_meta.get(ordinal, {})
        item["pts"] = str(meta.get("pts", ""))
        item["type"] = str(meta.get("pict_type", meta.get("type", "?")))
        frames_payload.append(item)

    bundle_json = json.dumps(
        {
            "manifest": manifest,
            "modes": modes_to_export,
            "frames": frames_payload,
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    title = html.escape(f"LOOM Standalone Preview — {Path(pack_dir).name}")
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#0d0f14;color:#e6ebf5;font:14px/1.4 system-ui,-apple-system,sans-serif}}
.wrap{{max-width:960px;margin:0 auto;padding:12px}}
.bar{{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;align-items:center}}
button{{background:#1c2230;color:#e6ebf5;border:1px solid #2c3548;border-radius:8px;padding:8px 12px;min-height:40px;cursor:pointer}}
button.active{{background:#2f6feb;border-color:#58a6ff}}
.stage{{position:relative;width:100%;aspect-ratio:{ctx.width}/{ctx.height};background:#05070a;border:1px solid #2a3142;border-radius:10px;overflow:hidden}}
.stage img{{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}}
.meta{{font-variant-numeric:tabular-nums;color:#9aa6bd;font-size:12px;margin-left:auto}}
input[type=range]{{width:100%;accent-color:#58a6ff}}
</style>
</head>
<body>
<div class="wrap">
  <div class="bar" id="modes"></div>
  <div class="stage"><img id="img" alt="LOOM preview"></div>
  <div class="bar" style="margin-top:10px">
    <button id="prev">-1f</button>
    <button id="play">Play</button>
    <button id="next">+1f</button>
    <span class="meta" id="meta"></span>
  </div>
  <input id="scrub" type="range" min="0" max="{max(0, len(frames_payload) - 1)}" value="0">
</div>
<script>
const DATA = {bundle_json};
let idx = 0, mode = DATA.modes.includes('layers') ? 'layers' : DATA.modes[0], timer = null;
const img = document.getElementById('img');
const scrub = document.getElementById('scrub');
const meta = document.getElementById('meta');
const modesEl = document.getElementById('modes');
for (const m of DATA.modes) {{
  const b = document.createElement('button');
  b.textContent = m.toUpperCase();
  b.onclick = () => {{ mode = m; render(); }};
  b.dataset.mode = m;
  modesEl.appendChild(b);
}}
function render() {{
  const f = DATA.frames[idx];
  if (!f) return;
  img.src = f.images[mode] || f.images['layers'] || '';
  scrub.value = String(idx);
  meta.textContent = `f${{f.ordinal}} (${{idx + 1}}/${{DATA.frames.length}}) PTS=${{f.pts}} ${{f.type}} · ${{mode}}`;
  for (const b of modesEl.querySelectorAll('button')) b.classList.toggle('active', b.dataset.mode === mode);
}}
scrub.oninput = () => {{ idx = Number(scrub.value); render(); }};
document.getElementById('prev').onclick = () => {{ idx = Math.max(0, idx - 1); render(); }};
document.getElementById('next').onclick = () => {{ idx = Math.min(DATA.frames.length - 1, idx + 1); render(); }};
document.getElementById('play').onclick = (e) => {{
  if (timer) {{ clearInterval(timer); timer = null; e.target.textContent = 'Play'; }}
  else {{ e.target.textContent = 'Pause'; timer = setInterval(() => {{ idx = (idx + 1) % DATA.frames.length; render(); }}, 100); }}
}};
render();
</script>
</body>
</html>
"""
    out_path = Path(out_html).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LOOM read-only 7-mode local HTTP Inspector")
    parser.add_argument("pack", help="Path to LOOM pack directory")
    parser.add_argument("--reference", "-r", default=None, help="Optional authorized reference MP4")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback host only (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=0, help="Port (0 = OS-assigned)")
    parser.add_argument("--open", action="store_true", help="Open browser after start")
    parser.add_argument("--export-html", default=None, help="Export compact standalone HTML preview instead of serving")
    parser.add_argument("--max-frames", type=int, default=192, help="Max frames for standalone HTML export")
    args = parser.parse_args(argv)

    if args.export_html:
        out = export_standalone_html(args.pack, args.reference, args.export_html, max_frames=args.max_frames)
        print(f"Exported standalone preview to {out}")
        return 0

    serve_pack(args.pack, reference=args.reference, host=args.host, port=args.port, open_browser=args.open)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
