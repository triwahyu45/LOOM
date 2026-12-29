# LOOM/1 Format, CLI & Determinism Contract

Schema definition: [`../scripts/loom/schema.json`](../scripts/loom/schema.json) (`format: "loom/1"`).

## 1. Pack Layout (Tiers 0–3)

```text
<pack>/
  manifest.json                 # T0: format, mode, source SHA-256, selection, stream, build, renderer, exact, storage
  t0/
    packets.jsonl               # Packet-level table (ordinal, pos, size, flags, dts, pts, duration)
    frames.jsonl                # Display-order table (ordinal, pts as decimal string, timeBase, sha256 of native YUV planes)
  t1/
    shots.json                  # Detected shot ranges, anchor/motion metadata
    mvs.index.json              # Per-frame offset/length index into mvs.zstpack
    mvs.zstpack                 # Zstd-compressed real H.264 AVMotionVector records
  shots/
    shot.<id>/
      layers.json               # T2: ordered layers (id, role, z, bbox, asset, fillRole, opacity, blend, mask, trackId, visible, confidence, evidence)
      tracks.json               # Per-shot transform/motion tracks
      summary.md                # Compact human-readable shot summary
      paths/lXXXX.svg           # Restricted SVG vector assets (compound paths, even-odd holes)
  t3/
    residual.index.json         # loom-residual/1: per-frame ordinal, offset, length, rawLength, baseSHA, residualSHA, zero
    residual.zstpack            # Zstd-3 compressed modulo-256 byte deltas ((source - base) & 255)
  reports/
    verify.json                 # Written by `verify` (pass, frameCount, max_err, mismatchCount, per-plane stats)
```

### Supported Input Stream Constraints (`schema.json`)
- Codec: `h264`, pixel format: `yuv420p`, `rotation: 0`
- Dimensions: `1..8192` × `1..8192`
- `timeBase`: rational `num/den`
- `colorMatrix`: `bt709` | `smpte170m` | `bt470bg` | `bt2020nc` | `smpte240m`
- `colorRange`: `tv` | `pc`
- `chromaLocation`: `left` | `center` | `topleft` | `top` | `bottomleft` | `bottom`
- `exact.status`: `absent` | `available` | `budget-exceeded` | `invalidated`

### Structured Motion Vector Record Order
`source, w, h, src_x, src_y, dst_x, dst_y, flags, motion_x, motion_y, motion_scale`

- Vector arrow: `(dst_x, dst_y)` → `(dst_x + motion_x / motion_scale, dst_y + motion_y / motion_scale)` (always guard `motion_scale == 0`).
- `source` indicates prediction direction (`< 0` past/forward, `> 0` future/backward), not exact reference index.

## 2. CLI Contract (`python -B -m loom`, `PYTHONPATH=scripts`)

| Command | Key Flags | Output / Behavior |
| --- | --- | --- |
| `decompile <input.mp4> -o <pack>` | `--mode graph\|graph+exact` (default `graph`), `--frames START:END`, `--budget-mib N` (default `512`), `--overwrite` | Atomic staged pack build; verifies input SHA-256 didn't drift during compile |
| `reconstruct <pack> --mode exact\|layers --out <file\|->` | `--overwrite` | Writes `LOOMPLN1` streamable binary container (header + per-frame `(ordinal, pts)` + active Y/U/V bytes) without touching original MP4 |
| `verify <pack> --reference <mp4> --reconstructed <file\|->` | `--all` | Independent sequential PyAV decode check; verifies frame count, PTS order, dimensions, SHA-256, `max_err=0`, `mismatchCount=0`; writes `reports/verify.json` |
| `restyle <pack> --layer <shot/layer> --fill <#rrggbb> -o <out>` | `--overwrite` | Copies pack with updated fill, removes `t3/` and `reports/verify.json`, sets `exact.status = "invalidated"` |
| `inspect <pack>` | `--reference <mp4>`, `--port 0` | Read-only loopback HTTP server (`127.0.0.1` / `localhost` / `::1`) hosting the 7-mode Canvas inspector |

## 3. Determinism & `LOOMPLANES` Binary Format

Pinned CPU renderer fingerprint (`loom/raster.py`):
- `engine`: `loom-cpu/1.0`
- `fixedGrid`: `16`, `antialias`: `2`, `cubicTolerance`: `0.25`
- Records `numpy` version, `opencv` version, `opencvBuild` SHA-256, and `sourceSHA` of `raster.py`.
- `ExactReader` refuses to reconstruct if renderer fingerprint or `baseSHA` drifts.

`LOOMPLN1` container (`loom/residual.py`):
- Header: `struct.Struct('<8sI')` → magic `b'LOOMPLN1'` + JSON metadata length (`<= 65536`).
- Per frame: `struct.Struct('<Qq')` → `(ordinal: uint64, pts: int64)` (`NULL_PTS = -(1<<63)`) + raw contiguous active plane bytes (`Y`, `U`, `V`).
- Rejects truncated streams, extra trailing bytes, or out-of-order PTS ticks.

## 4. Residual Integrity Rules

- Modulo-256 byte delta: `make_delta(src, base) = ((src - base) & 255).astype(uint8)`, `apply_delta(base, delta) = ((base + delta) & 255).astype(uint8)`.
- `ExactReader` checks: index format, frame count, contiguous offsets, exact `payloadBytes` == file size, `baseSHA`, `zstd.frame_content_size == expected`, `allow_extra_data=False`, `residualSHA`, and final reconstructed native-plane SHA-256.
- `zstd.ZstdError` is wrapped into `ValueError` so corrupt compressed payloads exit cleanly with code `1` and no traceback.

## 5. Loopback Inspector Viewer Endpoints

Static allowlist: `/`, `/index.html`, `/style.css`, `/app.js`.

| Endpoint | Response |
| --- | --- |
| `GET /api/manifest` | Pack manifest + availability metadata |
| `GET /api/shots` | Shot table (`t1/shots.json`) |
| `GET /api/layers/<shot_id>` | Layer list + track metadata for shot |
| `GET /api/metrics/<ordinal>` | Unscaled native-plane PSNR, luma SSIM (7×7), `max_err`, per-plane errors |
| `GET /api/frame/<ordinal>?mode=<mode>` | PNG frame for mode ∈ `{ref, layers, mvs, residual, exact, diff, wire}` |

Security invariants: binds strictly to loopback (`127.0.0.1`, `localhost`, `::1`); path traversal rejected via `_safe_join` + `SAFE_SHOT_RE` / `SAFE_ORD_RE`; bounded LRU cache (`64` entries / `32 MiB`).
