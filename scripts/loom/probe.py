"""Native decoder and normalized, separately indexed packet and display-frame facts."""
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import subprocess

import av
import numpy as np

from . import FORMAT, file_sha, sha, write_jsonl


def _ticks(value):
    return None if value in (None, 'N/A') else str(int(value))


def plane_shapes(width, height):
    return ((height, width), *((((height + 1) // 2, (width + 1) // 2),) * 2))


def active_planes(frame):
    if frame.format.name != 'yuv420p' or frame.rotation:
        raise ValueError('only unrotated native 8-bit yuv420p is supported')
    return tuple(np.frombuffer(p, dtype=np.uint8, count=p.line_size * h)
                 .reshape(h, p.line_size)[:, :w].copy()
                 for p, (h, w) in zip(frame.planes, plane_shapes(frame.width, frame.height), strict=True))


def plane_bytes(planes):
    return b''.join(p.tobytes(order='C') for p in planes)


def local_input(path):
    p = Path(path).resolve(strict=True)
    if not p.is_file():
        raise ValueError('input must be a local file')
    return p


def decode_video(path, start=0, end=None, export_mvs=False, start_pts=None):
    with av.open(str(local_input(path))) as container:
        if not container.streams.video:
            raise ValueError('no video stream')
        stream = container.streams.video[0]
        if stream.codec_context.name != 'h264' or stream.sample_aspect_ratio not in (None, 1):
            raise ValueError('input must be square-pixel H.264')
        stream.codec_context.thread_count = 1
        if export_mvs:
            stream.codec_context.options = {'flags2': '+export_mvs'}
        if start > 0 and start_pts is not None:
            # Seek to the closest earlier keyframe, decode forward to the exact
            # requested PTS, and preserve the original display ordinal.
            container.seek(int(start_pts), stream=stream, backward=True, any_frame=False)
            n = None
            for frame in container.decode(stream):
                if n is None:
                    if frame.pts != start_pts:
                        continue
                    n = start
                if n < start:
                    n += 1
                    continue
                yield n, frame
                if end is not None and n + 1 >= end:
                    return
                n += 1
            if n is None:
                raise ValueError('requested start PTS was not reachable from keyframe')
            return
        for i, frame in enumerate(container.decode(stream)):
            if i >= start:
                yield i, frame
            if end is not None and i + 1 >= end:
                return

def frame_row(index, frame, raw_frame, payload):
    pts = _ticks(frame.pts)
    if pts != _ticks(raw_frame.get('pts')):
        raise ValueError(f'FFprobe/PyAV PTS disagree at display ordinal {index}')
    for key, actual in [('width', frame.width), ('height', frame.height)]:
        if raw_frame.get(key, actual) != actual:
            raise ValueError(f'FFprobe/PyAV {key} disagree at {index}')
    return {'ordinal': index, 'pts': pts, 'dts': _ticks(frame.dts),
            'duration': _ticks(frame.duration), 'timeBase': str(frame.time_base),
            'type': raw_frame.get('pict_type'), 'key': bool(frame.key_frame),
            'packetPosition': _ticks(raw_frame.get('pkt_pos')), 'sha256': sha(payload)}


def source_facts(path, pack, selection):
    path = local_input(path)
    def ffprobe(*opts):
        result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                 '-threads', '4', *opts,
                                 '-of', 'json', '-i', str(path)], check=True, capture_output=True)
        return json.loads(result.stdout)

    streams = ffprobe('-show_streams').get('streams', [])
    if len(streams) != 1:
        raise ValueError('no first video stream')
    s = streams[0]
    if (s['codec_name'] != 'h264' or s.get('pix_fmt') != 'yuv420p'
            or s.get('sample_aspect_ratio') not in ('1:1', None, 'N/A', '0:1')
            or str(s.get('tags', {}).get('rotate', '0')) != '0'
            or any(d.get('rotation', 0) for d in s.get('side_data_list', []))):
        raise ValueError('input must be unrotated, square-pixel H.264 native yuv420p')
    stream = {'index': s['index'], 'codec': 'h264', 'pixFmt': 'yuv420p',
              'width': s['width'], 'height': s['height'], 'sar': s.get('sample_aspect_ratio'),
              'timeBase': s['time_base'], 'colorMatrix': s.get('color_space'),
              'colorRange': s.get('color_range'), 'colorPrimaries': s.get('color_primaries'),
              'colorTransfer': s.get('color_transfer'), 'chromaLocation': s.get('chroma_location'),
              'rotation': 0}
    from .raster import color_config
    color_config(stream)
    # Single multi-threaded FFprobe scan emits a combined packets_and_frames list.
    facts = ffprobe('-show_packets', '-show_frames')
    combined = facts.get('packets_and_frames', [])
    if combined:
        packets = [r for r in combined if r.get('type') == 'packet']
        frames = [r for r in combined if r.get('type') == 'frame']
    else:
        packets = facts.get('packets', [])
        frames = facts.get('frames', [])
    start, end = selection or (0, len(frames))
    if not 0 <= start < end <= len(frames):
        raise ValueError(f'selection must be within 0:{len(frames)}')
    t0 = pack / 't0'
    t0.mkdir()
    write_jsonl(t0 / 'packets.jsonl', (
        {'ordinal': i, 'pts': _ticks(p.get('pts')), 'dts': _ticks(p.get('dts')),
         'duration': _ticks(p.get('duration')), 'position': _ticks(p.get('pos')),
         'size': int(p['size']), 'flags': p.get('flags', ''), 'key': 'K' in p.get('flags', '')}
        for i, p in enumerate(packets)))
    tool = subprocess.check_output(['ffprobe', '-version']).decode(errors='replace').splitlines()[0]
    libraries = {name: '.'.join(map(str, version)) for name, version in av.library_versions.items()}
    packages = {name: metadata.version(name) for name in ('av', 'numpy', 'opencv-python', 'vtracer',
                                                         'zstandard', 'scipy', 'scikit-image', 'Pillow')}
    manifest = {'format': FORMAT, 'source': {'name': path.name, 'sha256': file_sha(path),
                 'frameCount': len(frames)}, 'selection': {'start': start, 'end': end, 'frameCount': end-start},
                'stream': stream, 'build': {'python': platform.python_version(), 'ffprobe': tool,
                                           'packages': packages, 'pyavLibraries': libraries,
                                           'decodeThreads': 1}, 'exact': {'status': 'absent'}}
    return manifest, frames
