"""Small analytic LOOM fixture. Only the optional video wrapper requires FFmpeg."""
import argparse
import json
from pathlib import Path
import random
import subprocess

W, H, COUNT = 320, 180, 36
RING = bytes.fromhex('ffbf32')
PLATE = bytes.fromhex('096881')
POST = bytes.fromhex('ff4869')
INK = bytes.fromhex('fff8de')


def rect(buf, left, top, width, height, color):
    x0, x1 = max(left, 0), min(left + width, W)
    if x1 <= x0:
        return
    for y in range(max(0, top), min(H, top + height)):
        buf[3*(y*W+x0):3*(y*W+x1)] = color*(x1-x0)


def render(n, marks):
    t = n - min(2, max(0, n-16))
    cut = n >= 24
    pan = t if not cut else 22-t
    cx, cy = (262+9*pan, 85) if cut else (60+10*t-pan, 90)
    buf = bytearray()
    for y in range(H):
        row = (191-y//3, 215-y//4, 240) if cut else (20, 22+y//5, 47+y//4)
        buf.extend(bytes(row)*W)
    for x, y in marks:
        rect(buf, x-pan, y, 3, 3, INK)
    rect(buf, 15-pan, 42, 302, 94, PLATE)
    # Stylized L and T formed from four rectangular strokes.
    for x, y, w, h in [(34,142,7,27),(34,162,21,7),(63,142,29,7),(74,142,7,27)]:
        rect(buf, x-pan, y, w, h, INK)
    for dy in range(-33, 34):
        for dx in range(-33, 34):
            if 17**2 <= dx*dx+dy*dy <= 33**2:
                i = 3*((cy+dy)*W+cx+dx)
                buf[i:i+3] = RING
    post = 144-pan
    rect(buf, post, 28, 34, 121, POST)
    if n == 12:
        buf[:] = b'\xff' * len(buf)
    state = dict(ordinal=n, pts=n, vfrPts=n+n//4, cameraX=pan, shot=int(cut),
                 center=[cx, cy], postXYWH=[post, 28, 34, 121], flash=n == 12,
                 occluded=post <= cx+33 and post+34 > cx-33)
    return b'P6\n320 180\n255\n' + buf, state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=314159)
    p.add_argument('--wrap-mp4', action='store_true')
    p.add_argument('--vfr', action='store_true', help='also wrap demo_vfr.mp4 with uneven frame intervals')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    marks = [(rng.randrange(340), rng.randrange(H)) for _ in range(110)]
    truth = dict(width=W, height=H, timeBase='1/24', seed=args.seed, cut=24, flash=12,
                 holdInclusive=[16,18], ring=dict(inner=17, outer=33, rgb=RING.hex()),
                 plateRGB=PLATE.hex(), frames=[])
    for n in range(COUNT):
        data, state = render(n, marks)
        (args.out / f'{n:03}.ppm').write_bytes(data)
        truth['frames'].append(state)
    (args.out/'truth.json').write_bytes((json.dumps(truth, indent=2)+'\n').encode())
    if args.wrap_mp4 or args.vfr:
        for vfr in range(1+int(args.vfr)):
            vf = 'scale=out_color_matrix=bt709:out_range=tv'
            filters = ['-vf', vf+',setpts=N+floor(N/4)', '-fps_mode', 'vfr'] if vfr else ['-vf', vf]
            subprocess.run(['ffmpeg', '-loglevel','error','-nostdin','-y','-framerate','24',
                            '-i','%03d.ppm','-frames:v',str(COUNT),*filters,'-an','-c:v','libx264',
                            '-colorspace','bt709','-color_range','tv','-chroma_sample_location','left',
                            '-color_primaries','bt709','-color_trc','bt709','-pix_fmt','yuv420p','-bf','2','-x264-params','b-adapt=0','-threads','1',
                            '-crf','14','-movflags','+faststart', 'demo_vfr.mp4' if vfr else 'demo.mp4'],
                           cwd=args.out, check=True)


if __name__ == '__main__':
    main()
