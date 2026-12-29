import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
GEN = ROOT / 'examples/demo_synth/generate.py'
sys.path.insert(0, str(SCRIPTS))


def run(*args, reject=False):
    allowed = ('PATH', 'PATHEXT', 'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP', 'HOME', 'USERPROFILE', 'PYTHONHOME', 'PYTHONPATH')
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    existing = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = str(SCRIPTS) if not existing else f'{SCRIPTS}{os.pathsep}{existing}'
    p = subprocess.run([sys.executable, '-B', *args], cwd=ROOT, env=env, capture_output=True, text=True)
    if reject:
        if p.returncode != 1 or 'Traceback' in p.stderr or 'usage:' in p.stderr.lower():
            raise AssertionError(f'Expected data rejection: {p.stdout} {p.stderr}')
    elif p.returncode:
        raise AssertionError(p.stdout + p.stderr)
    return p.stdout


class Fixture(unittest.TestCase):
    def test_repeat(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/'a', Path(d)/'b'
            for folder in (a, b):
                run(GEN, '--out', folder)
            self.assertEqual(len(list(a.glob('*.ppm'))), 36)
            for f in a.iterdir():
                self.assertEqual(f.read_bytes(), (b/f.name).read_bytes(), f.name)
            frames = [f.read_bytes() for f in sorted(a.glob('*.ppm'))]
            self.assertEqual(frames[16:19], [frames[16]]*3)
            self.assertEqual(len(set(frames)), 34)
            self.assertEqual(frames[12], b'P6\n320 180\n255\n'+b'\xff'*172800)
            self.assertEqual(len(json.loads((a/'truth.json').read_text())['frames']), 36)

    def test_wrappers(self):
        from fractions import Fraction
        with tempfile.TemporaryDirectory() as d:
            run(GEN, '--out', d, '--wrap-mp4', '--vfr')
            for name, key in [('demo', 'pts'), ('demo_vfr', 'vfrPts')]:
                video = Path(d)/(name+'.mp4')
                data = json.loads(subprocess.check_output([
                    'ffprobe', '-v', 'error', '-show_entries',
                    'stream=codec_name,pix_fmt,width,height,time_base,color_space,color_range,chroma_location:frame=pts,pict_type',
                    '-of', 'json', video]))
                stream, = data['streams']
                self.assertEqual((stream['codec_name'], stream['pix_fmt'], stream['width'], stream['height']),
                                 ('h264', 'yuv420p', 320, 180))
                self.assertEqual((stream['color_space'], stream['color_range'], stream['chroma_location']),
                                 ('bt709', 'tv', 'left'))
                self.assertIn('B', {f['pict_type'] for f in data['frames']})
                truth = json.loads((Path(d)/'truth.json').read_text())
                self.assertEqual([Fraction(stream['time_base'])*f['pts'] for f in data['frames']],
                                 [Fraction(f[key], 24) for f in truth['frames']])


class Delta(unittest.TestCase):
    def test_vectors(self):
        import numpy as np
        from loom.residual import apply_delta, make_delta
        for h, w in [(2, 4), (3, 5), (5, 4), (4, 3), (180, 320)]:
            with self.subTest(shape=(h, w)):
                base = np.zeros((h, w+7), dtype=np.uint8)[:, :w]
                target = np.zeros_like(base)
                expected = np.zeros_like(base)
                for edge in (False, True):
                    if edge:
                        base[1, 0], target[0, -1] = 255, 255
                        expected[1, 0], expected[0, -1] = 1, 255
                        base[-1, -1] = target[-1, -1] = 128
                    delta = make_delta(target, base)
                    self.assertEqual(delta.dtype, np.uint8)
                    np.testing.assert_array_equal(delta, expected)
                    np.testing.assert_array_equal(apply_delta(base, delta), target)


def cli(*args, **kwargs):
    return run('-m', 'loom', *args, **kwargs)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.pack = cls.root/'pack'
        cls.movie = cls.root/'demo.mp4'
        cls.output = cls.root/'exact.loomplanes'
        run(GEN, '--out', cls.root, '--wrap-mp4')
        cli('decompile', cls.movie, '-o', cls.pack, '--mode', 'graph+exact', '--budget-mib', '32')
        detached = cls.movie.rename(cls.root/'detached')
        try:
            cli('reconstruct', cls.pack, '--mode', 'exact', '--out', cls.output)
        finally:
            detached.rename(cls.movie)
        cls.verify(cls.output)
        cls.report = load(cls.pack/'reports/verify.json')

    @classmethod
    def verify(cls, path, **kwargs):
        return cli('verify', cls.pack, '--reference', cls.movie, '--reconstructed', path, '--all', **kwargs)

    def test_exact(self):
        from loom.probe import decode_video, active_planes
        from loom.residual import ExactReader
        import numpy as np
        self.assertTrue(self.report['pass'])
        self.assertEqual(self.report['frameCount'], 36)
        self.assertEqual(self.report['max_err'], 0)
        self.assertEqual(self.report['mismatchCount'], 0)
        reader = ExactReader(self.pack)
        seen = []
        for index, frame in decode_video(self.movie):
            seen.append(index)
            for ref, actual in zip(active_planes(frame), reader.planes(index), strict=True):
                np.testing.assert_array_equal(ref, actual)
        self.assertEqual(seen, list(range(36)))

    def reject_mutation(self, relpath, changed):
        path = self.pack/relpath
        before = path.read_bytes()
        self.assertNotEqual(before, changed)
        try:
            path.write_bytes(changed)
            cli('reconstruct', self.pack, '--mode', 'exact', '--out', self.root/(path.name+'.bad'), reject=True)
        finally:
            path.write_bytes(before)

    def test_residual_byte(self):
        name = 't3/residual.zstpack'
        data = bytearray((self.pack/name).read_bytes())
        data[len(data)//2] ^= 1
        self.reject_mutation(name, data)

    def test_index_length(self):
        name = 't3/residual.index.json'
        index = load(self.pack/name)
        index['frames'][0]['length'] ^= 1
        self.reject_mutation(name, json.dumps(index).encode())

    def ring(self):
        import numpy as np
        from loom.raster import Renderer
        renderer = Renderer(self.pack)
        shot = renderer.shot(0)
        directory = self.pack/'shots'/f"shot.{shot['id']}"
        original = renderer.rgb(0)
        for layer in load(directory/'layers.json')['layers']:
            hidden = renderer.rgb(0, hidden=[layer['id']])
            mask = np.any(original != hidden, axis=2)
            if mask[90, 85] and not mask[90, 60]:
                return renderer, shot, directory, layer
        self.fail('No visible ring layer covering outer band but not center on frame 0')

    def test_compound_hole(self):
        import xml.etree.ElementTree as ET
        import numpy as np
        renderer, _, directory, layer = self.ring()
        svg = ET.parse(directory/layer['asset']).getroot()
        self.assertTrue(any(path.get('d', '').count('M') >= 2 and
                            path.get('fill-rule', svg.get('fill-rule')) == 'evenodd'
                            for path in svg.findall('.//{*}path')))
        frame = renderer.rgb(0)
        self.assertLess(np.max(np.abs(frame[90, 60].astype(int) - [9,104,129])), 32)
        self.assertLess(np.max(np.abs(frame[90, 85].astype(int) - [255,191,50])), 32)

    def test_restyle(self):
        import numpy as np
        from loom.raster import Renderer
        original, shot, _, layer = self.ring()
        edit = self.root/'edit'
        cli('restyle', self.pack, '--layer', f"{shot['id']}/{layer['id']}", '--fill', '#e74525', '-o', edit)
        self.assertEqual(load(edit/'manifest.json')['exact']['status'], 'invalidated')
        self.assertFalse((edit/'reports/verify.json').exists())
        for name in ('residual.index.json', 'residual.zstpack'):
            self.assertFalse((edit/'t3'/name).exists())
        cli('reconstruct', edit, '--mode', 'exact', '--out', self.root/'stale.loomplanes', reject=True)
        edited = Renderer(edit)
        for n in range(36):
            before, after = original.rgb(n), edited.rgb(n)
            changed = np.any(before != after, axis=2)
            if n == 0:
                self.assertTrue(changed[90, 85])
                self.assertFalse(changed[90, 60])
            if original.shot(n)['id'] != shot['id']:
                self.assertFalse(changed.any(), n)
                continue
            without_ring = original.rgb(n, hidden=[layer['id']])
            np.testing.assert_array_equal(without_ring, edited.rgb(n, hidden=[layer['id']]))
            footprint = np.any(before != without_ring, axis=2)
            self.assertFalse((changed & ~footprint).any(), n)

    def test_missing_frame(self):
        truncated = self.root/'missing.loomplanes'
        truncated.write_bytes(self.output.read_bytes()[:-(16+320*180*3//2)])
        self.verify(truncated, reject=True)

    def test_timestamp_order(self):
        import struct
        data = bytearray(self.output.read_bytes())
        magic, length = struct.unpack_from('<8sI', data)
        self.assertEqual(magic, b'LOOMPLN1')
        a = 12 + length + 8
        b = a + 16 + 320*180*3//2
        self.assertNotEqual(data[a:a+8], data[b:b+8])
        data[a:a+8], data[b:b+8] = data[b:b+8], data[a:a+8]
        bad = self.root/'wrong_pts.loomplanes'
        bad.write_bytes(data)
        self.verify(bad, reject=True)


if __name__ == '__main__':
    unittest.main()
