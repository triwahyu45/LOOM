"""Restricted SVG and a versioned deterministic CPU YUV predictor."""
from functools import lru_cache
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from . import read_json, safe_file, sha

SVG = '{http://www.w3.org/2000/svg}'
TOKEN = re.compile(r'[A-Za-z]|[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[Ee][-+]?\d+)?')
HEX = re.compile(r'#[0-9a-fA-F]{6}\Z')
MATRICES = {'bt709': (2126, 722), 'smpte170m': (2990, 1140), 'bt470bg': (2990, 1140),
            'bt2020nc': (2627, 593), 'smpte240m': (2120, 870)}
SITING = {'left', 'center', 'topleft', 'top', 'bottomleft', 'bottom'}


def fingerprint():
    return {'engine': 'loom-cpu/1.0', 'numpy': np.__version__, 'opencv': cv2.__version__,
            'opencvBuild': sha(cv2.getBuildInformation().encode()), 'sourceSHA': sha(Path(__file__).read_bytes()),
            'fixedGrid': 16, 'antialias': 2, 'cubicTolerance': 0.25}


def color_config(stream):
    matrix, limits, siting = (stream.get(k) for k in ('colorMatrix','colorRange','chromaLocation'))
    if matrix not in MATRICES or limits not in ('tv','pc') or siting not in SITING:
        raise ValueError(f'unsupported/undeclared color config: matrix={matrix}, range={limits}, siting={siting}')
    return *MATRICES[matrix], limits, siting


def _divide(values, denominator):
    return (values + denominator // 2) // denominator


def _chroma(samples, siting):
    # 2-sample box at a centered axis, 1:2:1 at a co-sited axis, edge replicated.
    rows, cols = samples.shape
    ix, iy = np.arange(0, cols, 2), np.arange(0, rows, 2)
    if siting.endswith('left'):
        horizontal = samples[:, np.maximum(ix-1, 0)] + 2*samples[:, ix] + samples[:, np.minimum(ix+1, cols-1)]
    else:
        horizontal = 2*(samples[:, ix] + samples[:, np.minimum(ix+1, cols-1)])
    if siting.startswith('bottom'):
        iy = np.minimum(iy+1, rows-1)
    if siting.startswith(('top', 'bottom')):
        return horizontal[np.maximum(iy-1, 0)] + 2*horizontal[iy] + horizontal[np.minimum(iy+1, rows-1)]
    return 2*(horizontal[iy] + horizontal[np.minimum(iy+1, rows-1)])


def rgb_to_planes(rgb, stream):
    kr, kb, limits, siting = color_config(stream)
    r, g, b = np.moveaxis(rgb.astype(np.int32), -1, 0)
    y = kr*r + (10000-kr-kb)*g + kb*b
    ys, cs, offset = (219,224,16) if limits == 'tv' else (255,255,0)
    y8 = np.clip(offset + _divide(y*ys, 2550000), 0, 255).astype(np.uint8)
    uv = []
    for channel, constant in ((b,kb), (r,kr)):
        # i64 only for weighted chroma to prevent arithmetic overflow.
        diff = _chroma(10000*channel-y, siting).astype(np.int64)
        uv.append(np.clip(128 + _divide(cs*diff, 16*510*(10000-constant)),0,255).astype(np.uint8))
    return y8, *uv


def planes_to_rgb(planes, stream):
    kr, kb, limits, siting = color_config(stream)
    y, u, v = planes
    h,w = y.shape
    # Preview/fitting interpolates at the actual chroma sample positions.
    x0 = 0 if siting.endswith('left') else .5
    y0 = 0 if siting.startswith('top') else 1 if siting.startswith('bottom') else .5
    gx, gy = np.meshgrid((np.arange(w,dtype=np.float32)-x0)/2, (np.arange(h,dtype=np.float32)-y0)/2)
    def up(c):
        return cv2.remap(c.astype(np.float32)-128, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ys, cs, offset = (219,224,16) if limits == 'tv' else (255,255,0)
    yy = (y.astype(np.float32)-offset)*(255/ys)
    red = yy + up(v)*(510*(1-kr/10000)/cs)
    blue = yy + up(u)*(510*(1-kb/10000)/cs)
    green = (10000*yy-kr*red-kb*blue)/(10000-kr-kb)
    return np.clip(np.rint(np.stack((red,green,blue),axis=-1)),0,255).astype(np.uint8)


def parse_path(data, relative=False):
    """Return explicit commands, rejecting unsupported syntax and open subpaths."""
    if TOKEN.sub('', data).strip(' ,\r\n\t'):
        raise ValueError('invalid SVG path characters')
    tokens = TOKEN.findall(data)
    sizes = {'M':2, 'L':2, 'C':6, 'Z':0}
    i, command, current, origin, opened = 0, None, (0,0), (0,0), False
    result = []
    while i < len(tokens):
        if tokens[i].isalpha():
            command = tokens[i]
            i += 1
        if command is None or command.upper() not in sizes or (not relative and command.islower()):
            raise ValueError('unsupported SVG command')
        kind = command.upper()
        n = sizes[kind]
        if i+n > len(tokens) or (kind == 'M') == opened:
            raise ValueError('unclosed SVG or missing point')
        values = [float(t) for t in tokens[i:i+n]]
        if any(not np.isfinite(v) or abs(v)>1000000 for v in values):
            raise ValueError('coordinate out of bounds')
        i += n
        if command.islower():
            values = [v+current[j%2] for j,v in enumerate(values)]
        if kind == 'M':
            origin, opened = tuple(values), True
            command = 'l' if command.islower() else 'L'
        elif kind == 'Z':
            opened, current, command = False, origin, None
        if values:
            current = tuple(values[-2:])
        result.append((kind,values))
    if opened or not result:
        raise ValueError('missing SVG closing command')
    return result


def _cubic(p, a, b, q, result, depth=0):
    # Distance to the two linear-control points bounds curve-to-chord error,
    # including collinear overshoot and degenerate chords.
    x1,y1=a; x2,y2=p; x3,y3=q
    ex=(x1-(2*x2+x3)/3)**2 + (y1-(2*y2+y3)/3)**2
    x4,y4=b
    ey=(x4-(x3+2*x2)/3)**2 + (y4-(y3+2*y2)/3)**2
    if max(ex,ey) <= .0625:
        result.append(q)
        return
    if depth >= 13:
        raise ValueError('cubic subdivision limit')
    pa=((p[0]+a[0])/2,(p[1]+a[1])/2)
    ab=((a[0]+b[0])/2,(a[1]+b[1])/2)
    bq=((b[0]+q[0])/2,(b[1]+q[1])/2)
    l=((pa[0]+ab[0])/2,(pa[1]+ab[1])/2)
    r=((ab[0]+bq[0])/2,(ab[1]+bq[1])/2)
    mid=((l[0]+r[0])/2,(l[1]+r[1])/2)
    _cubic(p,pa,l,mid,result,depth+1)
    _cubic(mid,r,bq,q,result,depth+1)

def flatten(commands):
    paths, points = [], None
    for kind, values in commands:
        xy = np.array(values,dtype=np.float64).reshape(-1,2)
        if kind == 'M':
            points = [xy[0]]
        elif kind == 'L':
            points.append(xy[0])
        elif kind == 'C':
            _cubic(points[-1], *xy, points)
        elif kind == 'Z' and len(points)>=3:
            paths.append(np.array(points))
    return paths


def load_svg(file):
    with Path(file).open('rb') as f:
        text = f.read(8*1024*1024+1)
    if len(text)>8*1024*1024 or b'<!' in text or b'<?' in text or b'\x00' in text:
        raise ValueError('unsafe SVG prolog or size')
    root = ET.fromstring(text)
    if root.tag != SVG+'svg' or set(root.attrib)-{'width','height','viewBox'} or root.text and root.text.strip():
        raise ValueError('asset is not a restricted SVG')
    result = []
    for path in root:
        if (path.tag != SVG+'path' or len(path) or set(path.attrib)-{'d','fill-rule','fill'}
                or path.get('fill-rule') != 'evenodd' or not HEX.fullmatch(path.get('fill','#000000'))
                or (path.text and path.text.strip()) or (path.tail and path.tail.strip())):
            raise ValueError('SVG may only contain inline even-odd paths')
        result.extend(flatten(parse_path(path.attrib['d'])))
    return result


def mask_roi(paths, width, height):
    if not paths:
        return None
    xy = np.vstack(paths)
    x0,y0 = np.maximum(0,np.floor(xy.min(axis=0)-1).astype(int))
    x1,y1 = np.minimum((width,height),np.ceil(xy.max(axis=0)+1).astype(int))
    if x1<=x0 or y1<=y0:
        return None
    mask = np.zeros(((y1-y0)*2,(x1-x0)*2),dtype=np.uint8)
    contours = [np.rint(((p-(x0,y0))*2-.5)*16).astype(np.int32) for p in paths]
    cv2.fillPoly(mask,contours,1,lineType=cv2.LINE_8,shift=4)
    coverage = mask[::2,::2]+mask[::2,1::2]+mask[1::2,::2]+mask[1::2,1::2]
    return slice(y0,y1),slice(x0,x1),coverage


def _rgb_value(color):
    if not isinstance(color,str) or not HEX.fullmatch(color):
        raise ValueError('fill requires #RRGGBB')
    return np.array([int(color[i:i+2],16) for i in (1,3,5)],dtype=np.uint32)


class Renderer:
    def __init__(self, pack):
        self.pack = Path(pack)
        self.manifest = read_json(self.pack/'manifest.json')
        if self.manifest.get('format') != 'loom/1':
            raise ValueError('unsupported manifest format')
        self.stream = self.manifest['stream']
        self.width,self.height = (self.stream[k] for k in ('width','height'))
        if not (0<self.width<=8192 and 0<self.height<=8192):
            raise ValueError('unsupported predictor dimensions')
        color_config(self.stream)
        self.shots = read_json(self.pack/'t1'/'shots.json')['shots']
        self._model = lru_cache(maxsize=2)(self._load)
        self._asset = lru_cache(maxsize=192)(load_svg)

    def shot(self, ordinal):
        for shot in self.shots:
            if shot['start']<=ordinal<shot['end']:
                return shot
        raise ValueError(f'no shot for ordinal {ordinal}')

    def _load(self, shot_id):
        folder = safe_file(self.pack/'shots',f'shot.{shot_id}')
        return folder,read_json(folder/'layers.json'),read_json(folder/'tracks.json')

    def model(self, ordinal):
        return self._model(self.shot(ordinal)['id'])[1]

    def rgb(self, ordinal, hidden=()):
        shot = self.shot(ordinal)
        folder, model, tracks = self._model(shot['id'])
        rgb = np.zeros((self.height,self.width,3),dtype=np.uint8)
        for layer in sorted(model['layers'],key=lambda row:row['z']):
            if layer['blend'] != 'source-over':
                raise ValueError('unknown layer blend')
            if layer.get('mask') is not None:
                raise ValueError('only self-contained path masks are supported')
            if not layer['visible'] or layer['id'] in hidden:
                continue
            track = tracks['tracks'].get(layer['trackId'],{})
            if not track.get('start',shot['start']) <= ordinal < track.get('end',shot['end']):
                continue
            paths = self._asset(safe_file(folder,layer['asset']))
            frame = track.get('frames',{}).get(str(ordinal),{})
            if not frame.get('visible',True):
                continue
            if frame.get('matrix') is not None:
                matrix = np.asarray(frame['matrix'],dtype=np.float64)
                if matrix.shape != (3,3) or not np.isfinite(matrix).all():
                    raise ValueError('invalid track matrix')
                paths=[cv2.perspectiveTransform(p[None,:,:],matrix)[0] for p in paths]
            roi = mask_roi(paths,self.width,self.height)
            if roi is None:
                continue
            ys,xs,coverage = roi
            opacity = layer['opacity']
            if not isinstance(opacity,(int,float)) or not 0<=opacity<=1:
                raise ValueError('invalid layer opacity')
            alpha = coverage.astype(np.uint32)[:,:,None]*int(round(opacity*255))
            fill = model['palette'][layer['fillRole']]
            color = _rgb_value(fill)
            if layer.get('gradient'):
                # Stored endpoints are offsets from the editable role color.
                d = layer['gradient']
                normal = np.array(d['axis'],dtype=np.int64)
                gy,gx = np.ogrid[ys.start:ys.stop,xs.start:xs.stop]
                quantity = np.clip((gx*normal[0]+gy*normal[1]+normal[2]) >> d.get('axisShift',0),-128,128)
                color = np.clip(color.astype(np.int64)+_divide(quantity[:,:,None]*np.array(d['delta'],dtype=np.int64),128),0,255).astype(np.uint32)
            dest = rgb[ys,xs]
            dest[:] = (dest.astype(np.uint32)*(1020-alpha) + color*alpha + 510)//1020
        return rgb

    def planes(self, ordinal):
        return rgb_to_planes(self.rgb(ordinal),self.stream)

