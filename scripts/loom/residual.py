"""Indexed zstd modulo-byte correction and streamable LOOMPLANES container."""
import json
from pathlib import Path
import struct

import numpy as np
import zstandard as zstd

from . import read_json, read_jsonl, sha, write_json
from .probe import active_planes, decode_video, plane_bytes, plane_shapes
from .raster import Renderer, fingerprint

HEADER = struct.Struct('<8sI')
RECORD = struct.Struct('<Qq')
MAGIC = b'LOOMPLN1'
NULL_PTS = -(1 << 63)


class BudgetExceeded(ValueError):
    pass


def make_delta(source, base):
    return ((np.asarray(source,dtype=np.int16)-np.asarray(base,dtype=np.int16))&255).astype(np.uint8)


def apply_delta(base, delta):
    return ((np.asarray(base,dtype=np.int16)+np.asarray(delta,dtype=np.int16))&255).astype(np.uint8)


def _size(shapes):
    return sum(h*w for h,w in shapes)


def split_planes(payload, shapes):
    cursor=0; planes=[]
    for h,w in shapes:
        planes.append(np.frombuffer(payload,dtype=np.uint8,count=h*w,offset=cursor).reshape(h,w))
        cursor+=h*w
    if cursor!=len(payload):
        raise ValueError('invalid active-plane byte count')
    return tuple(planes)


def encode(path, pack, manifest, rows, budget):
    renderer=Renderer(pack)
    start,end=(manifest['selection'][key] for key in ('start','end'))
    folder=pack/'t3'; folder.mkdir()
    payload_path=folder/'residual.zstpack'; index_path=folder/'residual.index.json'
    comp=zstd.ZstdCompressor(level=3); entries=[]; size=0
    def index_bytes():
        document={'format':'loom-residual/1','codec':'zstd-3/mod256','frames':entries,'payloadBytes':size}
        return (json.dumps(document,indent=2,allow_nan=False)+'\n').encode()
    try:
        with payload_path.open('wb') as fp:
            for (ordinal,frame),row in zip(decode_video(path,start,end,start_pts=None if start==0 else int(rows[0]["pts"])),rows,strict=True):
                base=renderer.planes(ordinal); source=active_planes(frame)
                if sha(plane_bytes(source))!=row['sha256'] or row['ordinal']!=ordinal:
                    raise ValueError('source drift during exact encode')
                raw=plane_bytes([make_delta(a,b) for a,b in zip(source,base,strict=True)])
                zero=not np.frombuffer(raw,dtype=np.uint8).any()
                compressed=b'' if zero else comp.compress(raw)
                entries.append({'ordinal':ordinal,'offset':size,'length':len(compressed),'rawLength':len(raw),
                                'baseSHA':sha(plane_bytes(base)),'residualSHA':sha(raw),'zero':bool(zero)})
                size+=len(compressed)
                if size>budget:
                    raise BudgetExceeded(f'exact budget exceeded at ordinal {ordinal}')
                fp.write(compressed)
        index=index_bytes()
        if size+len(index)>budget:
            raise BudgetExceeded('exact payload plus index exceeds budget')
        index_path.write_bytes(index)
        return {'status':'available','bytes':size+len(index),'payloadBytes':size,'budgetBytes':budget,
                'verified':False,'frameCount':len(entries)}
    except BaseException:
        payload_path.unlink(missing_ok=True)
        index_path.unlink(missing_ok=True)
        folder.rmdir()
        raise


def _validate_rows(rows, selection, timebase):
    start,end,count=(selection[k] for k in ('start','end','frameCount'))
    if not 0 <= start < end or end-start!=count or count!=len(rows):
        raise ValueError('invalid frame table count')
    for i,row in enumerate(rows,start):
        if row['ordinal']!=i or row['timeBase']!=timebase:
            raise ValueError('invalid frame table ordinal or time base')
        pts=row['pts']
        if pts is not None and (type(pts) is not str or str(int(pts))!=pts or not NULL_PTS < int(pts) < (1<<63)):
            raise ValueError('invalid original PTS tick')


class ExactReader:
    def __init__(self, pack, renderer=None):
        self.pack=Path(pack); self.renderer=renderer or Renderer(self.pack)
        self.manifest=self.renderer.manifest
        if self.manifest['exact']['status']!='available':
            raise ValueError('no valid exact correction in this pack')
        if self.manifest['renderer']!=fingerprint():
            raise ValueError('pinned renderer fingerprint does not match')
        self.shapes=plane_shapes(self.renderer.width,self.renderer.height); expected=_size(self.shapes)
        self.path=self.pack/'t3'/'residual.zstpack'
        self.rows=read_jsonl(self.pack/'t0'/'frames.jsonl')
        selection=self.manifest['selection']; self.start=selection['start']
        _validate_rows(self.rows,selection,self.renderer.stream['timeBase'])
        idx=read_json(self.pack/'t3'/'residual.index.json')
        self.entries=idx['frames']; extent=0
        if idx.get('format')!='loom-residual/1' or len(self.rows)!=len(self.entries):
            raise ValueError('invalid correction index format or count')
        for offset,entry in enumerate(self.entries,self.start):
            length=entry['length']; zero=entry.get('zero') is True
            for k in ('baseSHA','residualSHA'):
                v=entry[k]
                if not isinstance(v,str) or len(v)!=64 or any(x not in '0123456789abcdef' for x in v):
                    raise ValueError('invalid correction digest')
            if (type(length) is not int or entry['ordinal']!=offset or entry['offset']!=extent
                or entry['rawLength']!=expected or (zero and length!=0)
                or (not zero and not 0<length<=expected+expected//64+1024)):
                raise ValueError('invalid correction index offset, length, or order')
            extent+=length
        if extent!=idx['payloadBytes'] or extent!=self.path.stat().st_size:
            raise ValueError('correction index does not cover payload exactly')
        self.decoder=zstd.ZstdDecompressor()

    def planes(self, ordinal):
        i=ordinal-self.start
        if not 0<=i<len(self.entries):
            raise ValueError('ordinal outside correction index')
        e=self.entries[i]
        base=self.renderer.planes(ordinal)
        if sha(plane_bytes(base))!=e['baseSHA']:
            raise ValueError(f'predictor digest drift at ordinal {ordinal}')
        expected=e['rawLength']
        if e.get('zero') is True:
            raw=bytes(expected)
        else:
            with self.path.open('rb') as fp:
                fp.seek(e['offset']); compressed=_read_exact(fp,e['length'])
            try:
                declared=zstd.frame_content_size(compressed)
                if declared!=expected:
                    raise ValueError('invalid zstd declared plane size')
                raw=self.decoder.decompress(compressed,max_output_size=expected,allow_extra_data=False)
            except zstd.ZstdError as exc:
                raise ValueError(f'invalid zstd correction at ordinal {ordinal}: {exc}') from exc
        if len(raw)!=expected or sha(raw)!=e['residualSHA']:
            raise ValueError(f'correction payload digest or size mismatch at {ordinal}')
        restored=tuple(apply_delta(a,b) for a,b in zip(base,split_planes(raw,self.shapes),strict=True))
        if sha(plane_bytes(restored))!=self.rows[i]['sha256']:
            raise ValueError(f'reconstructed native digest mismatch at {ordinal}')
        return restored


def _read_exact(fp,length):
    parts=[]
    remaining=length
    while remaining:
        part=fp.read(remaining)
        if not part:
            raise ValueError('truncated LOOM stream')
        parts.append(part); remaining-=len(part)
    return b''.join(parts)


def reconstruct(pack, mode, fp):
    renderer=Renderer(pack); manifest=renderer.manifest
    rows=read_jsonl(Path(pack)/'t0'/'frames.jsonl'); selection=manifest['selection']; stream=manifest['stream']
    _validate_rows(rows,selection,stream['timeBase'])
    render=ExactReader(pack,renderer).planes if mode=='exact' else renderer.planes
    head={**selection, **{k:stream[k] for k in ('width','height','pixFmt','timeBase')},'mode':mode}
    metadata=json.dumps(head,separators=(',',':'),allow_nan=False).encode()
    fp.write(HEADER.pack(MAGIC,len(metadata))); fp.write(metadata)
    for row in rows:
        ordinal,pts=row['ordinal'],row['pts']
        planes=render(ordinal)
        fp.write(RECORD.pack(ordinal,NULL_PTS if pts is None else int(pts)))
        fp.write(plane_bytes(planes))


class PlanesReader:
    def __init__(self,fp):
        self.fp=fp
        magic,n=HEADER.unpack(_read_exact(fp,HEADER.size))
        if magic!=MAGIC or not 0<n<=65536:
            raise ValueError('bad LOOMPLANES header')
        self.header=json.loads(_read_exact(fp,n))
        h=self.header
        if h['pixFmt']!='yuv420p' or not (0<h['width']<=8192 and 0<h['height']<=8192):
            raise ValueError('unsupported LOOMPLANES frame format')
        if not 0<=h['start']<h['end'] or h['end']-h['start']!=h['frameCount']:
            raise ValueError('invalid LOOMPLANES frame count')
        self.shapes=plane_shapes(h['width'],h['height']); self.size=_size(self.shapes)

    def __iter__(self):
        for _ in range(self.header['frameCount']):
            ordinal,pts=RECORD.unpack(_read_exact(self.fp,RECORD.size))
            yield ordinal,None if pts==NULL_PTS else str(pts),split_planes(_read_exact(self.fp,self.size),self.shapes)
        if self.fp.read(1):
            raise ValueError('extra data after declared frame count')

