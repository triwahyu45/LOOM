"""Independent decoder comparison and graph-only restyling."""
from itertools import zip_longest
import math
from pathlib import Path
import shutil

import av
import numpy as np
from skimage.metrics import structural_similarity

from . import file_sha, read_json, read_jsonl, safe_file, sha, write_json
from .raster import HEX
from .residual import PlanesReader


def _decode_reference(path, start, end):
    # Independent of T0, no MV flags and no reliance on original packet/frame mapping.
    path=Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError('reference must be a local file')
    with av.open(str(path),'r') as con:
        stream=con.streams.video[0]
        stream.codec_context.thread_count=1
        if stream.codec_context.name!='h264' or stream.sample_aspect_ratio not in (None,1):
            raise ValueError('unsupported reference stream')
        for ordinal,f in enumerate(con.decode(video=0)):
            if ordinal>=end:
                break
            if ordinal<start:
                continue
            if f.format.name!='yuv420p' or f.rotation:
                raise ValueError('unsupported independent decode plane format')
            planes=[]
            for index,p in enumerate(f.planes):
                width,height=(f.width,f.height) if index==0 else ((f.width+1)//2,(f.height+1)//2)
                raw=memoryview(p)
                active=b''.join(raw[row*p.line_size:row*p.line_size+width] for row in range(height))
                planes.append(np.frombuffer(active,dtype=np.uint8).reshape(height,width))
            yield ordinal,None if f.pts is None else str(f.pts),str(f.time_base),tuple(planes)


def _sha_planes(planes):
    return sha(b''.join(p.tobytes() for p in planes))


def _psnr(sse,n):
    return None if not n else 'inf' if not sse else 10*math.log10(255*255*n/sse)


def verify(pack, reference, reconstructed):
    pack=Path(pack); m=read_json(pack/'manifest.json'); t0=read_jsonl(pack/'t0'/'frames.jsonl')
    start,end,count=(m['selection'][k] for k in ('start','end','frameCount'))
    report={'format':'loom-verify/1','pass':False,'frameCount':0,'expectedFrameCount':count,'max_err':0,
            'mismatchCount':0,'shaMatches':0,'nativePSNR':None,'meanLumaSSIM':None,'frames':[]}
    sums=[0,0,0]; n=[0,0,0]; maxi=[0,0,0]; ssim=0.
    try:
        if file_sha(reference)!=m['source']['sha256']:
            raise ValueError('reference file digest differs from T0 source')
        reader=PlanesReader(reconstructed)
        keys={'start':start,'end':end,'frameCount':count,
              **{k:m['stream'][k] for k in ('width','height','pixFmt','timeBase')}}
        if any(reader.header.get(k)!=v for k,v in keys.items()) or len(t0)!=count:
            raise ValueError('reconstruction header or T0 frame count mismatch')
        mismatches=0
        for ref,pred,t0row in zip_longest(_decode_reference(reference,start,end),reader,t0):
            if ref is None or pred is None or t0row is None:
                raise ValueError('missing or extra source/prediction/T0 frame')
            i,pts,timebase,orig=ref; j,jpts,new=pred
            if i!=j or pts!=jpts or (i,pts,timebase)!=(t0row['ordinal'],t0row['pts'],t0row['timeBase']):
                raise ValueError(f'frame order or original timing mismatch at {i}')
            ref_hash=_sha_planes(orig); new_hash=_sha_planes(new)
            if ref_hash!=t0row['sha256']:
                raise ValueError(f'independent decode disagrees with T0 at ordinal {i}')
            err=0; frame_sse=0; samples=0
            for plane,(a,b) in enumerate(zip(orig,new,strict=True)):
                d=a.astype(np.int16)-b.astype(np.int16)
                mx=int(abs(d).max()); sq=int(np.square(d,dtype=np.int32).sum(dtype=np.int64))
                sums[plane]+=sq; n[plane]+=d.size; maxi[plane]=max(maxi[plane],mx)
                err=max(err,mx); frame_sse+=sq; samples+=d.size
            min_dim=min(orig[0].shape)
            if not frame_sse:
                score=1.0
            elif min_dim>=3:
                score=float(structural_similarity(orig[0],new[0],data_range=255,win_size=min(7, min_dim - (min_dim % 2 == 0))))
            else:
                score=0.0
            ssim+=score; hash_match=ref_hash==new_hash
            mismatches+=int(not hash_match or err!=0)
            report['shaMatches']+=int(hash_match)
            report['frameCount']+=1
            report['max_err']=max(report['max_err'],err)
            report['frames'].append({'ordinal':i,'pts':pts,'sourceSHA':ref_hash,'reconstructionSHA':new_hash,
                                     'shaMatch':hash_match,'max_err':err,'psnr':_psnr(frame_sse,samples),'ssim':score})
            report['mismatchCount']=mismatches
        report['pass']=mismatches==0 and report['frameCount']==count
        report['mode']=reader.header['mode']
        report['nativePSNR']=_psnr(sum(sums),sum(n))
        report['pooledPSNR']=report['nativePSNR']
        report['meanLumaSSIM']=ssim/max(1,report['frameCount'])
        report['planes']={k:{'max_err':maxi[i],'sse':sums[i],'samples':n[i],'psnr':_psnr(sums[i],n[i])}
                          for i,k in enumerate('YUV')}
    except (ValueError, OSError, KeyError, IndexError, TypeError, av.FFmpegError) as exc:
        report['error']=str(exc)
    folder=safe_file(pack,'reports'); folder.mkdir(exist_ok=True)
    write_json(safe_file(folder,'verify.json'),report)
    return report


def restyle(pack, destination, target, fill):
    pack=Path(pack).resolve(); destination=Path(destination).resolve()
    if not HEX.fullmatch(fill) or target.count('/')!=1:
        raise ValueError('restyle requires SHOT/LAYER and #RRGGBB')
    if destination==pack or destination.is_relative_to(pack) or pack.is_relative_to(destination):
        raise ValueError('edit output must be outside the source pack')
    shot,layer=target.split('/')
    shot=shot.removeprefix('shot.')
    path=safe_file(pack/'shots',f'shot.{shot}/layers.json')
    model=read_json(path)
    chosen=[node for node in model['layers'] if node['id']==layer]
    if len(chosen)!=1:
        raise ValueError(f'layer not found: {target}')
    manifest=read_json(pack/'manifest.json')
    newrole=f'edit-{layer}'; suffix=0
    while newrole in model['palette']:
        suffix+=1; newrole=f'edit-{layer}-{suffix}'
    model['palette'][newrole]=fill.upper(); chosen[0]['fillRole']=newrole
    destination.mkdir(parents=True,exist_ok=False)
    for name in ('manifest.json','INDEX.md','t0','t1','shots'):
        src=safe_file(pack,name); dst=destination/name
        if src.is_dir():
            # A pack is portable data, not an arbitrary filesystem copier.
            if any(p.is_symlink() for p in src.rglob('*')):
                raise ValueError('symlinked pack content is not portable')
            shutil.copytree(src,dst)
        else:
            shutil.copy2(src,dst)
    manifest['mode']='graph'
    manifest['exact']={'status':'invalidated','reason':'restyled graph; no inherited correction or proof'}
    if 'storage' in manifest:
        manifest['storage']['correctionBytes']=0
    manifest['edit']={'shot':shot,'layer':layer,'fillRole':newrole}
    write_json(destination/'manifest.json',manifest)
    write_json(destination/path.relative_to(pack),model)
    return manifest
