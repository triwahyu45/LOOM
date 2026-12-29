"""Deterministic Lab palette and hole-aware inferred, editable vector assets."""
from io import BytesIO
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import vtracer

from . import write_json
from .probe import active_planes, decode_video
from .raster import flatten, mask_roi, parse_path, planes_to_rgb

TRACE = vtracer.Config(clustering='bw',hierarchical='cutout',mode='spline',filter_speckle=1)


def _hex(rgb):
    return '#'+''.join(f'{int(c):02X}' for c in rgb)


def _assign(lab, palette):
    _, labels=cv2.batchDistance(lab.reshape(-1,3).astype(np.float32),palette,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)
    return labels.reshape(lab.shape[:2]).astype(np.uint8)


def _palette(lab):
    h,w=lab.shape[:2]; s=min(1,max(960/w,540/h))
    fit=cv2.resize(lab,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA) if s<1 else lab
    px=fit.reshape(-1,3)
    stride=max(1,len(px)//18000)
    train=px[::stride][:18000].astype(np.float32)
    held=px[stride//2::max(stride*2+1,3)][:9000].astype(np.float32)
    prev=None
    for n in (16,24,32):
        k=min(n,len(np.unique(train,axis=0)))
        cv2.setRNGSeed(0)
        _,_,centers=cv2.kmeans(train,k,None,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,20,.1),1,cv2.KMEANS_PP_CENTERS)
        error=float(np.mean(np.min(((held[:,None,:]-centers[None,:,:])**2).sum(axis=2),axis=1)))
        if prev is not None and (error>prev*.82 or abs(prev-error)<1.5):
            break
        palette=centers[np.lexsort((centers[:,2],centers[:,1],centers[:,0]))]
        prev=error
        if error<8:
            break
    return palette


def _n(value):
    return f'{value:.2f}'.rstrip('0').rstrip('.') or '0'


def _serialize(commands, offset):
    return ' '.join(cmd+(' '.join(_n(v+offset[i%2]) for i,v in enumerate(vals)) if vals else '') for cmd,vals in commands)


def _topology(mask):
    _, h=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    return [] if h is None else h[0]


def _polys(mask):
    loops, _=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    result=[]
    for contour in loops:
        points=cv2.approxPolyDP(contour,.38,True).reshape(-1,2).astype(float)+.5
        if len(points)<3:
            x,y,w,h=cv2.boundingRect(contour)
            points=np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]],dtype=float)
        result.extend([('M',points[0].tolist()), *[('L',p.tolist()) for p in points[1:]], ('Z',[])])
    return result


def trace_mask(mask, offset=(0,0)):
    # Crop to the exact non-empty support, retaining a one-pixel background border.
    ys,xs=np.nonzero(mask)
    if not len(ys):
        return ''
    xmin,xmax,ymin,ymax=int(xs.min()),int(xs.max())+1,int(ys.min()),int(ys.max())+1
    padded=np.pad(np.asarray(mask,dtype=np.uint8)[ymin:ymax,xmin:xmax],1)
    buf=BytesIO(); Image.fromarray((1-padded)*255).convert('L').save(buf,format='PNG',compress_level=1)
    chosen=None
    try:
        svg=ET.fromstring(vtracer.convert_bytes(buf.getvalue(),TRACE,format='png'))
        normalized=[]
        for node in svg:
            if not node.tag.endswith('}path'):
                raise ValueError('unexpected non-path')
            transform=node.get('transform','')
            m=re.fullmatch(r'translate\(\s*([-\d.]+)[ ,]+([-\d.]+)\s*\)',transform) if transform else None
            if transform and not m:
                raise ValueError('unsupported tracer transform')
            x,y=(map(float,m.groups()) if m else (0,0))
            commands=parse_path(node.attrib['d'],relative=True)
            normalized.extend((cmd,[v+(x,y)[i%2] for i,v in enumerate(vals)]) for cmd,vals in commands)
        h,w=padded.shape
        roi=mask_roi(flatten(normalized),w,h)
        if roi is not None:
            raster=np.zeros_like(padded); sy,sx,cov=roi; raster[sy,sx]=(cov>=3)
            union=np.logical_or(raster,padded).sum()
            iou=np.logical_and(raster,padded).sum()/max(union,1)
            def holes(a):
                return sum(row[3]>=0 for row in _topology(a))
            if iou>=.80 and holes(padded)==holes(raster):
                chosen=normalized
    except (RuntimeError,ValueError,KeyError,ET.ParseError):
        pass
    if chosen is None:
        chosen=_polys(padded)
    return _serialize(chosen,(offset[0]+xmin-1,offset[1]+ymin-1))


def _rect(w,h):
    return f'M0 0 L{w} 0 L{w} {h} L0 {h} Z'


def _gradient(rgb, labels):
    # Held-out validation for a smooth low-complexity background, robust to foreground.
    h,w=labels.shape
    ds=max(2,min(w,h)//90)
    gy,gx=np.mgrid[0:h:ds,0:w:ds]; vals=rgb[::ds,::ds].reshape(-1,3).astype(float)
    x=gx.ravel()/max(w-1,1)-.5; y=gy.ravel()/max(h-1,1)-.5
    design=np.column_stack((np.ones(len(x)),x,y)); hold=np.arange(len(x))%5==0
    train=np.flatnonzero(~hold)
    if len(train)<16 or hold.sum()<4:
        return None
    for _ in range(3):
        fit=np.linalg.lstsq(design[train],vals[train],rcond=None)[0]
        err=np.mean((design[train]@fit-vals[train])**2,axis=1)
        train=train[err<=np.percentile(err,75)+1]
        if len(train)<12:
            return None
    flat=np.sum((vals[hold]-fit[0])**2,axis=1)
    pred=np.sum((vals[hold]-design[hold]@fit)**2,axis=1)
    if not np.median(pred)<.7*np.median(flat) or np.median(pred)>160:
        return None
    sy,sx=fit[2],fit[1]
    if np.linalg.norm(sy) > 1.8*np.linalg.norm(sx):
        axis=[0,round(256/max(h-1,1)), -128]; delta=sy*.5
    elif np.linalg.norm(sx) > 1.8*np.linalg.norm(sy):
        axis=[round(256/max(w-1,1)),0,-128]; delta=sx*.5
    else:
        return None
    px=axis[0]*gx+axis[1]*gy+axis[2]
    # Axis is 16.16 fixed-point to keep nonzero slopes on wide frames.
    if axis[0]: axis=[round(256*65536/max(w-1,1)),0,-128*65536]
    elif axis[1]: axis=[0,round(256*65536/max(h-1,1)),-128*65536]
    else:
        v=0 if np.linalg.norm(sx)>np.linalg.norm(sy) else 1
        axis=[0,0,-128*65536]; axis[v]=round(256*65536/max((w,h)[v]-1,1))
    return _hex(np.clip(np.rint(fit[0]),0,255)),{'axis':axis,'delta':np.rint(delta).astype(int).tolist(),'axisShift':16}


def _regions(rgb, labels, palette, bg):
    h,w=labels.shape
    grad=_gradient(rgb,labels)
    if grad:
        role_rgb,d=grad
        center=np.array([int(role_rgb[i:i+2],16) for i in (1,3,5)])
        yy,xx=np.ogrid[:h,:w]
        a=d['axis']; q=np.clip((a[0]*xx+a[1]*yy+a[2])>>d['axisShift'],-128,128)
        predicted=center+q[:,:,None]*np.array(d['delta'])[None,None,:]//128
        candidate=np.max(np.abs(predicted-rgb),axis=2)>20
    else:
        candidate=labels!=bg
    output=[]
    cutoff=max(12,round(w*h*.00012))
    for k in np.unique(labels[candidate]):
        mask=(candidate&(labels==k)).astype(np.uint8)
        n, comps, stats, _=cv2.connectedComponentsWithStats(mask,connectivity=8)
        for i in range(1,n):
            x,y,ww,hh,area=map(int,stats[i]);
            if area<cutoff and not (area>=24 and max(ww,hh)>=24 and area>=max(ww,hh)*.25):
                continue
            crop=(comps[y:y+hh,x:x+ww]==i).astype(np.uint8)
            output.append((area,[x,y,ww,hh],int(k),crop))
    return sorted(output,key=lambda r:(-r[0],r[1],r[2]))[:60],grad
    for k in np.unique(labels[candidate]):
        mask=(candidate&(labels==k)).astype(np.uint8)
        n, comps, stats, _=cv2.connectedComponentsWithStats(mask,connectivity=8)
        for i in range(1,n):
            x,y,ww,hh,area=map(int,stats[i]);
            if area<cutoff and not (area>=24 and max(ww,hh)>=24 and area>=max(ww,hh)*.25):
                continue
            crop=(comps[y:y+hh,x:x+ww]==i).astype(np.uint8)
            output.append((area,[x,y,ww,hh],int(k),crop))
    return sorted(output,key=lambda r:(-r[0],r[1],r[2]))[:60],grad


def _iou(a,b):
    x,y,w,h=a; X,Y,W,H=b
    common=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return common/max(1,w*h+W*H-common)


def build(path, pack, manifest, shots, frame_rows):
    start=manifest['selection']['start']; end=manifest['selection']['end']; stream=manifest['stream']
    w,h=stream['width'],stream['height']; shots_dir=pack/'shots'; shots_dir.mkdir()
    si=-1; current=None; model=tracks=folder=None; index=[]
    def finish():
        if current is None:
            return
        for t in tracks.values():
            keys=t['translationKeys']
            if len(keys)<2:
                continue
            pts=[int(k[0]) for k in keys]
            from scipy.interpolate import PchipInterpolator
            dx=PchipInterpolator(pts,[k[1] for k in keys],extrapolate=False)
            dy=PchipInterpolator(pts,[k[2] for k in keys],extrapolate=False)
            t0_pts={r['ordinal']:r['pts'] for r in frame_rows[current['start']-start:current['end']-start]}
            for frame in t['frames'].values():
                ordinal=frame['ordinal']
                tx,ty=float(dx(int(t0_pts[ordinal]))),float(dy(int(t0_pts[ordinal])))
                frame['matrix']=(np.array([[1,0,tx],[0,1,ty],[0,0,1]])@matrices[ordinal]).round(8).tolist()
        sid=current['id']; lo=current['start']; hi=current['end']
        write_json(folder/'layers.json',model); write_json(folder/'tracks.json',{'tracks':tracks})
        (folder/'summary.md').write_text(f'# Shot {sid}\n\nDisplay ordinals [{lo}, {hi}). {len(model["layers"])} editable hypotheses.\n\nGeometry and palette inferred from flattened pixels; original text, fonts, depth and unseen artwork are unknown.\n',encoding='utf-8')
        index.append(f'- [Shot {sid}](shots/shot.{sid}/summary.md): {lo}:{hi}; {len(model["layers"])} vector nodes')

    for ordinal,f in decode_video(path,start,end,start_pts=None if start==0 else int(frame_rows[start-start]["pts"])):
        if current is None or ordinal==current['end']:
            finish(); si+=1; current=shots[si]; sid=current['id']
            folder=shots_dir/f'shot.{sid}'; (folder/'paths').mkdir(parents=True)
            model={'format':'loom-layers/1','palette':{},'layers':[]}; tracks={}
            anchor=None; latest=[]; base=None; bg=None; previous_preview=None; H_total=np.eye(3); anchor_cam=None; flash_next=False; matrices={}
        status=current['camera'][ordinal-current['start']]
        is_flash=status.get('reason')=='flash'
        rgb=planes_to_rgb(active_planes(f),stream)
        small=cv2.resize(rgb,(128,72),interpolation=cv2.INTER_AREA)
        # Track cheap motion/shape changes without saving per-frame posterizations.
        gap=0 if anchor is None else ordinal-anchor
        pair=status.get('pairMatrix')
        if pair is not None and not flash_next:
            H_total=np.asarray(pair)@H_total
        matrices[ordinal]=H_total.copy()
        flash_next=is_flash
        reference=base
        if base is not None and not np.allclose(H_total,np.eye(3)):
            P=np.diag([128/w,72/h,1.]); reference=cv2.warpPerspective(base,P@H_total@np.linalg.inv(P),(128,72),borderMode=cv2.BORDER_REPLICATE)
        error=0 if reference is None else float(cv2.absdiff(small,reference).mean())
        change=0 if previous_preview is None else float(cv2.absdiff(small,previous_preview).mean())
        needs_anchor=anchor is None or (not is_flash and gap>=8 and error>32 and change>14) or (not is_flash and gap>=36 and error>8)
        previous_preview=small
        if needs_anchor:
            lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
            if anchor is None:
                palette=_palette(lab)
                palette_rgb=cv2.cvtColor(np.rint(palette).astype(np.uint8)[None],cv2.COLOR_LAB2RGB)[0]
                model['palette'].update({f'p{i:02}':_hex(c) for i,c in enumerate(palette_rgb)})
                # Keep a stable shot background, not a synthetic foreground plate.
                labels=_assign(lab,palette)
                border=np.concatenate((labels[0],labels[-1],labels[:,0],labels[:,-1]))
                bg=int(np.bincount(border).argmax())
            else:
                labels=_assign(lab,palette)
            regions,gradient=_regions(rgb,labels,palette,bg)
            anchor=ordinal; base=small; H_total=np.eye(3)
            event={'ordinal':ordinal,'reason':'shape/reveal error' if latest else 'vector base','fitError':round(error,3)}
            current['anchors'].append(event)
            old=latest; latest=[]
            matched={}
            if len(old)>1 and regions:
                costs=np.array([[1-_iou(a['bbox'],r[1])+.4*(a['fillRole']!=f'p{r[2]:02}') for r in regions] for a in old[1:]])
                ir,ic=linear_sum_assignment(costs)
                matched={int(c):old[int(r)+1]['role'] for r,c in zip(ir,ic) if costs[r,c]<.7}
            inputs=[(None,[0,0,w,h],bg,None),*regions]
            for z,(area,bbox,k,m) in enumerate(inputs):
                lid=f'l{len(model["layers"]):04d}'; asset=f'paths/{lid}.svg'
                rgbrole=f'p{k:02}'; e={'anchor':ordinal,'method':'Lab mask / VTracer','pixelCount':area}
                role='background' if z==0 else matched.get(z-1, f'shape-{lid}')
                if m is None:
                    data=_rect(w,h)
                    if gradient:
                        rgbrole='g'+lid; model['palette'][rgbrole]=gradient[0]
                else:
                    data=trace_mask(m,bbox[:2]); e['nestedLoops']=int(sum(x[3]>=0 for x in _topology(m)))
                if not data:
                    continue
                if m is not None and len(data) > max(1024,w*h*7//10):
                    data=_rect(w,h); m=None
                    e['fallback']='bbox for oversized inferred outline'
                (folder/asset).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"><path fill-rule="evenodd" d="{data}"/></svg>\n',encoding='utf-8')
                node={'id':lid,'role':role,'z':z,'bbox':bbox,'asset':asset,'fillRole':rgbrole,'opacity':1,
                      'blend':'source-over','mask':None,'trackId':lid,'visible':True,'confidence':.6,'evidence':e}
                if z==0 and gradient:
                    node['gradient']=gradient[1]
                model['layers'].append(node); latest.append(node)
                tracks[lid]={'start':ordinal,'end':current['end'],'frames':{},'method':'camera + local flow support','translationKeys':[]}
        elif not is_flash:
            for node in latest[1:]:
                t=tracks[node['trackId']]; px,py,pw,ph=node['bbox']; last=t['translationKeys'][-1][1:] if t['translationKeys'] else (0.,0.)
                dx,dy=last
                boxes=status.get('localRegions',[])
                size=(px/w+dx/w,py/h+dy/h,pw/w,ph/h)
                overlap=[(_iou(size,r['bbox']),r) for r in boxes]
                if overlap:
                    score,chosen=max(overlap,key=lambda a:a[0])
                    if score>.18:
                        dx+=chosen['delta'][0]*w; dy+=chosen['delta'][1]*h
                mat=np.array([[1,0,dx],[0,1,dy],[0,0,1.]])@H_total
                t['translationKeys'].append([frame_rows[ordinal-start]['pts'],round(dx,4),round(dy,4)])
                t['frames'][str(ordinal)]={'ordinal':ordinal,'matrix':mat.round(8).tolist(),'visible':True,
                                            'confidence':status['status']!='unknown'}
    finish()
    (pack/'INDEX.md').write_text('# LOOM vector hypotheses\n\n'+'\n'.join(index)+'\n',encoding='utf-8')
    t1=pack/'t1'/'shots.json'
    from . import read_json
    doc=read_json(t1); doc['shots']=shots; write_json(t1,doc)
