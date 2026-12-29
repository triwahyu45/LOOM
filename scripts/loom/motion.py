"""Real decoder-side vectors, shot boundaries and image-derived motion hypotheses."""
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import zstandard as zstd

from . import read_json, write_json
from .probe import active_planes, decode_video, frame_row, plane_bytes
from .raster import planes_to_rgb

MV_DTYPE = np.dtype([('source','<i4'),('w','u1'),('h','u1'),('src_x','<i2'),('src_y','<i2'),
                     ('dst_x','<i2'),('dst_y','<i2'),('flags','<u8'),('motion_x','<i4'),
                     ('motion_y','<i4'),('motion_scale','<u2')],align=False)


def _mvs(frame):
    side = frame.side_data.get('MOTION_VECTORS')
    if side is None:
        return None
    upstream = side.to_ndarray()
    packed = np.empty(len(upstream),dtype=MV_DTYPE)
    for field in MV_DTYPE.names:
        packed[field] = upstream[field]
    return packed.tobytes()


def _camera(a,b):
    h,w = a.shape
    p = np.float32([(x,y) for y in range(12,h-10,16) for x in range(12,w-10,16)]).reshape(-1,1,2)
    pairs = []
    if len(p):
        q,f,_ = cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(21,21),maxLevel=3)
        if q is not None:
            back,r,_ = cv2.calcOpticalFlowPyrLK(b,a,q,None,winSize=(21,21),maxLevel=3)
            if back is not None:
                use = (f[:,0]>0)&(r[:,0]>0)&(np.linalg.norm((p-back)[:,0],axis=1)<=1.5)
                # Reject unsupported/flat flow even if the tracker returned a position.
                pairs.append(('lk',p[use,0],q[use,0]))
    orb = None
    for attempt in range(2):
        if attempt==0:
            if not pairs:
                continue
            method,p,q = pairs[0]
        else:
            orb = cv2.ORB_create(nfeatures=1000)
            ka,da = orb.detectAndCompute(a,None)
            kb,db = orb.detectAndCompute(b,None)
            if da is None or db is None:
                break
            matches = cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True).match(da,db)
            matches = sorted((m for m in matches if m.distance<=55),key=lambda m:(m.distance,m.queryIdx,m.trainIdx))
            p = np.float32([ka[m.queryIdx].pt for m in matches]); q = np.float32([kb[m.trainIdx].pt for m in matches])
            method = 'orb'
        if len(p)<24:
            continue
        hold = np.arange(len(p))%5==0
        pp,qq = p[~hold],q[~hold]
        best = None
        corners = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
        for name, solver in [('similarity',cv2.estimateAffinePartial2D),('affine',cv2.estimateAffine2D),('homography',None)]:
            if solver:
                mat, mask = solver(pp,qq,method=cv2.RANSAC,ransacReprojThreshold=2.5)
                if mat is not None:
                    mat = np.vstack((mat,[0,0,1]))
            else:
                mat,mask = cv2.findHomography(pp,qq,cv2.RANSAC,2.5)
            if mat is None or not np.isfinite(mat).all():
                continue
            chosen = mask.ravel()>0
            accepted = pp[chosen]
            cells = {(int(x*4/w),int(y*4/h)) for x,y in accepted}
            if len(accepted)<16 or len(cells)<4 or chosen.mean()<.4:
                continue
            projected = cv2.perspectiveTransform(corners[None],mat)[0]
            denom = corners@mat[2,:2]+mat[2,2]
            area = cv2.contourArea(projected,oriented=True)/(w*h)
            if (min(denom)<=.25 or not cv2.isContourConvex(projected) or not .4<area<2.5
                    or (abs(projected-corners).max()>max(w,h)*.5)):
                continue
            error = float(np.median(np.linalg.norm(cv2.perspectiveTransform(p[hold][None],mat)[0]-q[hold],axis=1)))
            if best is None and name!='similarity':
                continue
            if best is None or error < .8*best[0]:
                best = error,mat,{'method':method,'model':name,'inliers':int(chosen.sum()),'inlierFraction':round(float(chosen.mean()),4),'heldoutError':round(error,4)}
        if best is not None:
            return best[1:]
    return None,{'method':'unknown','reason':'insufficient spatially distributed consistent matches'}


def _comparison(a,b):
    da = float(np.abs(a['preview'].astype(np.int16)-b['preview']).mean())/255
    edge = float(np.not_equal(a['edges'],b['edges']).sum()/max(1,np.logical_or(a['edges'],b['edges']).sum()))
    hsv = cv2.compareHist(a['hist'],b['hist'],cv2.HISTCMP_BHATTACHARYYA)
    return da,edge,hsv


def _analyze(rgb, ordinal):
    h,w = rgb.shape[:2]
    scale = min(1,max(960/w,540/h))
    proxy = cv2.resize(rgb,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA) if scale<1 else rgb
    gray = cv2.cvtColor(proxy,cv2.COLOR_RGB2GRAY)
    prev = cv2.resize(proxy,(160,90),interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(prev,cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv],[0,1,2],None,[12,5,8],[0,180,0,256,0,256]); hist /= max(float(hist.sum()),1.)
    return {'ordinal':ordinal,'gray':gray,'preview':prev,'hist':hist,
            'edges':cv2.Canny(cv2.cvtColor(prev,cv2.COLOR_RGB2GRAY),70,155)>0}


def _motion_error(a,b,H):
    if H is None:
        return _comparison(a,b)[0]
    h,w = a['gray'].shape
    shift = cv2.warpPerspective(a['gray'],H,(w,h),borderMode=cv2.BORDER_REPLICATE)
    return float(cv2.absdiff(shift,b['gray']).mean())/255


def _local_regions(a,b,H):
    if H is None:
        return []
    h,w = a['gray'].shape
    dw,dh = (min(320,w),min(180,h))
    if min(dw,dh)<8:
        return []
    S = np.diag([dw/w,dh/h,1.0]); Hr = S@H@np.linalg.inv(S)
    aa = cv2.warpPerspective(cv2.resize(a['gray'],(dw,dh),interpolation=cv2.INTER_AREA),Hr,(dw,dh),borderMode=cv2.BORDER_REPLICATE)
    bb = cv2.resize(b['gray'],(dw,dh),interpolation=cv2.INTER_AREA)
    def flow(p,q):
        return cv2.calcOpticalFlowFarneback(p,q,None,.5,3,15,3,5,1.2,0)
    f,r = flow(aa,bb),flow(bb,aa)
    x,y = np.meshgrid(np.arange(dw,dtype=np.float32),np.arange(dh,dtype=np.float32))
    xx,yy=x+f[...,0], y+f[...,1]
    rb = cv2.remap(r,xx,yy,cv2.INTER_LINEAR)
    valid = (np.linalg.norm(f+rb,axis=2)<1.25)&(np.linalg.norm(f,axis=2)>1.4)&(xx>=0)&(yy>=0)&(xx<dw-1)&(yy<dh-1)
    bins = np.floor((np.arctan2(f[...,1],f[...,0])+np.pi)*(8/(2*np.pi))).astype(int)%8
    result=[]
    for i in range(8):
        n,labels,stats,_=cv2.connectedComponentsWithStats((valid & (bins==i)).astype(np.uint8),8)
        for j in range(1,n):
            x0,y0,ww,hh,area=map(int,stats[j]);
            if area<max(10,dw*dh//1000):
                continue
            dx,dy=np.median(f[y0:y0+hh,x0:x0+ww][labels[y0:y0+hh,x0:x0+ww]==j],axis=0)
            result.append({'bbox':[x0/dw,y0/dh,ww/dw,hh/dh],'delta':[float(dx/dw),float(dy/dh)],'support':area})
    return sorted(result,key=lambda r:-r['support'])[:12]


def build(path, pack, manifest, metadata):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    t1 = pack/'t1'; t1.mkdir()
    selection=manifest['selection']; stream=manifest['stream']; start,end=selection['start'],selection['end']
    width,height=stream['width'],stream['height']
    history=deque(maxlen=15); pending=deque(); shots=[]; events=[]; frames=[]; chunks=[]; mv_frames=[]
    codec_gops=[]; accumulated=None; flash_at=-1
    with (t1/'mvs.zstpack').open('wb') as fp:
        writer=None
        def open_shot(ordinal):
            nonlocal writer,accumulated
            shot_id=f'{len(shots):03d}'
            shots.append({'id':shot_id,'start':ordinal,'end':None,'camera':[], 'anchors':[{'ordinal':ordinal,'reason':'shot-start'}]})
            chunks.append({'shot':shot_id,'offset':fp.tell(),'rawLength':0})
            writer=zstd.ZstdCompressor(level=3).stream_writer(fp,closefd=False)
            accumulated=np.eye(3)

        def close_shot(end_ord):
            if writer is None:
                return
            writer.close()
            chunks[-1]['length']=fp.tell()-chunks[-1]['offset']
            shots[-1]['end']=end_ord

        def commit(previous,current,next_):
            nonlocal accumulated,flash_at
            ordinal=current['ordinal']; H=current.get('H'); cut=False
            if previous is not None:
                score=current['score']; med=float(np.median(history)) if history else .012
                mad=float(np.median(np.abs(np.array(history)-med))) if history else .006
                candidate=score>max(.105,med+6*max(.012,mad))
                if candidate and next_ is not None and next_['score']>.105:
                    bridge=_comparison(previous,next_)[0]
                    if bridge<min(.10,.42*min(score,next_['score'])):
                        flash_at=ordinal
                        events.append({'ordinal':ordinal,'kind':'flash','score':round(score,4)})
                if candidate and ordinal not in (flash_at,flash_at+1):
                    cut=True
                    events.append({'ordinal':ordinal,'kind':'cut','score':round(score,4)})
                    history.clear()
                elif ordinal not in (flash_at,flash_at+1):
                    history.append(score)
            if previous is None or cut:
                close_shot(ordinal)
                open_shot(ordinal)
                camera={'status':'anchor','matrix':np.eye(3).tolist()}
            elif ordinal==flash_at:
                camera={'status':'unknown','matrix':None,'reason':'flash'}
            else:
                if ordinal==flash_at+1 and current.get('bridge') is not None:
                    H,current['fit']=current['bridge']
                if H is None:
                    accumulated=None
                    shots[-1]['anchors'].append({'ordinal':ordinal,'reason':'camera-unknown'})
                sx,sy=current['gray'].shape[1]/width,current['gray'].shape[0]/height
                P=np.diag([sx,sy,1.]); native=None if H is None else np.linalg.inv(P)@H@P
                if native is not None and accumulated is not None:
                    accumulated=native@accumulated
                camera={'status':'tracked' if accumulated is not None else 'unknown',
                        'matrix':None if accumulated is None else accumulated.round(8).tolist(),
                        'pairMatrix':None if native is None else native.round(8).tolist(),**current['fit'],
                        'localRegions':current.get('local',[])}
            shots[-1]['camera'].append({'ordinal':ordinal,'pts':current['row']['pts'],**camera})
            if current['row']['key']:
                codec_gops.append(ordinal)
            payload=current['mv']
            chunk=chunks[-1]
            mv_frames.append({'ordinal':ordinal,'shot':chunk['shot'],'available':payload is not None,
                              'offset':chunk['rawLength'],'count':len(payload or b'')//MV_DTYPE.itemsize})
            if payload is not None:
                writer.write(payload)
                chunk['rawLength']+=len(payload)
            frames.append(current['row'])

        previous_commit=None
        for ordinal,frame in decode_video(path,start,end,export_mvs=True,start_pts=None if start==0 else int(metadata[start]["pts"])):
            if (frame.width,frame.height)!=(width,height) or str(frame.time_base)!=stream['timeBase']:
                raise ValueError('mid-stream format/timing change is unsupported')
            planes=active_planes(frame)
            current=_analyze(planes_to_rgb(planes,stream),ordinal)
            current.update(row=frame_row(ordinal,frame,metadata[ordinal],plane_bytes(planes)),mv=_mvs(frame))
            if pending:
                prev=pending[-1]
                H,fit=_camera(prev['gray'],current['gray'])
                da,edge,hsv=_comparison(prev,current)
                comp=_motion_error(prev,current,H)
                current.update(H=H,fit=fit,score=.38*da+.38*comp+.095*edge+.145*hsv)
                current['local']=_local_regions(prev,current,H)
                if previous_commit is not None and prev.get('score',0)>.105 and current['score']>.105:
                    current['bridge']=_camera(previous_commit['gray'],current['gray'])
                chosen=pending.popleft()
                commit(previous_commit,chosen,current)
                previous_commit=chosen
            pending.append(current)
        if pending:
            commit(previous_commit,pending.popleft(),None)
        close_shot(end)
    if len(frames)!=end-start:
        raise ValueError('selected display count differs from FFprobe')
    write_json(t1/'shots.json',{'shots':shots,'events':events,'codecGops':codec_gops})
    write_json(t1/'mvs.index.json',{'format':'loom-mvs/1','dtype':MV_DTYPE.descr,'recordBytes':MV_DTYPE.itemsize,
                                    'chunks':chunks,'frames':mv_frames})
    return shots,frames


def read_mvs(pack, ordinal):
    t1=Path(pack)/'t1'; data=read_json(t1/'mvs.index.json')
    records=data['frames']; i=ordinal-records[0]['ordinal']
    if not 0<=i<len(records) or records[i]['ordinal']!=ordinal:
        raise ValueError('unindexed MV ordinal')
    row=records[i]
    if not row['available']:
        return None
    chunk=next(c for c in data['chunks'] if c['shot']==row['shot'])
    with (t1/'mvs.zstpack').open('rb') as fh:
        fh.seek(chunk['offset']); data=fh.read(chunk['length'])
    raw=zstd.ZstdDecompressor().decompress(data,max_output_size=max(1,chunk['rawLength']),allow_extra_data=False)
    if len(raw)!=chunk['rawLength'] or row['offset']+row['count']*MV_DTYPE.itemsize>len(raw):
        raise ValueError('invalid MV chunk extent')
    return np.frombuffer(raw,dtype=MV_DTYPE,count=row['count'],offset=row['offset']).copy()
