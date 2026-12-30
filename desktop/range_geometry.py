"""Frozen stereo models and independent triangulation. Coordinates in metres."""
from pathlib import Path
from datetime import datetime
import base64, json, time, urllib.request
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
import stereo

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'range-data'
ORIGINAL = json.loads((ROOT.parent/'config/reference-v1.json').read_text())
K1,D1,K2,D2,R,T = [np.array(ORIGINAL[k]) for k in 'K1 D1 K2 D2 R T'.split()]
BASE = .1035
SCALED = T * BASE / np.linalg.norm(T)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def fetch(last):
    req = urllib.request.Request('http://127.0.0.1:19188/frame',
                                 headers={'X-Pose':'1','X-Last':str(last)})
    with opener.open(req, timeout=4) as r:
        msg = json.load(r)
    f = msg['frame']
    if not f or f['seq']==last:
        raise ValueError(msg['status'] if not f else '等待新的双目帧')
    if [v['port'] for v in f['views']] != ORIGINAL['ports']:
        raise ValueError('USB 口顺序改变，请恢复 3-1.1 和 3-1.2.2')
    return f

def gray(view):
    im = cv.imdecode(np.frombuffer(base64.b64decode(view['jpeg']),np.uint8),0)
    if im is None or im.shape != (720,1280):
        raise ValueError('图像与原标定的 1280 × 720 不一致')
    return im

def background(views):
    # Suppress motion, people (including stationary people) and marker regions.
    ims = [gray(v) for v in views]
    mask = np.zeros_like(ims[0])
    # Bright display panels can change even without people in the frame.
    for contour in cv.findContours((ims[0]>232).astype('uint8'),cv.RETR_EXTERNAL,
                                   cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv.boundingRect(contour)
        if w>160 and h>100:
            cv.rectangle(mask,(x,y),(x+w,y+h),255,-1)
    for v,im in zip(views,ims):
        _,ids,markers,_ = stereo.detector.detectBoard(im)
        if ids is not None or len(markers)>=2:
            raise ValueError('请将标定板移出画面后重试')
        for m in markers:
            cv.fillConvexPoly(mask,np.int32(m[0]),255)
        for p in v['persons']:
            x,y,u,w = map(int,p['box'])
            cv.rectangle(mask,(x,y),(u,w),255,-1)
    blurred = [cv.GaussianBlur(im,(7,7),1.5) for im in ims]
    mask[np.ptp(blurred,axis=0)>22] = 255
    mask = cv.dilate(mask,np.ones((49,49),np.uint8))
    return cv.SIFT_create(nfeatures=4500,contrastThreshold=.018).detectAndCompute(
        np.median(ims,axis=0).astype(np.uint8),255-mask)

def correspond(frames):
    (a,p),(b,q) = [background([f['views'][i] for f in frames]) for i in (0,1)]
    if min(len(a),len(b))<60:
        raise ValueError('静态纹理不足，请补充带文字的物品')
    def match(x,y):
        return {m.queryIdx:m.trainIdx for m,n in cv.BFMatcher().knnMatch(x,y,k=2)
                if m.distance < .71*n.distance}
    lr,rl = match(p,q),match(q,p)
    points,seen = [],[set(),set()]
    for i,j in lr.items():
        if rl.get(j)!=i:
            continue
        pair=np.array([a[i].pt,b[j].pt])
        cells=[tuple(v) for v in (pair//8).astype(int)]
        if any(k in s for k,s in zip(cells,seen)):
            continue
        for k,s in zip(cells,seen):
            s.add(k)
        points.append(pair)
    if len(points)<60:
        raise ValueError(f'静态匹配只有 {len(points)} 对，请增加纹理')
    return np.array(points).transpose(1,0,2).copy()

def normalized(a,b,K1=K1,D1=D1,K2=K2,D2=D2):
    return [cv.undistortPoints(np.ascontiguousarray(p,dtype=float),k,d).reshape(-1,2)
            for p,k,d in ((a,K1,D1),(b,K2,D2))]

def triangulate(a,b,r,t):
    h = cv.triangulatePoints(np.eye(3,4),np.column_stack((r,t)),a.T,b.T)
    with np.errstate(divide='ignore',invalid='ignore'):
        return (h[:3]/h[3]).T

def residual(a,b,r,t,K2=K2):
    # Signed point-to-epipolar-line distance in undistorted camera B pixels.
    lines = np.cross(t.ravel(),np.c_[a,np.ones(len(a))] @ r.T)
    norm = np.linalg.norm(lines[:,:2] / [K2[0,0],K2[1,1]],axis=1)
    return (lines*np.c_[b,np.ones(len(b))]).sum(1)/np.maximum(norm,1e-12)

def optimize(a,b,R=R,T=T,BASE=BASE,K2=K2):
    def decode(w):
        t=np.r_[1.,w[3:]]
        return cv.Rodrigues(w[:3])[0]@R, (BASE*t/np.linalg.norm(t)).reshape(3,1)
    res=least_squares(lambda w:residual(a,b,*decode(w),K2),
                      np.r_[np.zeros(3),T.ravel()[1:]/T[0,0]],loss='soft_l1',
                      f_scale=.6,max_nfev=250)
    if not res.success:
        raise ValueError('外参优化未收敛')
    return decode(res.x)

def estimate(x,y,intrinsics=(K1,D1,K2,D2),rotation=R,translation=T,baseline=BASE):
    # Divide before MAGSAC. Validation points never select inliers or models.
    a,b=normalized(x,y,*intrinsics)
    Kb=intrinsics[2]
    rng=np.random.default_rng(4286)
    train=rng.permutation(len(a))<int(.7*len(a))
    aa,bb=a[train],b[train]
    _,mask=cv.findFundamentalMat(aa*750,bb*750,cv.USAC_MAGSAC,1.5,.999,10000)
    if mask is None or mask.sum()<36:
        raise ValueError('MAGSAC 内点不足')
    keep=mask.ravel().astype(bool)
    aa,bb=aa[keep],bb[keep]
    r,t=optimize(aa,bb,rotation,translation,baseline,Kb)
    va,vb=a[~train],b[~train]
    def check(rr,tt):
        e=np.abs(residual(va,vb,rr,tt,Kb))
        z=triangulate(va,vb,rr,tt)[:,2]
        return dict(med=float(np.median(e)),p90=float(np.percentile(e,90)),
                    positive=float((z>0).mean()))
    val=[check(r0,t0) for r0,t0 in [(rotation,translation),(rotation,translation*baseline/np.linalg.norm(translation)),(r,t)]]
    # Check sensitivity of rotation to subsampling, without using validation points.
    spread=[]
    for i in range(10):
        sub=rng.choice(len(aa),int(.8*len(aa)),replace=False)
        ri,ti=optimize(aa[sub],bb[sub],rotation,translation,baseline,Kb)
        spread.append(np.degrees(np.linalg.norm(cv.Rodrigues(ri@r.T)[0])))
    return dict(R=r.tolist(),T=t.tolist(),matches=len(x),inliers=len(aa),test=len(va),
                spread=float(np.percentile(spread,90)),validation=val,
                xy=[x.tolist(),y.tolist()],training=train.tolist(),inlierMask=keep.tolist())

def freeze():
    frames=[]
    deadline=time.monotonic()+18
    while len(frames)<8:
        try:
            f=fetch(frames[-1]['seq'] if frames else 0)
        except ValueError:
            if time.monotonic()>deadline: raise
            continue
        frames.append(f)
        time.sleep(.14)
    result=estimate(*correspond(frames))
    result.update(original=ORIGINAL,seq=[f['seq'] for f in frames])
    print({k:v for k,v in result.items() if k not in ('xy','training','inlierMask','original','prior')})
    v=result['validation'][2]
    if v['positive']<.80 or v['med']>2 or result['spread']>.5:
        raise ValueError('背景约束不稳定，增加近处和远处纹理后重新估计')
    name=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    folder=DATA/name
    folder.mkdir(parents=True)
    with (folder/'frozen.json').open('x',encoding='utf8') as file:
        json.dump(result,file,allow_nan=False)
    print(name)
    return name

if __name__=='__main__':
    freeze()
