from pathlib import Path
import json, numpy as np,base64,cv2 as cv, stereo, range_measure as m,sys,shutil,hashlib
p=Path(sys.argv[1])
read=lambda f:json.loads(f.read_text(encoding="utf8"))
a=read(p/'setup.json')['intrinsics']
c=read(p/'candidate.json')
K=[np.array(a[k]) for k in ('K1','D1','K2','D2')]
R,T=[np.array(c[k]) for k in ('R','T')]
assert a==stereo.active_intrinsics(a['ports'],stereo.WH)
mode=sys.argv[2]
assert mode in ('small','enhanced')
cv.setNumThreads(1)
out=p/mode;out.mkdir(exist_ok=True)
if __name__=='__main__':
    for name in ('setup.json','candidate.json'):shutil.copy2(p/name,out/name)
    shutil.copy2(__file__,out/'replay.py')
def evaluate(file):
    data=read(file)
    folder=file.parent
    if (out/folder.name/'data.json').exists():
        return int(bool(read(out/folder.name/'data.json')['measurement']))
    jpgs=[base64.b64encode((folder/(nm+'.jpg')).read_bytes()) for nm in 'AB']
    assert data['ports']==a['ports']
    alt=[m.multiscale(j,small=mode=="small") for j in jpgs]
    ids=np.array(sorted(alt[0].keys()&alt[1].keys()),int)
    xy=[np.array([pts[i] for i in ids],float) for pts in alt]
    result=m.measure(ids,*xy,R,T,*K) if len(ids)>=6 and abs(data['delta_ms'])<=15 else None

    dst=out/folder.name;dst.mkdir(exist_ok=True)
    data.update(points=alt,ids=ids.tolist(),measurement=result)
    (dst/'data.json').write_text(json.dumps(data,allow_nan=False))
    return int(bool(result))

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    files=sorted(p.glob('[0-9]*/data.json'))
    with ProcessPoolExecutor(max_workers=6) as pool:
        n=0
        for i,ok in enumerate(pool.map(evaluate,files),1):
            n+=ok
            if i%20==0:print(mode,i,n,flush=True)
    print(mode,len(files),n,flush=True)
