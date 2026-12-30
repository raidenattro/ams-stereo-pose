import stereo,range_geometry as g,range_measure as m,numpy as np
import time,datetime,json,base64,shutil,sys
root=stereo.ROOT/'calibration'/'baseline-checks'/'20261229-152620-068971'
a=stereo.active_intrinsics(g.ORIGINAL['ports'],stereo.WH)
assert a==json.loads((root/'setup.json').read_text())['intrinsics']
c=json.loads((root/'candidate.json').read_text())
K=[np.array(a[k]) for k in ('K1','D1','K2','D2')]
R,T=[np.array(c[k]) for k in ('R','T')]
assert abs(np.linalg.norm(T)-.1025)<1e-8
out=root/(str(int(sys.argv[1]))+'cm-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
out.mkdir()
print(out,flush=True)
for name in ('setup.json','candidate.json'):shutil.copy2(root/name,out/name)
shutil.copy2(__file__,out/'capture.py')
seen=set();last=valid=0
end=time.monotonic()+50
while valid<30 and len(seen)<150 and time.monotonic()<end:
    try:f=g.fetch(last)
    except (ValueError,OSError) as e:
        print(e,flush=True);time.sleep(.12);continue
    last=f['seq']
    if last in seen: continue
    seen.add(last)
    folder=out/('%03d'%len(seen));folder.mkdir()
    pts=[]
    for nm,v in zip('AB',f['views']):
        (folder/(nm+'.jpg')).write_bytes(base64.b64decode(v['jpeg']))
        pts.append(stereo.detect(v['jpeg']))
    ids=np.array(sorted(pts[0].keys()&pts[1].keys()),int)
    xy=[np.array([p[i] for i in ids],float) for p in pts]
    result=m.measure(ids,*xy,R,T,*K) if len(ids)>=6 and abs(f['delta'])<=15 else None
    if result is not None: valid+=1
    data=dict(seq=last,received=datetime.datetime.now().astimezone().isoformat(),delta_ms=f['delta'],ports=[v['port'] for v in f['views']],points=pts,ids=ids.tolist(),measurement=result)
    (folder/'data.json').write_text(json.dumps(data,allow_nan=False))
    if len(seen)%5==0 or len(seen)==1 or valid==30: print(len(seen),valid,len(ids),result and [round(result[k],3) for k in ('dist','edge','vertical','rms')],flush=True)
    time.sleep(.13)
print('done',valid,len(seen))
