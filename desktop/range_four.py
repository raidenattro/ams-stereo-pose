"""Compare original and natural-feature refinements in an isolated experiment."""
from pathlib import Path
import time, threading, sys, json
import numpy as np
from http.server import ThreadingHTTPServer
from calib_fit import params,ORIG
from calib_capture import Store,read,write,V2
from stereo import active_intrinsics, WH
import range_geometry as geo
import range_lab as lab

ROOT=V2/'distance'

def candidates(x,y,rig,version):
    names=['V1 原始','V1 + SIFT','V2 原始','V2 + SIFT']
    versions=[]; diagnostics=[]; validation=[]
    for cal in (ORIG,rig):
        k,d,l,e,r,t=params(cal)
        baseline=float(np.linalg.norm(t))
        fit=geo.estimate(x,y,(k,d,l,e),r,t,baseline)
        val=fit.pop('validation')
        validation.extend([val[0],val[2]])
        diagnostics.append(fit)
        if val[2]['positive']<.8 or val[2]['med']>2 or fit['spread']>.5:
            raise ValueError('背景纹理或约束不足，请增加近远景静物')
        versions.extend([cal,dict(cal,R=fit['R'],T=fit['T'],mm=baseline*1e3)])
    assert diagnostics[0]['training']==diagnostics[1]['training']
    info=dict(names=names,version=version,validation=validation,matches=len(x),
              test=fit['test'],inliers=[v['inliers'] for v in diagnostics],
              spread=[v['spread'] for v in diagnostics])
    return dict(info=info,original=ORIG,names=names,versions=versions,diagnostics=diagnostics)

def selected_v2():
    profile=active_intrinsics(ORIG['ports'],WH)
    path=V2.parent/profile['source']
    rig=read(path)
    if profile['version']!='V2' or any(profile[k]!=rig[k] for k in ('ports','size','K1','D1','K2','D2')):
        raise ValueError('选定内参与 V2 实验原始数据不一致')
    if rig['sources']!=[r['id'] for r in Store().rows]:
        raise ValueError('当前采集清单与 V2 结果不符')
    return path,rig

def freeze():
    path,rig=selected_v2()
    frames=[]
    deadline=time.monotonic()+18
    while len(frames)<10:
        try:
            f=geo.fetch(frames[-1]['seq'] if frames else 0)
        except (ValueError,OSError):
            if time.monotonic()>deadline:raise
            continue
        if any(v['persons'] for v in f['views']):
            raise ValueError('检测到人体，请先移出拍摄范围')
        frames.append(f)
        time.sleep(.15)
    x,y=geo.correspond(frames)
    doc=candidates(x,y,rig,path.parent.name)
    doc.update(seq=[f['seq'] for f in frames],delta_ms=[f['delta'] for f in frames])
    folder=ROOT/lab.stamp()
    folder.mkdir(exist_ok=False,parents=True)
    write(folder/'frozen.json',doc)
    print(folder,doc['info'],flush=True)
    return folder

def serve(folder):
    lab.lab=lab.Lab(folder)
    with ThreadingHTTPServer(('127.0.0.1',19192),lab.Handler) as http:
        threading.Thread(target=lab.lab.run,daemon=True).start()
        print('http://127.0.0.1:19192/',folder.name,flush=True)
        http.serve_forever()

if __name__=='__main__':
    if sys.argv[1:]==['freeze']:freeze()
    elif sys.argv[1:]==['serve']:serve(sorted(ROOT.glob('*/frozen.json'))[-1].parent)
    else:print('python range_four.py freeze | serve')
