import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json,csv,io
import numpy as np
import cv2 as cv
import range_geometry as g
from range_measure import measure
from range_lab import Lab,summary,export

class RangeTests(unittest.TestCase):
    def test_far(self):
        import base64
        from range_measure import multiscale
        im=np.full((720,1280),220,np.uint8)
        im[300:400,570:710]=g.stereo.board.generateImage((140,100))
        enc=base64.b64encode(cv.imencode('.jpg',im)[1])
        pts=multiscale(enc)
        self.assertGreaterEqual(len(pts),18)
        for k,v in pts.items():
            ref=[569.5+(k%6+1)*20,299.5+(k//6+1)*20]
            self.assertLess(np.linalg.norm(np.subtract(v,ref)),1)

    def render(self,obj):
        return [cv.projectPoints(obj,r,t,k,d)[0].reshape(-1,2)
                for r,t,k,d in [(np.zeros(3),np.zeros(3),g.K1,g.D1),
                                (cv.Rodrigues(g.R)[0],g.SCALED,g.K2,g.D2)]]

    def test_metric(self):
        ids=np.delete(np.arange(24),[0,1,3,8,12])
        for depth in [.5,.8,1.,1.5,2.,2.5,3.,4.,5.]:
            for pitch in [.036,.046]:
                grid=np.c_[ids%6-2.5,ids//6-1.5,np.zeros(len(ids))]
                center=np.array([-.04,.06,depth])
                obj=(grid*pitch)@cv.Rodrigues(np.array([.12,-.15,.05]))[0].T+center
                xy=self.render(obj)
                m=measure(ids,*xy,g.R,g.SCALED)
                self.assertAlmostEqual(m['dist'],np.linalg.norm(center)*1000,3)
                self.assertAlmostEqual(m['edge'],pitch*1000,3)
                self.assertAlmostEqual(m['z'],depth*1000,3)
                self.assertLess(m['rms'],1e-3)
                self.assertLess(m['epi'],1e-3)
                self.assertGreater(m['disparity'],0)
                self.assertIsNone(measure(ids,*xy,g.R,-g.SCALED))

    def test_fit(self):
        rng=np.random.default_rng(1)
        obj=rng.uniform([-.32,-.2,.8],[.32,.2,4],size=(400,3))
        a,b=self.render(obj)
        b[::16]=np.roll(b[::16],1,0)
        fit=g.estimate(a,b)
        self.assertAlmostEqual(np.linalg.norm(fit['T']),.1035,7)
        self.assertLess(fit['validation'][2]['med'],.01)
        self.assertLess(np.linalg.norm(np.array(fit['R'])-g.R),.001)

    def test_batch(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            (root/'frozen.json').write_text(json.dumps(dict(g.ORIGINAL,original=g.ORIGINAL,
                inliers=5,matches=10,test=5,spread=0,validation=[])))
            lab=Lab(root)
            ids=np.arange(24)
            xy=self.render(np.c_[ids%6-2.5,ids//6-1.5,np.zeros(len(ids))]*.036+[0,0,1])
            m=measure(ids,*xy,g.R,g.SCALED)
            def feed(seq,ok=True):
                lab.accept(dict(seq=seq,delta=0,ids=ids.tolist() if ok else [],data=[m if ok else None]*3),[])
            feed(1)
            lab.start(990)
            lab.began-=2
            feed(2,False)
            for i in range(3,33):
                feed(i)
                feed(i)
            b=Lab(root).done[0]
            s=summary(b)
            self.assertEqual((s['paired'],s['total']),(30,31))
            self.assertAlmostEqual(s['results'][1]['mae'],10,3)
            b['tape']=None
            self.assertIsNone(summary(b)['results'][0]['mae'])
            for detail,n in [(True,94),(False,4)]:
                rows=list(csv.reader(io.StringIO(export([b],detail).decode('utf-8-sig'))))
                self.assertEqual(len(rows),n)
                self.assertTrue(all(len(r)==len(rows[0]) for r in rows))

if __name__=='__main__':unittest.main()
