import unittest
import cv2 as cv
import numpy as np
import stereo as s


class TestRig(unittest.TestCase):
    def test_3d(self):
        rng=np.random.default_rng(25)
        A=np.array([[840.,0,626],[0,850,358],[0,0,1]])
        B=np.array([[825.,0,645],[0,835,349],[0,0,1]])
        R=cv.Rodrigues(np.array([.017,.03,.002]))[0]
        T=np.array([[.161],[.004],[.001]])
        def project(obj):
            return [cv.projectPoints(obj,r,t,k,None)[0].reshape(-1,2)
                 for r,t,k in [(np.zeros(3),np.zeros(3),A),(cv.Rodrigues(R)[0],T,B)]]
        sess=s.Session()
        sess.collect=True
        ports=['A','B']
        for n in range(100):
            rot=cv.Rodrigues(rng.uniform(-.51,.51,3))[0]
            z=rng.uniform(.62,1.15)
            obj=(s.world-[.126,.09,0])@rot.T+np.array([rng.uniform(-.42,.23)*z,rng.uniform(-.18,.18)*z,z])
            a,b=project(obj)
            if any(np.min(p)<5 or (p>np.array([1275,715])).any() for p in (a,b)):continue
            detections=[dict(enumerate((p+rng.normal(0,.08,p.shape)).tolist())) for p in (a,b)]
            sess.sample(detections,ports,n*600000)
            sess.sample(detections,ports,n*600000+300000)
            if len(sess.rows)==20:break
        self.assertEqual(len(sess.rows),20)
        sol=s.solve(sess.rows,ports)
        self.assertAlmostEqual(sol['mm'],161,delta=3)
        skeleton=rng.uniform([-.35,-.6,1.8],[.35,.6,2.4],(17,3))
        views=[dict(port=pn,persons=[dict(score=.9,points=np.c_[p,np.ones(17)].tolist())])
               for pn,p in zip(ports,project(skeleton))]
        xyz,_=s.reconstruct(sol,views)
        self.assertLess(np.median(np.linalg.norm(skeleton-np.array(xyz),axis=1)),.04)
        self.assertFalse(s.reconstruct(sol,views[::-1])[0])
        views[0]['persons'][0]['points'][0][2]=.03
        views[1]['persons'][0]['points'][1][1]+=55
        self.assertEqual(s.reconstruct(sol,views)[0][:2],[None,None])
        print('synthetic mm',sol['mm'],'P95 px',sol['p95'])

    def test_board(self):
        import base64
        board=s.board.generateImage((700,500))
        img=cv.copyMakeBorder(board,110,110,290,290,cv.BORDER_CONSTANT,value=255)
        enc=base64.b64encode(cv.imencode('.jpg',img)[1])
        self.assertEqual(len(s.detect(enc)),24)

if __name__=='__main__':
    unittest.main()
