"""Portable algebra tests and optional D57 checks of the signed experiment outputs."""
from common import *
import torch as t
import plantdata as pd, mechanics as m, pulses, latedata as d, latemove as fb
import fresh, release, reliability as gate, layers
from itertools import product
import unittest,sys

class Checks(unittest.TestCase):
    def test_coefficients(self):
        rng=np.random.default_rng(445)
        a=rng.normal(size=(4,32,10))
        credit=layers.split_gain(a)
        np.testing.assert_allclose(credit.sum(1),a[:,0]-a[:,31])
        self.assertEqual(credit.shape,(4,5,10))

    def test_gls(self):
        r=np.random.default_rng(785)
        j=t.from_numpy(r.normal(size=(8,24,2,2)))
        e=t.from_numpy(r.normal(size=(8,24,2)))
        w=t.from_numpy(r.uniform(.001,2,(8,24,2)))
        z=gate.solve(j,e,w).numpy()
        for n in range(8):
            J=j[n].numpy().reshape(-1,2);weights=w[n].numpy().ravel()
            expected=np.linalg.solve(J.T@(weights[:,None]*J)+np.eye(2)*4,J.T@(weights*e[n].numpy().ravel()))
            np.testing.assert_allclose(z[n],expected,atol=1.e-10)
        t.testing.assert_close(gate.solve(j,e,t.zeros_like(w)),t.zeros_like(gate.solve(j,e,w)))

    def test_prefix(self):
        args=pd.inputs("load",6,5)
        p,dr,hist,plan=[t.tensor(a) for a in args[:4]]
        z,c=m.branch(p,dr,hist,plan)
        other=plan.clone()
        other[:,1,8:]+=.17
        q,b=m.branch(p,dr,hist,other)
        t.testing.assert_close(c,b,rtol=0,atol=0)
        t.testing.assert_close(z[:,1,:32],q[:,1,:32],rtol=0,atol=0)
        t.testing.assert_close(z[:,[0,2]],q[:,[0,2]],rtol=0,atol=0)

    def test_pulse(self):
        p,dr,h,plan,ext=pd.inputs("load",8,7)
        base=m.branch(*map(t.tensor,(p,dr,h,plan)))[0]
        for case in ("expected","late","none"):
            dz=pulses.response(t.tensor(p),t.tensor(dr),case)
            for s in (-1,1):
                ref=pd.reference(p,dr,h,plan,ext+pulses.pulse(case)*s)[1]
                np.testing.assert_allclose((base+s*dz[:,None]).numpy(),ref,atol=1.e-8)

    def test_candidate_control(self):
        p,dr,h,plan,ext=pd.inputs("load",6,6)
        for cut in d.TIMES:
            future=d.plans(plan,cut)
            np.testing.assert_allclose(future[:,:,cut:cut+2]-future[:,:1,cut:cut+2],
                np.broadcast_to(np.array([0.,-.02,.02])[None,:,None],(6,3,2)))
            for i in list(range(cut))+list(range(cut+2,20)):
                np.testing.assert_array_equal(future[:,0,i],future[:,2,i])

    def test_relinearize(self):
        p,dr,hist,plan,ext=pd.inputs("load",4,4)
        obs=pd.reference(p,dr,hist,plan,ext)[0]
        p,hist,obs,x=map(t.tensor,(p,hist,obs,dr*.3))
        w=t.ones_like(obs)
        rel=release.estimate({"p":p,"hist":hist,"obs":obs},"obs",x,(x,w*.22),"release")[1]
        t.testing.assert_close(rel,fresh.iterate(p,hist,obs,x,w))
        z=release.estimate({"p":p,"hist":hist,"obs":obs},"obs",x,(x,w),"keep")[1]
        t.testing.assert_close(rel,z)

    def test_two_duration_rule(self):
        import duration
        baseline=t.tensor([[0,0]])
        # First realization has conflicting changes. Second benefits both but raises one peak.
        prices=t.tensor([[[[3.,1.,6.],[3.,5.,0.]],[[3.,2.,0.],[3.,2.,1.]]]])
        peaks=t.ones(1,2,2,3,2)
        peaks[0,1,1,2,0]+=1.
        choices=duration.select(prices,peaks,baseline)
        self.assertEqual(choices[0,0,3:].tolist(),[0,0])
        self.assertEqual(choices[0,1,3:].tolist(),[2,1])
        tied=duration.select(t.ones_like(prices),peaks,baseline+1)
        self.assertTrue(t.equal(tied[:,:,3],baseline+1))
        self.assertTrue(t.equal(tied[:,:,4],baseline+1))

    def test_no_force_is_stationary(self):
        p,dr,h,plan,ext=pd.inputs("load",3,6)
        plan=d.plans(plan,4)
        p,dr,h,u=map(t.tensor,(p,dr,h,plan))
        z,base,step=fb.paths(p,dr,h,u)
        obs=base[:,None,:4,:].repeat(1,2,1,1)
        import duration
        choices=duration.decide(z,base,step,u,obs)
        self.assertTrue(t.equal(choices,choices[:,:,:1].expand_as(choices)))

    def test_duration_sign_and_timing(self):
        import duration
        p,dr,h,plan,ext=pd.inputs("load",3,10)
        u=d.plans(plan,4)
        z,base,step=fb.paths(*map(t.tensor,(p,dr,h,u)))
        # Positive and negative trajectories are sign paired until the two durations diverge.
        sign=base.new_tensor([-1.,1.])
        obs=base[:,None,:4,:].repeat(1,2,1,1)
        obs[:,:,3]+=sign[None,:,None]*step[:,None,4,:2]*.19
        short,long=duration.scenarios(base,step,obs)
        t.testing.assert_close(short[:,:,:20],long[:,:,:20])
        t.testing.assert_close(short[:,0],-short[:,1],rtol=1.e-8,atol=1.e-8)
        self.assertGreater(float((short-long).abs().max()),1.e-4)

    def test_duration_grid_endpoints(self):
        import duration, duration_grid
        p,x,h,plan,ext=pd.inputs("load",4,12)
        plan=d.plans(plan,4)
        z,base,step=fb.paths(*map(t.tensor,(p,x,h,plan)))
        seen=base[:,None,:4,:].repeat(1,2,1,1)
        seen[:,:,3]+=step[:,None,4,:2]*base.new_tensor([-.19,.19])[None,:,None]
        short,long=duration.scenarios(base,step,seen)
        changes=list(duration_grid.grid(base,step,seen))
        self.assertEqual(len(changes),12)
        t.testing.assert_close(short,changes[1])
        t.testing.assert_close(long,changes[7])
        for change in changes:t.testing.assert_close(change[:,:,:16],short[:,:,:16])

def check_late():
    max_error=0.;checked=0
    sig=fb.signature()
    for j in (0,7,15,31):
        with np.load(d.ROOT/f"{j:03d}.npz") as a:
            check(np.array_equal(a["sig"],sig[1:]),"stored case")
            before=pd.SPLITS["load"]
            try:
                pd.SPLITS["load"]=(d.SEED,d.N)
                p,dr,hist,_,_=pd.inputs("load",j)
            finally:pd.SPLITS["load"]=before
            np.testing.assert_array_equal(a["p"],p)
            p,dr,h=map(t.tensor,(p,dr,hist))
            for deadline in d.TIMES:
                u=t.tensor(a[f"plan{deadline}"])
                z,base,step=fb.paths(p,dr,h,u)
                for case in d.CASES:
                    lo,hi,amp={"none":(0,0,0.),"short":(3,5,.19),"late":(7,14,.10),"expected":(3,11,.19)}[case]
                    tt=t.arange(1,81)
                    change=amp*(step[:,(tt-lo*4).clamp_min(0)]-step[:,(tt-hi*4).clamp_min(0)])
                    signs=p.new_tensor([-1.,1.])
                    sim=z[:,None]+change[:,None,None,:,[2,1,3]]*signs[None,:,None,None,None]
                    price=pulses.scenario_cost(sim,u)
                    gap=abs(price.numpy()-a[f"price{deadline}_{case}"]).max()
                    max_error=max(max_error,float(gap))
                    quantum=p.new_tensor([.0005,.01])
                    seen=base[:,None]+signs[None,:,None,None]*change[:,None,3::4,:2]
                    q=(seen[:,:,:deadline]/quantum).round()*quantum
                    np.testing.assert_allclose(q.numpy(),a[f"obs{deadline}_{case}"],atol=1.e-10)
                    checked+=len(p)*2
    check(max_error<1.e-7,"feedback response")
    print("teacher sign/condition/deadline instances",checked,"max cost error",max_error)

def receipts():
    for k in [*(f"e{i}" for i in range(1,19)),"e9robust"]:
        f=OUT/(k+".json")
        a=json.loads(f.read_text())
        check(not a["sealed"] and not a["hardware"] and a["scope"]=="development_only","permissions")
        check(sha(f)==sha(TOP/"experiments/r36"/f.name),k)
    print("21 matching reports")
    check_late()
    from pulse_audit import locate
    flags,limits=locate()
    report=json.loads((OUT/"e19audit.json").read_text())
    check(flags==[(v["seed"],v["parent"],int(v["sign"]>0),v["ms"]//10) for v in report["replays"]],"E19 flags")
    for key in limits:np.testing.assert_allclose(limits[key],report["by_seed"][key])
    print("E19 replays matched",len(flags))

if __name__=="__main__":
    t.set_num_threads(1)
    verify()
    if "--receipts" in sys.argv:
        receipts()
        sys.argv.remove("--receipts")
    unittest.main(verbosity=2)
