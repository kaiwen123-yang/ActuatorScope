"""Regression and optional signed-artifact checks for AS-R36B E20--25. No hardware calls."""
from common import *
import torch as t
import unittest,sys
import uncertain_data as ud, uncertain_fit as uf, uncertain_score as us
import amplitude as ac, onset as o, phase_check as pc, mechanics as m, plantdata as pd
import latemove as fb

class Envelope(unittest.TestCase):
    def test_internal_witness(self):
        b=t.tensor([[-.3,.3,0.]],dtype=t.double)
        c=b.clone();c[:,2]=.10
        h=t.tensor([[1.,-1.,0.]],dtype=t.double)
        for a in (-1.,0.,1.):
            t.testing.assert_close((b+a*h).abs().amax(),(c+a*h).abs().amax())
        self.assertTrue(ac.possible(b,c,h,b.new_tensor([-1]),b.new_tensor([1])).item())
        self.assertFalse(ac.possible(b,c,h,b.new_tensor([-.5]),b.new_tensor([.1])).item())

    def test_piecewise_reference(self):
        # Independent maximum over all intersections of baseline lines.
        rng=np.random.default_rng(367905)
        b,c,h=rng.normal(size=(3,96,8))
        x=ac.possible(*map(t.tensor,(b,c,h,-np.ones(96),np.ones(96)))).numpy()
        for k in range(len(x)):
            B=np.r_[b[k],-b[k]];H=np.r_[h[k],-h[k]]
            i,j=np.triu_indices(len(B),1)
            with np.errstate(divide="ignore",invalid="ignore"):
                a=(B[j]-B[i])/(H[i]-H[j])
            points=np.r_[-1.,a[(a>-1)&(a<1)],1.]
            f=lambda z:np.max(np.abs(z[k]+points[:,None]*h[k]),1)
            self.assertEqual(bool(x[k]),bool((f(c)-f(b)>ac.EPS).any()))

    def test_sample_times(self):
        p,d,h,u,_=pd.inputs("load",0,4)
        plan=t.tensor(ud.setup(u))
        t.testing.assert_close(plan[:,:,:4],plan[:,8:9,:4].expand(-1,17,-1))
        z,base,step=fb.paths(t.tensor(p),t.tensor(d),t.tensor(h),plan)
        measured=base[:,:4]
        feed=(measured/step.new_tensor([.0005,.01])).round()*step.new_tensor([.0005,.01])
        l,r,valid=o.strips(base[:,None].expand(-1,5,-1,-1),step[:,None].expand(-1,5,-1,-1),feed,False)
        self.assertTrue((valid&(l<=0)&(r>=0)).all().item())
        t.testing.assert_close(z[:,:,:16],z[:,8:9,:16].expand(-1,17,-1,-1))

    def test_step_order(self):
        # The response vector includes drive angle, the output does not. The force port is last.
        p,d,h,u,_=pd.inputs("load",2,4)
        plan=t.tensor(ud.setup(u))
        z,base,step=fb.paths(t.tensor(p),t.tensor(d),t.tensor(h),plan)
        response=o.force_paths(step,t.tensor([3,3,3,3]))
        ts=t.arange(1,81)
        raw=step[:,(ts-12).clamp_min(0)]-step[:,(ts-20).clamp_min(0)]
        np.testing.assert_allclose(response[:,1,:,2],raw[...,3])
        np.testing.assert_allclose(response[:,1,:,1],raw[...,1])
        self.assertGreater((response[:,1,:,2]-raw[...,2]).abs().max().item(),1.e-3)

    def test_criteria(self):
        n=100
        delta=np.ones((n,17,9))
        old=np.full(n,8)
        delta[:,8,:]=0
        delta[:,1,3:6]=[-1.,0.,0.]
        delta[:,2,3:6]=[-2.,0.,.01]
        pick,score,strict=us.rank(delta,old,False)
        np.testing.assert_array_equal(strict,np.ones(n))
        self.assertEqual(int((us.act(old,pick,score,.05,True)!=old).sum()),5)
        self.assertTrue((us.rank(delta,old,True)[2]==8).all())

    def test_geometry(self):
        import sixplant as a
        for mass in a.LOADS:
            q,F,d=a.sample(367101,0);r=a.Plant(mass,q,d)
            np.testing.assert_array_equal(r.model.dof_armature,np.zeros(6))
            self.assertGreater(np.linalg.eigvalsh(r.mass0).min(),0)
            np.testing.assert_allclose(r.rhs(r.initial,q,np.zeros(3))[0],0,atol=1e-8)
            x=r.initial.copy();x[1]+=np.linspace(-.1,.2,6)
            m0,bias,passive,jac,_=a.terms(r.model,r.data,q,x[3])
            dz,tau,_,_=r.rhs(x,q,F)
            np.testing.assert_allclose(m0@dz[3]+bias-passive,jac.T@F+tau,atol=1e-9)
            np.testing.assert_allclose(a.JROT*dz[1]+a.BA*x[1]-a.KT*x[4],-tau,atol=1e-9)
            self.assertTrue((r.d>0).all())

    def test_delayed_joint(self):
        import sixplant as a
        q,F,d=a.sample(367101,1);p=a.Plant(.3,q,d)
        cmd=np.tile(q,(50,1));cmd[10:,2]+=.01
        states=p.trajectory(cmd,np.zeros((50,3)))[0]
        np.testing.assert_allclose(states[:13,:5],np.broadcast_to(p.initial,states[:13,:5].shape),atol=1.e-9)
        self.assertGreater(abs(states[13:,2,4]-q[4]).max(),1.e-6)

    def test_joint_filters(self):
        import armguard,allocation
        y=np.zeros((2,3,27))
        y[:,:,0]=[3.,2.,2.5];y[:,1,10]=.001
        self.assertEqual(armguard.choose(y),[1,1,2])
        np.testing.assert_array_equal(allocation.selection(y),[0,2,2,1,1,1])
        y[1,1,0]=4.
        self.assertEqual(armguard.choose(y),[2,2,2])

def audit():
    import allocation as x
    names=["e20data","e20a","e20b","e20c","e20d","e20e","e20audit","e20f",
           "e21","e22","e23","e24","e25","e25v","e25r"]
    for k in names:
        file=OUT/(k+".json")
        a=json.loads(file.read_text())
        check(not a["hardware"] and not a["sealed"] and a["scope"]=="development_only",k)
        check(sha(TOP/"experiments/r36"/file.name)==sha(file),"published "+k)
    # Evaluate row-by-row decisions against signed predictions from both independent roots.
    for root in [x.ROOT,RUN/"er/six/rep106"]:
        for i in range(x.N):
            with np.load(root/f"{i:03d}.npz") as file:
                check(np.array_equal(file["sig"],x.sig()),"allocation")
                for y,choice in zip(file["pred"],file["picks"]):
                    np.testing.assert_array_equal(x.selection(y),choice)
    # Every observed E20E witness must be rejected, irrespective of coverage.
    for z in json.loads((OUT/"e20audit.json").read_text())["rows"]:
        check(z["old"]==z["after_veto"] and z["old"]!=z["picked"],"witness")
    for k in ("phase_v2","rep009"):
        path=ud.ROOT/"onset"/k if k=="phase_v2" else ud.ROOT/k
        for s in SEEDS:
            for j in range(pc.N//pd.BLOCK):
                with np.load(path/f"picks_{s}_{j}.npz") as a:
                    for label in ("wide","coarse"):
                        ids=a[label]
                        check(np.all((ids[:,5]==ids[:,0])|(ids[:,5]==ids[:,2])),"veto changes action")
    print("15 current summaries, 512 arm selections, 384 phase decision arrays and all E20E witnesses checked")

if __name__=="__main__":
    t.set_num_threads(1);verify()
    if "--receipts" in sys.argv:
        audit();sys.argv.remove("--receipts")
    unittest.main(verbosity=2)
