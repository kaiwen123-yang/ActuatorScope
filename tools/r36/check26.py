"""Offline E26 tests. --receipts reads the corresponding private development artifacts."""
from common import *
import unittest,sys
import torch as t
import engine26 as e, sense26 as s, jointnet as n, validate26 as v, interval26 as u
import control26 as p, score26 as r, replica26 as f, dual26 as h, hold26 as hh
import reserve26 as j, drop26 as exit_model, tether26 as w

class Tests(unittest.TestCase):
    def test_engine(self):
        self.assertLess(max(e.verify_engine()),1e-7)

    def test_steady_state_and_line(self):
        mass,q,axis,d,_,_=s.parent(368000,2)
        sim=e.Simulator(mass,q)
        wire=np.r_[axis,w.KSPRING,w.DAMPING]
        y=sim.run(d,np.tile(q,(200,1)),wire=wire)
        self.assertLess(float(abs(y[:,45]).max()),1e-9)
        cmd=w.schedule(sim,q,axis,14.)[0]
        trace=sim.run(d,cmd,wire=wire)
        offset=(sim.nominal.tip0-trace[:,42:45])@axis
        self.assertTrue((trace[:,45]>=0).all())
        self.assertTrue((trace[offset<=-1.e-12,45]==0.).all())
        # Independent end-effector velocity and measured force consistency.
        for tick in (100,700,1400,3000,3750):
            row=trace[tick]
            J=s.a.terms(sim.model,sim.data,row[12:18],row[18:24])[3]
            stretch_rate=-axis@J@row[18:24]
            prediction=max(0,w.KSPRING*offset[tick]+w.DAMPING*stretch_rate) if offset[tick]>0 else 0.
            self.assertAlmostEqual(float(row[45]),float(prediction),places=9)
        self.assertGreater(trace[1600,45],1)
        self.assertTrue((sim.run(d,cmd,wire=wire,release=3100)[3100:,45]==0).all())

    def test_minimum_and_failure(self):
        mass,q,axis,d,_,_=s.parent(368000,3)
        sim=e.Simulator(mass,q)
        cmd=w.schedule(sim,q,axis,10.)[0]
        y=sim.run(d,cmd,wire=np.r_[axis,w.KSPRING,w.DAMPING])
        out=w.evaluate(sim,y,axis)
        self.assertAlmostEqual(out[0],np.convolve(y[w.HOLD,45],np.ones(20)/20,"valid").min(),places=9)
        y[1600:1620,45]=0.
        self.assertFalse(w.feasible(w.evaluate(sim,y,axis)))
        for i,x in ((4,1.01),(5,1.01),(6,.79),(7,66),(8,26),(9,.56),(10,1),(11,.01),(12,11),(13,3.6),(14,.51)):
            o=np.zeros(17);o[0]=10.
            self.assertTrue(w.feasible(o))
            o[i]=x
            self.assertFalse(w.feasible(o))

    def test_readout(self):
        rng=np.random.default_rng(268)
        J=t.tensor(rng.normal(size=(3,288,12)))
        e0=t.tensor(rng.normal(size=(3,288)))
        a=t.tensor(rng.uniform(.2,1.4,size=(3,288)),requires_grad=True)
        x=n.fit_step(J,e0,a)
        for i in range(3):
            A=J[i].numpy().T*a[i].detach().numpy()
            z=np.linalg.solve(A@J[i].numpy()+np.eye(12)*.6,A@e0[i].numpy())
            np.testing.assert_allclose(z,x[i].detach().numpy(),atol=1.e-10)
        self.assertTrue(t.autograd.gradcheck(lambda y:n.fit_step(J,e0,y),(a,),fast_mode=True))
        self.assertEqual(sum(z.numel() for z in n.Net("plain").parameters()),sum(z.numel() for z in n.Net("B").parameters()))

    def test_sensor_boundary(self):
        row=s.one(368000,0)
        a={k:np.stack([v,v]) for k,v in row.items()}
        past=n.observations(n.select(a,"clean"),"clean","cpu")
        for k in ("truth","raw","stale"):a[k][:]=np.nan
        again=n.observations(n.select(a,"clean"),"clean","cpu")
        for y,z in zip(past,again):t.testing.assert_close(y,z,atol=0,rtol=0)
        self.assertFalse("truth" in n.select(a,"clean"))
        self.assertGreater(np.max(abs(row["jac"][:,:,0,3])),0.)

    def test_calibration_disjoint(self):
        a=np.ones((3,1024,12))
        a[:,512:950,0]=7
        np.testing.assert_allclose(u.joint_radius(a),7.)
        b=a.copy();b[:,1001:,:]=1e12
        np.testing.assert_allclose(u.joint_radius(b),7.)

    def test_menus(self):
        self.assertEqual(len(w.TEAM),len(w.LINE))
        self.assertEqual(len(w.TEAM)*len(w.LEVELS),54)
        y=np.zeros((81,17))
        self.assertEqual(j.select(y,w.TEAM,lambda k:y[k],True),-1)
        y[:3,0]=[10,12,14]
        def alt(k):
            z=y[k].copy();z[13]=3.2 if k==2 else 2.
            return z
        self.assertEqual(j.select(y,w.TEAM,alt,False),2)
        self.assertEqual(j.select(y,w.TEAM,alt,True),1)
        y[1,8]=24
        self.assertEqual(j.select(y,w.TEAM,alt,True),0)

    def test_drop_trigger(self):
        mass,q,axis,d,_,_=s.parent(368000,5)
        sim=e.Simulator(mass,q);cmd=w.schedule(sim,q,axis,18.)[0]
        packets=np.array([[12.,*q,*np.zeros(6)],[11.9,*q,*np.zeros(6)]])
        np.testing.assert_array_equal(exit_model.response(sim,cmd,packets,5),cmd)
        packets[1,0]=0
        u0=exit_model.response(sim,cmd,packets,5)
        np.testing.assert_array_equal(u0[:3105],cmd[:3105])
        self.assertTrue(np.any(u0[3105:]!=cmd[3105:]))

def receipts():
    keys="a b d e f g h i j u time step geom".split()
    for tag in keys:
        z=OUT/f"e26{tag}.json"
        obj=json.loads(z.read_text())
        check(obj["scope"]=="development_only" and not obj["hardware"] and not obj["sealed"],"scope")
        check(sha(z)==sha(TOP/"experiments/r36"/z.name),"public digest "+tag)
    for seed in SEEDS:
        for mode in n.MODES:n.model(mode,seed,"cpu")
    for view in p.ROOTS:
        rows=r.read_all(view)
        z=np.load(p.ROOT/f"scores_{view}_0.02.npz")
        for m,menu in p.MENUS.items():
            for label in ("B","plain","gn3","random"):
                key=m+"_"+label
                for i,a in enumerate(rows):
                    for k,seed in enumerate(SEEDS):
                        np.testing.assert_allclose(r.row(a,menu,label,seed,.02),z[key][k,i],atol=1e-8)
    for root,ver,src in ((h.ROOT,h.sig(),"est.npz"),(j.ROOT,j.sig(),"input.npz")):
        code=np.array([*ver,sha(root/src)])
        for i in range(96):
            with np.load(root/f"{i:03d}.npz") as a:check(np.array_equal(a["sig"],code),"control")
    for i in range(96):
        with np.load(j.ROOT/f"{i:03d}.npz") as a:
            for name in (k for k in a.files if k.startswith("pred_")):
                tag=name[5:]
                for z in (0,1):
                    ix=a["selected_"+tag][:,z]>=0
                    check(j.allowed(a[name][ix,z],bool(z)).all(),"invalid selected plan")
    print("13 summaries; 15 weights; 6912 primary re-selections; 192 paired control shards verified")
if __name__=="__main__":
    t.set_num_threads(1)
    verify()
    if "--receipts" in sys.argv:
        receipts();sys.argv.remove("--receipts")
    unittest.main(verbosity=2)
