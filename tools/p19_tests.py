"""Synthetic negative controls and regression checks; does not access a physical port."""
import unittest
import numpy as np
import p19_bench as b
import p19_reference as r
import p19_inputs as reader


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=b.batch("dev",0)
        cls.old=b.engine(b.DEFAULT)
        cls.new=r.build(b.DEFAULT,True)
        cls.data,cls.meta=reader.paths(b.DEFAULT,"dev",0)
        cls.pub=reader.verified(cls.data,cls.meta,"inputs")
        cls.labels=reader.verified(cls.data,cls.meta,"labels")

    def test_old_integrator_bitwise(self):
        # Remove all extensions and compare with the original unmodified P11 ABI.
        n=32
        d={k:v[:n].copy() for k,v in self.d.items()}
        d["external"].fill(0.)
        d["mech"][:]=[160.,.28,0.,0.]
        ref=b.simulate(self.old,d)
        def legacy(x,u,g):
            n,k,t=u.shape
            args=[np.ascontiguousarray(v,np.float64) for v in (x,d["params"],u,g)]
            tr,end,q=np.empty((n,k,t,9)),np.empty((n,k,19)),np.empty((n,k,t))
            self.old.rollout(n,t,k,1,*(v.ctypes.data for v in [*args,tr,end,q]))
            return tr,end,q
        _,cut,_=legacy(b.initial(d["u"]),d["u"][:,None],np.zeros((n,1)))
        tr,terminal,q=legacy(cut[:,0],d["plan"],d["gain"])
        np.testing.assert_array_equal(cut[:,0],ref["cut"])
        np.testing.assert_array_equal(q,ref["y"][...,4])
        np.testing.assert_array_equal(terminal,ref["terminal"])
        np.testing.assert_array_equal(tr[...,[0,2,1,8]],np.concatenate(
            [ref["y"][...,:3],np.concatenate([np.broadcast_to(cut[:,:,3,None],(n,7,1)),
                                              ref["y"][:,:,:-1,5]],axis=2)[...,None]],axis=-1))

    def test_future_does_not_change_history(self):
        d={k:v[:8].copy() for k,v in self.d.items()}
        initial=b.simulate(self.new,d,64)
        d["plan"][:,:,102:]+=.14
        d["external"][:,240+102:]+=.22
        other=b.simulate(self.new,d,64)
        for key in ("h","cut"):
            np.testing.assert_array_equal(initial[key],other[key])
        np.testing.assert_array_equal(initial["y"][:,:,:102],other["y"][:,:,:102])
        self.assertFalse(np.array_equal(initial["y"],other["y"]))

    def test_separate_current_and_load(self):
        d={k:v[:1].copy() for k,v in self.d.items()}
        d["u"].fill(0.)
        d["plan"].fill(0.)
        d["external"].fill(0.)
        zero=b.simulate(self.new,d,64)
        self.assertTrue((zero["y"]==0).all())
        d["external"][:,240:]=.15
        sample=b.simulate(self.new,d,64)
        self.assertLess(sample["y"][0,0,0,5],0)
        self.assertEqual(sample["y"][0,0,0,2],0)
        self.assertGreater(abs(sample["y"][0,0,1,3]),0)

    def test_branch_permutation(self):
        d={k:v[:8].copy() for k,v in self.d.items()}
        d["plan"]=d["plan"][:,::-1]
        d["gain"]=d["gain"][:,::-1]
        replay=b.simulate(self.new,d,64)
        np.testing.assert_array_equal(replay["y"][:,::-1],self.labels["y"][:8])

    def test_reject_unavailable_content(self):
        for field in ("counts","fresh","age"):
            x=dict(self.pub)
            x[field]=x[field].copy()
            x[field][0,0,0]=1
            with self.assertRaises(ValueError):
                reader.visible(x,"rotor")

    def test_clock_monotone(self):
        x=dict(self.pub)
        x["age"]=x["age"].copy()
        x["fresh"]=x["fresh"].copy()
        x["fresh"][0,1,4:6]=1
        x["age"][0,1,4:6]=[1,3]
        with self.assertRaisesRegex(ValueError,"duplicate"):
            reader.visible(x,"clock")

    def test_label_firewall(self):
        with self.assertRaises(ValueError):
            reader.visible(dict(self.pub,truth=self.labels["y"]),"rotor")
        x,key=reader.inputs(b.DEFAULT,"dev",0)
        self.assertEqual(set(x),{"rx","plan","gain","ref","feedback_step"})
        with self.assertRaises(ValueError):
            reader.targets(b.DEFAULT,"dev",0,key[::-1])
        with self.assertRaises(ValueError):
            reader.targets(b.DEFAULT,"train",0,key)

    def test_clock_cut(self):
        x=dict(self.pub)
        x["counts"]=x["counts"].copy()
        x["counts"][:,0,180:]+=x["fresh"][:,0,180:,None].astype(np.int16)
        before=reader.visible(self.pub,"rotor")["rx"]
        after=reader.visible(x,"rotor")["rx"]
        np.testing.assert_array_equal(before[:,:180],after[:,:180])
        self.assertFalse(np.array_equal(before,after))

    def test_file_corruption(self):
        with self.assertRaisesRegex(ValueError,"digest"):
            reader.verified(self.data,dict(self.meta,inputs="0"*64),"inputs")

    def test_reserved_firmware_and_lag(self):
        for col,value in [(7,0),(7,5),(7,np.nan),(7,2.5),(8,9),(4,0),(15,0)]:
            d={k:v[:1].copy() for k,v in self.d.items()}
            d["params"][:,col]=value
            with self.assertRaises(ValueError):
                b.simulate(self.new,d,64)
        d["params"][0,[8,9,15]]=[2,1,1.]
        with self.assertRaisesRegex(ValueError,"reserved"):
            b.simulate(self.new,d,64)


if __name__=="__main__":
    unittest.main(verbosity=2)
