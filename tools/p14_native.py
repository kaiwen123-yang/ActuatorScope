"""Portable native P14 scoring for already identified GN4 candidates."""
import ctypes as ct
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from p14_data import (SOURCE,WORK,ROOT,OUT,WIDTH,TICKS,compile_module,engine,read,
                      pack,context,encode,fam,now,record)
from p13_data import SelectedPlant

HEAD=SOURCE.with_name("p14_head.cpp")
KINDS=("fork","plain","gru","shift","uniform","static","no_tail","fixed")
MARGIN=.03


def module():
    lib=compile_module(HEAD)
    P,I,F=ct.c_void_p,ct.c_int,ct.c_float
    lib.p14_select.argtypes=[P,I,P,F,P]
    lib.p14_select.restype=I
    lib.p14_batch.argtypes=[I,I,P,P,P,F,P,P]
    lib.p14_batch.restype=None
    return lib


class Native:
    def __init__(self,lib,kind,seed=5101,folder=None):
        self.lib=lib
        self.index=KINDS.index(kind)
        self.kind=kind
        self.folder=(folder or WORK/"models")/f"{kind}_{seed}"
        meta=json.loads((self.folder/"train.done").read_text())
        assert meta["exit"]==0 and meta["config"]["kind"]==kind and meta["config"]["seed"]==seed
        for p,sha in meta["sha"].items():
            assert fam.digest(self.folder/p)==sha
        layout=json.loads((self.folder/"layout.json").read_text())
        self.w=np.fromfile(self.folder/"weights.bin",dtype="<f4")
        expected={"gru":(2432,3545),"static":(944,2057)}.get(kind,(3024,4137))
        assert (layout["key.weight"][0],len(self.w))==expected
        assert layout["score.bias"][0]==len(self.w)-1
        self.pointer=self.w.ctypes.data
        self.output=np.zeros(7,np.float32)
        self.out=self.output.ctypes.data
        self.sha=meta["sha"]["weights.bin"]

    def live(self,model,margin=MARGIN):
        if not model.ready or not model.ptr or model.signed or model.modes!=4:
            raise ValueError("requires updated four-world nominal observer")
        pair=self.lib.p14_select(model.ptr,self.index,self.pointer,margin,self.out)
        assert 0<=pair<49
        return pair

    def score(self,features,bill,margin=MARGIN):
        x=np.ascontiguousarray(features,np.float32).reshape(-1,WIDTH)
        b=np.ascontiguousarray(bill,np.float64).reshape(-1,7)
        assert len(x)==len(b)
        q=np.empty(b.shape,dtype=np.float32)
        act=np.empty(len(x),np.int32)
        self.lib.p14_batch(len(x),self.index,self.pointer,x.ctypes.data,b.ctypes.data,
                           margin,q.ctypes.data,act.ctypes.data)
        assert np.isfinite(q).all() and act.min()>=0 and act.max()<7
        return act.reshape(bill.shape[:-1]),q.reshape(bill.shape)


def verify(lib,folder=None):
    import torch
    from fork.p14_model import ActionFork,choose
    torch.set_num_threads(1)
    rng=np.random.default_rng(14121601)
    d=read("hm")
    ids=rng.choice(1024*12,1024,replace=False)
    x=d["features"].reshape(-1,WIDTH)[ids]
    b=d["bill"].reshape(-1,7)[ids]
    rows=[]
    for kind in KINDS:
        for seed in (5101,5102,5103):
            if folder and not (folder/f"{kind}_{seed}"/"train.done").is_file():
                continue
            native=Native(lib,kind,seed,folder)
            model=ActionFork(kind)
            trained=torch.load(native.folder/"last.pt",map_location="cpu",weights_only=True)
            assert trained["step"]==2048
            model.load_state_dict(trained["model"])
            with torch.inference_mode():
                price=torch.from_numpy(b).float()
                out=model(torch.from_numpy(x),price)
                pt=choose(out,price).numpy()
            act,s=native.score(x,b)
            gap=np.max(abs(out.numpy()-s))
            assert gap<1.e-4, (kind,seed,gap)
            old=b.argmin(1)
            ii=np.arange(len(old))
            raw=np.where(s[ii,old]-s.min(1)>MARGIN,s.argmin(1),old)
            ref=out.numpy()
            stable=np.where(ref<=ref.min(1,keepdims=True)+np.float32(1.e-4),b,np.inf).argmin(1)
            pt64=np.where(ref[ii,old]-ref.min(1)>MARGIN,ref.argmin(1),old)
            aligned=np.where(ref[ii,old]-ref.min(1)>MARGIN,stable,old)
            rows.append(dict(kind=kind,seed=seed,n=len(x),error=float(gap),
                         raw_id_diff=int((raw!=pt).sum()),fp64_id_diff=int((raw!=pt64).sum()),
                         stable_id_diff=int((aligned!=act).sum()),changed_by_tie=int((act!=raw).sum()),
                         weights=native.sha,parameters=len(native.w)))
            print(kind,seed,"max error",gap,"id changes raw, aligned",int((raw!=pt).sum()),
                  int((aligned!=act).sum()),flush=True)
    return rows


def live_test(lib,folder=None):
    e=engine()
    raw,orders=pack("hm",0,4)
    expected=read("hm")
    names=["fork","plain","gru"]
    nets=[Native(lib,k,folder=folder) for k in names]
    times=[]
    for i in range(32):
        rx,last=raw["rx"][i,200:],0
        obj=SelectedPlant(raw,i)
        with context(e,raw,i,orders[i]) as m:
            for k,t in enumerate(TICKS):
                m.prepare(t,last)
                last=m.update(rx)
                x,b,p=encode(m)
                np.testing.assert_array_equal(x,expected["features"][i,k])
                np.testing.assert_array_equal(b,expected["bill"][i,k])
                assert (last==expected["action"][i,k])
                f=m.features()
                direct=(f["weight"]@f["raw_cost"]).reshape(7,7)
                np.testing.assert_allclose(direct.min(1),b,atol=1.e-9,rtol=1.e-9)
                # Direct derivative of the expected pairwise gap under a
                # log-likelihood tilt toward each 10 ms block.
                valid=f["rx"][:,4]==0
                err=(np.sqrt(1.+f["innovation"]**2/9.)-1).sum(-1)
                loss=err.reshape(4,12,10).sum(-1)/(2*valid.reshape(12,10).sum(1).clip(1))
                g=f["raw_cost"][:,p]-f["raw_cost"][:,[p[last]]]
                def tilting(eta):
                    weights=np.exp(-eta*loss)*f["weight"][:,None]
                    return g.T@(weights/weights.sum(0))
                numerical=(tilting(1.e-6)-tilting(-1.e-6))/(2.e-6)
                np.testing.assert_allclose(.25*np.arcsinh(numerical),x[456:].reshape(7,12),rtol=2.e-5,atol=2.e-6)
                r=[]
                for net in nets:
                    start=perf_counter_ns()
                    act=net.live(m)
                    r.append(perf_counter_ns()-start)
                    compare,s=net.score(x,b)
                    assert act==p[int(compare)]
                    np.testing.assert_array_equal(s,net.output)
                times.append(r)
                rx,_=obj.step(last)
    print("live checks",len(times),"readout including features median and p99 us",
          np.quantile(times,[.5,.99],axis=0)/1000,flush=True)
    return np.asarray(times)


if __name__=="__main__":
    lib=module()
    rows=verify(lib)
    times=live_test(lib)
    record(WORK/"native_v2.json",dict(rows=rows,live_steps=len(times),
                  summary_us=np.quantile(times,[.5,.99],axis=0).tolist(),exit=0))
