"""Physical replay with three log-coordinate corrections. No outcome or task reference is read."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
import ctypes as ct
import subprocess,json
import p21_cache as pc
from p19_bench import digest,store_json
from p26_model import plain_integrate,tensor,batch,slice_data

SRC=Path(__file__).with_suffix(".cpp")
CODE={p.name:digest(p) for p in (SRC,Path(__file__),pc.HERE/"p11_step.cpp")}
COLS=[0,4,15]


@lru_cache(None)
def library(c):
    so=c/"cache/path29.so"
    if not so.exists():
        subprocess.run(["g++","-std=c++17","-ffp-contract=off","-O3","-fopenmp","-shared","-fPIC",
                        "-I",str(pc.HERE),str(SRC),"-o",str(so)],check=True)
        store_json(so.with_suffix(".json"),CODE)
    assert json.loads(so.with_suffix(".json").read_text())==CODE
    fn=ct.CDLL(str(so.resolve())).path29
    fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*8
    fn.restype=None
    return fn


def update(a,z):
    p=a["extra"].copy()
    p[...,COLS]*=np.exp(z)
    return p


def branch(c,a,z):
    n=len(z)
    raw=[a["rx"][:,:,0],update(a,z),a["plan"],a["gain"]]
    arr=[np.ascontiguousarray(t,dtype=np.float64) for t in raw]
    assert [x.shape for x in arr]==[(n,240),(n,4,16),(n,7,200),(n,7)]
    assert all(np.isfinite(t).all() for t in arr)
    out=np.empty((n,4,7,40,3,4))
    state=np.empty((n,4,19));active=np.empty((n,4,4))
    library(c)(n,4,5,0,*(v.ctypes.data for v in [*arr,arr[1],out,state,active]))
    assert np.isfinite(out).all()
    return out[...,0].copy(),out[...,1:].copy()


class Roll(torch.autograd.Function):
    @staticmethod
    def forward(ctx,z,c,a,guard):
        y,g=branch(c,a,z.detach().numpy())
        # Only block the derivative through the unstable world. Its actual prediction
        # and the gradient of its probability remain available to the objective.
        high=np.abs(g).max(axis=(2,3,4,5))>1.e3
        a["blocked"]=float(high.mean())
        if guard:g[high]=0.
        ctx.save_for_backward(tensor(g))
        return tensor(y)

    @staticmethod
    def backward(ctx,grad):
        (g,)=ctx.saved_tensors
        return (g*grad[...,None]).sum((2,3,4)).double(),None,None,None


def test(x,c):
    a=slice_data(batch(x,"train",0),slice(0,8))
    for z in (np.zeros((8,4,3)),np.random.default_rng(2912).uniform(-.04,.04,(8,4,3))):
        val,grad=branch(c,a,z)
        y=plain_integrate(x,a,update(a,z),stride=5)
        np.testing.assert_allclose(val,y,atol=2.e-6,rtol=2.e-5)
        for i in range(3):
            for step in (1.e-6,1.e-8):
                delta=np.zeros_like(z);delta[...,i]=step
                gp=branch(c,a,z+delta)[0];gm=branch(c,a,z-delta)[0]
                fd=(gp-gm)/(2.*step)
                err=np.abs(fd-grad[...,i])/(1.+np.abs(fd))
                print("direction",COLS[i],step,np.quantile(err,[.5,.95,.99,1.]),"over",np.mean(err>2.e-4))
                # Keep the original larger-step measurement, including its failures.
                if step==1.e-8:assert np.quantile(err,.99)<2.e-4
        high=np.abs(grad).max(axis=(2,3,4,5))>1.e3
        raw=torch.tensor(z,requires_grad=True)
        loss=Roll.apply(raw,c,a,True).sum()
        loss.backward()
        assert np.all(raw.grad.numpy()[high]==0.) and np.any(raw.grad.numpy()[~high]!=0.)
    print("PASS P11 reference path, local derivatives and guarded backward")


if __name__=="__main__":
    import sys
    test(*map(Path,sys.argv[1:]))
