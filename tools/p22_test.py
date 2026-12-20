"""Invariance and no-evidence checks on training data only."""
import torch
from pathlib import Path
import sys
from p22_fit import Conditional,KINDS,FEATURES
from p21_data import read


@torch.inference_mode()
def test(root):
    torch.manual_seed(22)
    torch.set_num_threads(1)
    x={k:torch.tensor(v[:8]).float() for k,v in read(root,"train",FEATURES).items()}
    for kind in KINDS:
        net=Conditional(kind).eval()
        y=net(x)
        for key in ("theta","weights","y"):
            assert torch.isfinite(y[key]).all()
        p=[3,0,1,2]
        swapped=net({k:(v[:,p] if k in ("world","weights","params") else v) for k,v in x.items()})
        torch.testing.assert_close(swapped["y"],y["y"],rtol=5e-5,atol=1e-5)
        torch.testing.assert_close(swapped["weights"],y["weights"][:,p],rtol=1e-5,atol=1e-6)
        q=[0,1,5,3,2,4,6]
        moved=net(dict(x,world=x["world"][:,:,q]))
        torch.testing.assert_close(moved["y"],y["y"][:,q],rtol=0,atol=0)
        torch.testing.assert_close(y["weights"],moved["weights"],rtol=0,atol=0)
        world=x["world"].clone()
        world[:,:,:,13:]+=3.
        late=net(dict(x,world=world))
        torch.testing.assert_close(late["y"][:,:,:13],y["y"][:,:,:13],rtol=0,atol=0)
        torch.testing.assert_close(late["theta"],y["theta"],rtol=0,atol=0)
        rx=x["rx"].clone()
        rx[:,:,4]=1.
        off=net(dict(x,rx=rx,info=x["info"]*0))
        torch.testing.assert_close(off["y"],off["grid"],rtol=0,atol=0)
        torch.testing.assert_close(off["theta"],off["center"],rtol=0,atol=0)
        if kind not in ("matched","ungated"):
            weak=net(dict(x,info=x["info"]*0))
            torch.testing.assert_close(weak["y"],weak["grid"],rtol=0,atol=0)
        grid=x["world"].repeat_interleave(5,dim=3)
        dense=net(dict(x,world=grid))
        torch.testing.assert_close(dense["y"][:,:,::5],y["y"],rtol=1e-5,atol=1e-6)
    print("PASS",len(KINDS),"models, permutation, prefix, missing history, zero evidence, FIR time scale")


if __name__=="__main__":
    test(Path(sys.argv[1]))
