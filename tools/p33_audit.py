"""Balance four tasks and eight variants; never infer from every-fourth-parent diagnostics alone."""
import argparse
from pathlib import Path
import numpy as np
from p33_tangent import evaluate,configure,old,digest,store_json,STEPS,CODE as BASE,slice_data

CODE={**BASE,Path(__file__).name:digest(Path(__file__))}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","c","z"):p.add_argument(k,type=Path)
    a=p.parse_args();configure(5101)
    b=old.prior.arrays(a.x,a.c,"impact")
    parent=np.arange(1024)
    # All tasks x all laws x all variants, 4 distinct parents per cell.
    variant=((parent//32)+(parent%4)+(parent//4)%8)%8
    ix=parent*8+variant
    assert (np.bincount((parent%32)*8+variant)==4).all()
    output=[]
    for i in range(0,len(ix),16):
        output.append(evaluate(a.x,a.c,slice_data(b,ix[i:i+16])))
        if not (i+16)%128:print("PASS",i+16,flush=True)
    f=a.z/"export/p33_balance.npz";assert not f.exists()
    np.savez_compressed(f,index=ix,**{k:np.concatenate([r[k] for r in output]) for k in output[0]})
    store_json(f.with_suffix(".json"),dict(code=CODE,sha=digest(f),hardware=False,steps=STEPS,train=19122001,
              source=old.prior.tag(a.c,"vote_value",5101)["inputs"]))
