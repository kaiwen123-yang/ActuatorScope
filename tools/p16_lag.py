"""Check the fixed common-tail observation diagnostic on the remaining development parents."""
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from p16_shadow import engine, data, SEED, disturbance, OUT, hash_file
from p16_visible import visible


def main():
    e=engine()
    data.fam._LIB=e.lib.rollout
    history=[]
    for offset in range(0,128,8):
        with patch.dict(data.SPLITS,{"p16":(SEED,128)}):
            d,_=data.raw("p16",offset,8)
        src,z=disturbance(d,SEED)
        _,x,first=data.fam.simulate(d["cut"],d["params"],d["plan"][:,:,:17],d["gain"],True)
        _,_,tail=data.fam.simulate(x.reshape(-1,19),d["params"].repeat(7,0),
            d["plan"][:,0:1,17:].repeat(7,0),d["gain"][:,0:1].repeat(7,0),True)
        tr=np.concatenate([first,tail.reshape(64,7,183,9)],axis=2)
        for i in range(64):
            _,t=visible(tr[i:i+1],d["rx"][i,-1,6],src[i],z[i])
            history.append(t[0])
    values=np.asarray(history)
    with np.load(OUT/"p16_visible.npz",allow_pickle=False) as original:
        np.testing.assert_array_equal(values[:256],original["first"][:,0])
    assert values.shape==(1024,)
    dest=OUT/"p16_lag.json"
    dest.write_text(json.dumps(dict(root=SEED,first=32,parents=96,control="tail_0",
        source=hash_file(Path(__file__)),visible=hash_file(Path(__file__).with_name("p16_visible.py")),
        first_valid_ms=values[256:].tolist()),indent=1)+"\n",encoding="utf8")
    print("PASS exact 256-history prefix. Remaining observation times:",len(values)-256)


if __name__=="__main__":
    main()
