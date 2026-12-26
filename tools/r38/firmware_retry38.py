"""Validate the inference context before replaying the interrupted firmware forecast graph."""
import sys
import subprocess as sp
import torch as t
import numpy as np
from core38 import SRC,sha,signed,write
import firmware_predict38 as current
from firmware38 import X


def pilot():
    current.pred.setup()
    b={k:x[:8] for k,x in current.pred.old.inputs("pilot_shift").items()}
    passed=[]
    with t.inference_mode():
        for m in current.MODELS:
            seed=current.pred.MODELS[m][0]
            net=current.pred.network(m,seed)
            v=current.pred.partial(m,net,b)
            assert all(np.isfinite(x).all() for x in v.values())
            np.testing.assert_allclose(v["open"][::2],v["open"][1::2],rtol=1.e-5,atol=2.e-5)
            passed.append(m)
            print(m,"ok",flush=True)
    write(X/"tables/inference.json",dict(models=passed,rows=8,source=signed(current.__file__,__file__)))


def run():
    from core38 import read
    assert read(X/"tables/inference.json")["source"]==signed(current.__file__,__file__)
    for command in (["queue38.py","run","firmware_forecast","--slots","3","--retry"],
                    ["queue38.py","verify","firmware_forecast"],["firmware_control38.py","run"]):
        print("next",command,flush=True)
        sp.run([sys.executable,"-Bu",str(SRC/command[0]),*command[1:]],check=True)


if __name__=="__main__":
    if sys.argv[1:]==["pilot"]:
        pilot()
    elif sys.argv[1:]==["resume"]:
        run()
    else:
        raise SystemExit("choose pilot or resume")
