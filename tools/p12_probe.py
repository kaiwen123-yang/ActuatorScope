"""P12D development repetition. Freeze four-world inputs without labels for each clock."""
import argparse
import json
from pathlib import Path

import numpy as np
from p12_gate import delay,ROOT,digest
from p12_identify import data,OUT,sig
from p11_physics import select,refine,tape
from p11_dag import locked,record,now

CACHE = ROOT/"local/p12/transfer"
LAGS = (0,16,24)
UNITS = np.array([.1,5,.1,5,4,1,.1,10,.1,.1,.1,.1,.1,.1,.1,.1,.1,.1,.1])


def signature():
    return dict(sim=sig(),probe=digest(Path(__file__)),numpy=np.__version__)


def features(h,cmd,gain,ref):
    b = len(h)
    bank = select(h,"known",4)
    bank[::4] = refine(h,bank[::4])
    p = tape(np.repeat(h,4,0),bank,np.repeat(cmd,4,0),np.repeat(gain,4,0))
    z = {k:v.reshape(b,4,*v.shape[1:]).astype("f") for k,v in p.items()}
    return dict(rx=h[:,-120:].astype("f"),state=(z["state"]/UNITS).astype("f"),
               score=z["score"],r=z["innovation"],A=z["A"],B=z["B"],events=z["events"],
               base=1000*z["base"],ref=(1000*ref).astype("f"))


def main(lag):
    folder = CACHE/str(lag)
    with locked(folder):
        for i in range(1024,1536,32):
            record(folder/"heartbeat.json",dict(begin=i,updated=now()))
            path = folder/f"{i}.npz"
            marker = path.with_suffix(".done")
            if marker.is_file():
                assert json.loads(marker.read_text())==dict(signature=signature(),sha=digest(path),exit=0)
                continue
            visible,hidden = data(np.arange(i,i+32),True)
            x = features(delay(visible["rx"],lag),visible["plan"],visible["gain"],visible["ref"])
            # No true parameter, response or clip flag is written to the model input.
            np.savez(path,**x)
            record(marker,dict(signature=signature(),sha=digest(path),exit=0))
            print(lag,i+32,flush=True)
        record(folder/"ready.json",dict(signature=signature(),parents=512,exit=0))


def arrays(lag):
    import torch
    folder = CACHE/str(lag)
    assert json.loads((folder/"ready.json").read_text())==dict(signature=signature(),parents=512,exit=0)
    batches = []
    for i in range(1024,1536,32):
        f = folder/f"{i}.npz"
        assert json.loads(f.with_suffix(".done").read_text())==dict(signature=signature(),sha=digest(f),exit=0)
        with np.load(f) as x:
            batches.append([x[k] for k in ("rx","state","score","r","A","B","events","base","ref")])
    x = [torch.as_tensor(np.concatenate(a),device="cuda") for a in zip(*batches)]
    # f80 is a placeholder in this new head; never used in P12.
    x.insert(1,torch.zeros((len(x[0]),80),device="cuda"))
    return tuple(x[:-1]),x[-1]


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--lag",type=int,choices=LAGS,required=True)
    main(cli.parse_args().lag)
