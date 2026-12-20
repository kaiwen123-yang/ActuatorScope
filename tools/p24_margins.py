"""D57. Derive six decision margins and four physical margins without using labels."""
from pathlib import Path
import argparse
import numpy as np
from p19_bench import store_json,digest
from p24_generate import VIEWS,NEW,CAL
from p24_infer import verify_source


def gain(q,ref):
    score = 1000*np.sqrt(np.mean((q-ref)**2,axis=-1))
    return score[...,:1]-score[...,1:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False,parents=True)
    z,inputs = {},{}
    for seed,name in ((CAL,"cal"),(NEW,"new")):
        blocks = []
        for start in range(0,256,32):
            path = a.work/"features"/f"{seed}_{start:04}.npz"
            inp = verify_source(path,seed,start)
            pair = a.work/"pred"/path.name
            inputs[path.name] = [inp,digest(pair)]
            with np.load(path,allow_pickle=False) as x, np.load(pair,allow_pickle=False) as r:
                ref = x["ref"]
                preds = []
                for view in VIEWS:
                    mean = r[view+"_grid"].astype(float)
                    worlds = x[view+"_world"][...,0].astype(float)
                    np.testing.assert_allclose(mean,np.sum(x[view+"_weights"][:,:,None,None]*
                                                          worlds,axis=1),atol=1.e-6)
                    preds.append(np.concatenate([gain(mean,ref[:,None])[:,None],
                                                 gain(worlds,ref[:,None,None])],axis=1))
                expected = np.stack(preds,axis=0)
                # Simulation truth for calibration/scoring only. Never supplied to decision().
                score = x["score"]
                blocks.append((expected,score[:,:1]-score[:,1:]))
        z[name] = np.concatenate([r[0] for r in blocks],axis=1)
        z[name+"_truth"] = np.concatenate([r[1] for r in blocks])
    path = a.out/"p24_margins.npz"
    np.savez_compressed(path,**z)
    store_json(path.with_suffix(".json"),dict(sha=digest(path),seed=NEW,cal=CAL,inputs=inputs,
                                            code=digest(Path(__file__)),hardware=False))


if __name__=="__main__":
    main()
