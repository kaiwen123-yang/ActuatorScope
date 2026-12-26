"""Add the perfect-information feasibility ceiling without changing the original action family."""
from pathlib import Path
from collections import Counter
import numpy as np
from core38 import load, read, sha, signed, write
from information38 import ROOT, KINDS, PREFIXES, CUTS, execute, table


def main():
    rows = []
    anchors = set()
    for kind in KINDS:
        f = ROOT/f"result_{kind}.npz"
        m = read(f.with_suffix(".json"))
        p = ROOT/(kind+"_"+str(m["seed"])+".npz")
        assert sha(f)==m["output"] and sha(p)==m["inputs"]
        a = load(p)
        v = load(f)
        for cmd,rx in zip(a["commands"],a["packet"]):
            key = (cmd[:48].tobytes(),rx[:48].tobytes())
            assert key not in anchors
            anchors.add(key)
        for j,key in enumerate(PREFIXES):
            obs,C,B = execute(a,j)
            pred = v[key+"_all_digital"]
            analog = v[key+"_all_analog"]
            opportunity = v[key+"_all_chance"]
            assert abs(pred[:,0]).max()<1.e-10 and (analog<=opportunity+1.e-9).all()
            gain = C["all"][:,:,0]-C["all"][:,:,1]
            ok = ((B[:,:,1]-B[:,:,0])<=1e-7).all(-1)
            better = gain>0
            possible = better & ok
            ceiling = np.maximum(gain,0.).mean()
            robust = np.where(ok.all(1),np.maximum(gain.mean(1),0.),0.)
            one = np.where(possible,gain,0.).mean(1)
            assert (one>=robust-1e-10).all()
            rows.append(dict(group=kind,prefix=key,parent_count=len(a["commands"]),arms=gain.size,
                        better=int(better.sum()),feasible=int(ok.sum()),both=int(possible.sum()),
                        hindsight_mrad=ceiling,feasible_hindsight_mrad=one.mean(),
                        common_mrad=robust.mean(),remaining_mrad=(one-robust).mean(),
                        digit_above_continuous_mrad=float((pred-analog).max()),
                        digital_half_gap_mrad=float(abs(v[key+"_all_split"].mean(0)).max()),
                        digital_half_max_mrad=float(abs(v[key+"_all_split"]).max())))
    assert len(anchors)==1792
    table("feasible.csv",rows)
    print("parents",len(anchors),"cells",len(rows))


if __name__=="__main__":
    main()
