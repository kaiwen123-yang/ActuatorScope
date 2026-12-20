"""Locate and independently replay every flagged P19-RK64 branch to 512 substeps."""
import argparse
from pathlib import Path
import numpy as np
import p19_bench as b
import p19_reference as r
from p19_diagnostics import extended
from p19_inputs import paths,verified
from p19_audit import dump


def inspect(root,write):
    e=r.build(root,True)
    rows=[]
    for split,first in b.jobs():
        folder,meta=paths(root,split,first)
        v=verified(folder,meta,"check")
        bad=(v["reference_dq"]>.1)|(v["reference_di"]>.01)|(v["reference_dtau"]>.01)
        if not bad.any():
            continue
        raw=b.batch(split,first)
        for i,j in zip(*np.where(bad)):
            d={k:x[[i]] for k,x in raw.items()}
            base=b.simulate(e,d,64)
            for steps in [128,256,512]:
                finer=extended(e,d,steps)
                dev=r.sensitivity(d,base,finer)
                old,new=[a["y"][0,j,16:187:17,0]*1e4 for a in (base,finer)]
                nearest=lambda x:np.sign(x)*np.floor(abs(x)+.5)
                changed=np.flatnonzero(nearest(old)!=nearest(new))
                slot=changed[0] if len(changed) else np.argmin(abs(abs(new)%1-.5))
                key=d["key"][0]
                if steps==128:
                    np.testing.assert_allclose(dev["dq"][0],v["reference_dq"][i],rtol=0,atol=1e-10)
                rows.append(dict(split=split,parent=int(key[1]),history=int(key[2]),drive=int(key[3]),
                    action=j,steps=steps,from_steps=steps//2,tick_ms=int(slot+1)*17,
                    count_before=old[slot],count_after=new[slot],feedback_diff=len(changed),
                    dq_mrad=dev["dq"][0,j],di_A=dev["di"][0,j],dtau_Nm=dev["dtau"][0,j],
                    changed=int(dev["changed"][0])))
                base=finer
    if not rows:
        raise RuntimeError("This build has no flagged rows. Record a separate release.")
    dump("boundary",rows,write)
    print("PASS",len(rows),"boundary comparisons")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--root",type=Path,default=b.DEFAULT)
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    inspect(args.root,args.write)
