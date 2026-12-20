"""Read-only P27 audit. Public tables need NumPy and SciPy. Private checks need PyTorch."""
import argparse,csv,json
from pathlib import Path
from p26_score import RES,sha
import p27_score,p27_gain_score,p27_excite_score,p27_cross_score,p27_follow_score
import p27_direction_score,p27_public_score,p27_order_score,p27_natural_score,p27_mixed_score
import p27_choices


def report(key):
    f=RES/f"p27_{key}.json"
    m=json.loads(f.read_text())
    assert sha(f.with_suffix(".npz"))==m["sha"]
    return m


def public(source):
    p27_cross_score.score(False)
    p27_gain_score.check(False)
    p27_excite_score.main(False)
    p27_score.score(False)
    p27_follow_score.score(False)
    p27_direction_score.score(False)
    p27_order_score.score(False)
    p27_public_score.score(source,False)
    p27_natural_score.score(False)
    p27_mixed_score.score(False)
    p27_choices.check()
    files=list(RES.glob("p27_*.csv"))
    n=0
    for f in files:
        with f.open(newline="",encoding="utf8") as fp:n+=sum(1 for row in csv.DictReader(fp))
    assert len(files)==35 and n==4925,(len(files),n)
    print("PASS public P27 tables",len(files),n)


def private(d):
    import torch
    import numpy as np
    receipts=[]
    steps=0
    def verify(path,r,n):
        nonlocal steps
        assert sha(path)==r["sha"],path.name
        state=torch.load(path,weights_only=True,map_location="cpu")
        assert len(state)>0 and all(torch.isfinite(t).all() for t in state.values())
        receipts.append(r["sha"])
        steps+=n
        return state
    torch.set_num_threads(1)
    for group,field,label in (("results","fits","variant"),("follow","models","mode")):
        for r in report(group)[field]:
            folder=d/"private"/"fits"/f"{r[label]}_{r['seed']}"
            note=json.loads((folder/"done.json").read_text())
            assert note["history"]==r["trace"] and note["sha"]==r["sha"]
            weights=verify(folder/"final.pt",r,1024)
            resume=torch.load(folder/"resume.pt",weights_only=True,map_location="cpu")
            assert resume["step"]==1024 and resume["trace"]==r["trace"] and resume["cfg"]==note["cfg"]
            assert weights.keys()==resume["net"].keys()
            assert all(torch.equal(t,resume["net"][k]) for k,t in weights.items())
    for group in ("excite","order","natural","mixed"):
        for r in report(group)["models" if group in ("excite","order") else "fits"]:
            lead=f"{r['signal']}_" if group=="excite" else ""
            path=d/"private"/group/f"{lead}{r['mode']}_{r['seed']}.pt"
            record=json.loads(path.with_suffix(".json").read_text())
            assert record["sha"]==r["sha"]
            name="loss" if group=="excite" else "trace"
            assert record[name]==r[name] and r[name][-1][0]==768
            verify(path,r,768)
    assert len(set(receipts))==len(receipts)==99 and steps==83712
    print("PASS terminal weights",len(receipts),"matched resumable states",30,"updates",steps)
    roots=report("natural")["roots"]
    for name,seed in roots.items():
        for j in range(0,256,32):
            views=[]
            for k in ("dense","coarse"):
                f=d/name/k/"fresh"/f"batch_{j:04d}.npz"
                meta=json.loads(f.with_suffix(".json").read_text())
                assert sha(f)==meta["sha"]
                y=f.with_name(f"labels_{j:04d}.npz")
                assert sha(y)==meta["target"]
                with np.load(y,allow_pickle=False) as data:
                    np.testing.assert_array_equal(data["key"],[[seed,i,h,v] for i in range(j,j+32)
                                                for h in range(2) for v in range(4)])
                    views.append({k:data[k] for k in data.files})
                with np.load(f,allow_pickle=False) as data:
                    if k=="coarse":assert ((data["rx"][:,:,4]==0.).sum(1)==12).all()
            for k in views[0]:np.testing.assert_array_equal(views[0][k],views[1][k])
    print("PASS two independent simulation roots, 512 action parents, identical labels across views")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--work",type=Path);p.add_argument("--source",type=Path,default=RES)
    a=p.parse_args()
    if not __debug__:raise RuntimeError("run with Python assertions enabled")
    public(a.source)
    if a.work is not None:private(a.work)
