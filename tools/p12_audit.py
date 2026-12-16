"""Public checks of the post-hoc directional controls and the command intervention."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(k,n):
    with (ROOT/"results"/f"p12_{k}.csv").open(encoding="utf-8-sig") as f:
        a = list(csv.DictReader(f))
    assert len(a)==n and all(None not in x and None not in x.values() for x in a)
    return a


def audit():
    ctl = read("signed_controls",688)
    parents = read("signed_control_parents",1664)
    jobs = read("signed_jobs",12)
    assert sum(int(x["steps"]) for x in jobs)==30720
    assert all(len({x["input_sha"] for x in jobs if x["seed"]==str(s)})==1 for s in (5101,5102,5103))
    original = read("neural_parents",256)+read("transfer_parents",1536)
    for panel,n in (("P11",128),("P12_0",512),("P12_16",512),("P12_24",512)):
        selected = [x for x in parents if x["panel"]==panel]
        a = 512 if n==128 else 1024
        assert [int(x["parent"]) for x in selected]==list(range(a,a+n))
        earlier = [x for x in original if x["stage"]=="final" and
                   int(x["parent"]) in range(a,a+n) and (panel=="P11" or x["lag_ms"]==panel.split("_")[1])]
        assert len(earlier)==n
        for m in ("plain","gru","static","signed","aligned","uniform_read"):
            for k in ("effect","regret","position"):
                key = m+"_"+k
                np.testing.assert_allclose([float(x[key]) for x in selected],[float(x[key]) for x in earlier],atol=2e-7)
        ix = np.random.default_rng(111217).integers(n,size=(10000,n))
        freq = np.bincount((ix+n*np.arange(len(ix))[:,None]).ravel(),minlength=ix.size).reshape(ix.shape)/n
        contrasts,expected = [],[]
        for row in ctl:
            if row["panel"]!=panel or row["metric"]=="tracking":
                continue
            v = lambda model:np.array([float(x[row[model]+"_"+row["metric"]]) for x in selected])
            x,y = v("method"),v("reference")
            np.testing.assert_allclose(x.mean(),float(row["mean_mrad"]),atol=1.e-6)
            np.testing.assert_allclose((x-y).mean(),float(row["change"]),atol=1.e-6)
            contrasts.append(x-y)
            expected.append([float(row[k]) for k in ("lo","hi")])
        q = np.quantile(freq@np.stack(contrasts,1),[.025,.975],axis=0).T
        np.testing.assert_allclose(expected,q,atol=1e-6)
        print(panel,"verified",n,"parents",len(contrasts),"paired contrasts")
    p = read("command_parents",512)
    controls = read("command",25)
    assert [int(x["parent"]) for x in p]==list(range(1024,1536))
    for row in controls:
        subset = [x for x in p if row["task"]=="0" or x["task"]==row["task"]]
        z = np.array([float(x[row["model"]]) for x in subset])
        d = z-np.array([float(x["full"]) for x in subset])
        np.testing.assert_allclose([z.mean(),d.mean()],[float(row["regret_mrad"]),float(row["gap_vs_full"])],atol=1e-6)
    assert all(int(r["distinct_AB"])==0 for r in controls if r["model"]=="lost")
    print("verified 25 command rows and matched sample flows")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    audit()
