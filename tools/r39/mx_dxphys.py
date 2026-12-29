"""Train-independent physics fit on new development packets. No score labels in this graph."""
import json
from mx_dxdata import SPLIT,BLOCK
from dx_classic import *
CHUNK=4
def hkey(i):
    return f"h{i}"

def make_job(i,out):
    rows=[]
    p=verify(DIR/"dxdata"/f"check{i//BLOCK*BLOCK}",False)
    with np.load(p/"packets.npz")as v:raw=subset(v)
    for j in range(i,i+CHUNK):
        for k in range(len(TRAINING)):
            x={z:a[(j%BLOCK)*len(TRAINING)+k]for z,a in raw.items()}
            r=evaluate(x)
            assert np.all(np.isfinite(r["Y"]))and np.all(np.isfinite(r["error"]))
            assert np.all(abs(np.diff(r["U"],axis=2))<=.02500001)
            rows.append(r)
            plant.robot.cache_clear()
        # No prior knowledge of a future gain change. Both are actually recomputed.
        for field in ("Y","U","theta","scores","error"):
            np.testing.assert_array_equal(rows[-4][field],rows[-1][field])
        print(j,len(rows),flush=True)
    z=pack(rows)
    save(out/"solutions.npz",**z)
    result(dict(first=i,n=len(rows),sec=np.median(z["sec"],0).tolist(),calls=int(z["calls"].sum())))

def plan():
    verify_graph("dxdata",True)
    files=ALL+("mx_dxdata.py","dx_classic.py",DIR/"dxdata/summary/done.json")
    jobs={hkey(i):Task("mx_dxphys.py",(i,),files=files)for i in range(0,SPLIT["check"][1],CHUNK)}
    jobs["summary"]=Task("mx_dxphys.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        areas=[json.loads((dep(k)/"result.json").read_text())for k in json.loads(os.environ["MX_DEPS"])]
        assert sum(a["n"]for a in areas)==SPLIT["check"][1]*len(TRAINING)
        result(dict(rows=sum(a["n"]for a in areas),id_calls=sum(a["calls"]for a in areas),
                    blocks=len(areas),modes=MODES,methods=BASIC,unknown_switch_replay=True))
    else:make_job(int(sys.argv[1]),out)
