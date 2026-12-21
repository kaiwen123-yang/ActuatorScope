"""P33 aggregate receipts and deterministic CSV round trip."""
import csv,json
import numpy as np
from p26_score import RES,ROOT,sha
from p21_score import compare,check_code

SEEDS=[5101,5102,5103]
LOADS=["nominal","heavy","shift"]


def read(key):
    f=RES/f"p33_{key}.json"
    m=json.loads(f.read_text())
    for name,h in m["code"].items():
        path=ROOT/"tools"/name
        if path.exists():assert sha(path)==h,name
        else:check_code(name,h)
    return m


def receipt(key):
    f=RES/f"p33_{key}.npz"
    m=read(key)
    assert sha(f)==m["sha"] and not m["hardware"]
    with np.load(f,allow_pickle=False) as z:return m,{k:z[k] for k in z.files}


def paired(panel,model,ref,metric,x,y):
    return compare(panel,model,ref,metric,x.reshape(256,8),y.reshape(256,8))


def put(key,items,write):
    f=RES/f"p33_{key}.csv"
    if write:
        with f.open("w",encoding="utf8",newline="") as s:
            w=csv.DictWriter(s,list(items[0]),lineterminator="\n");w.writeheader()
            for row in items:w.writerow({k:format(v,".11g") if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    with f.open(encoding="utf8",newline="") as s:old=list(csv.DictReader(s))
    assert len(items)==len(old)
    for a,b in zip(items,old):
        assert a.keys()==b.keys()
        for k,v in a.items():
            if isinstance(v,(float,np.floating)):
                assert np.isfinite(v) and abs(float(b[k])-v)<1e-8*(1.+abs(v)),(key,k,v,b[k])
            else:assert str(v)==b[k],(key,k,v,b[k])
    print("PASS",key,len(items))
