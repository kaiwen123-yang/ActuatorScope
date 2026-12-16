"""Small, auditable aggregate tables for the P14 controller studies."""
import csv
import io
import numpy as np
from p13_net_score import OUT,intervals,hash_file


def table(name,rows,write=False):
    assert rows and all(list(r)==list(rows[0]) for r in rows)
    path=OUT/f"p14_{name}.csv"
    if write:
        text=io.StringIO()
        w=csv.DictWriter(text,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:f"{v:.11g}" if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
        path.write_bytes(text.getvalue().encode())
    with path.open(encoding="utf-8") as f:
        previous=list(csv.DictReader(f))
    assert len(previous)==len(rows)
    for r,ref in zip(rows,previous):
        assert set(r)==set(ref)
        for k,v in r.items():
            if isinstance(v,(float,np.floating)):
                assert np.isfinite(v) and abs(float(ref[k])-v)<2.e-8*max(1,abs(v)),(name,k,ref[k],v)
            else:
                assert str(v)==ref[k],(name,k,ref[k],v)
    print("PASS",name,len(rows))
