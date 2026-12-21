"""Verify numeric reports in the P31 namespace."""
import csv
import numpy as np
from p26_score import RES


def put(name,rows,write):
    file=RES/f"p31_{name}.csv"
    if write:
        with file.open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
            w.writeheader()
            for row in rows:
                w.writerow({k:format(v,".11g") if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    with file.open(encoding="utf8",newline="") as f:
        existing=list(csv.DictReader(f))
    assert len(existing)==len(rows)
    for r,s in zip(rows,existing):
        assert r.keys()==s.keys()
        for k,v in r.items():
            if isinstance(v,(float,np.floating)):
                assert np.isfinite(v) and abs(float(s[k])-v)<1.e-8*(1.+abs(v)),(k,v,s[k])
            else:assert str(v)==s[k]
    print("PASS",name,len(rows))
