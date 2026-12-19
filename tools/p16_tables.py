"""Write on explicit request. The default is read-only verification."""
import csv
import math
import io
import numpy as np
from p15_tables import OUT


def table(name, rows, write):
    target = OUT/("p16_"+name+".csv")
    assert rows and all(list(r)==list(rows[0]) for r in rows)
    if write:
        stream = io.StringIO()
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k:(f"{x:.12g}" if isinstance(x,(float,np.floating)) else x)
                             for k,x in r.items()})
        target.write_bytes(stream.getvalue().encode("utf8"))
    with target.open(encoding="utf8",newline="") as f:
        ref = list(csv.DictReader(f))
    assert len(ref)==len(rows)
    for a,b in zip(ref,rows):
        assert list(a)==list(b)
        for key,v in b.items():
            if isinstance(v,(float,np.floating)):
                assert math.isfinite(v) and math.isclose(float(a[key]),v,abs_tol=1e-8,rel_tol=1e-8), (key,a[key],v)
            else:
                assert str(v)==a[key],(key,a[key],v)
    print("PASS",name,len(rows))
