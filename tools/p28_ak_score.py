"""Recheck public, aggregate AK60 records. No raw data or weights required."""
import argparse,json
from p26_score import sha,ROOT,RES
from p28_tables import put


def check(write=False):
    m=json.loads((RES/"p28_ak.json").read_text())
    assert m["code"]==sha(ROOT/"tools/p28_ak.py")
    assert [r["frames"] for r in m["timing"]]==[35646,14134,22014]
    assert sum(r["replies"] for r in m["timing"])==94
    assert sum(r["legs"] for r in m["legs"])==108
    assert len(m["forecast"])==30 and len(m["inputs"])==5
    assert all(r["trial"]==3 and r["windows"]==(250 if r["test"]=="chirp" else 150) for r in m["forecast"])
    for k in ("chirp","multisine"):
        fir=[r["q_deg"] for r in m["forecast"] if r["test"]==k and r["model"]=="fir"]
        assert len(fir)==3 and max(fir)==min(fir)
    for k in ("timing","legs","forecast"):put("ak_"+k,m[k],write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    check(p.parse_args().write)
