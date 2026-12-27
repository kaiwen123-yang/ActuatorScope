"""Offline read-only status tests using a disposable fixture in the controlled scratch directory."""
from pathlib import Path
import hashlib
import tempfile
import json
import argparse
import timeline39 as view


def put(path,value):
    path.write_text(json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(base):
    state=base/"state"
    state.mkdir(parents=True)
    (base/"logs").mkdir()
    payload={"args":["demo"],"outputs":["demo.out"],"pool":"cpu","inputs":{},"deps":[]}
    targets={"a":payload,"b":payload}
    sig=put(state/"sample.graph.json",targets)
    at=1798387200
    assert view.timestamp(at)=="2026-12-28 00:00:00"
    heads={}
    for i,label in enumerate(targets):
        q=dict(job=label,recipe=payload,start=at+i*5-4,end=at+i*5)
        heads[label]=put(state/("sample_"+label+".json"),q)
    return dict(graph="sample",sha=sig,success=2,failed=[],blocked=[],tickets=heads)


def check(scratch):
    with tempfile.TemporaryDirectory(dir=scratch)as folder:
        base=Path(folder)/"r39"
        report=fixture(base)
        state=base/"state"
        def result():
            return view.graph(base,"sample",1798387225)
        first=result()
        assert first["finished_BJT"]==""and first["status"]!="complete"
        p=state/"sample.report.json"
        put(p,report)
        ok=result()
        assert ok["status"]=="complete"and ok["finished_BJT"]=="2026-12-28 00:00:05"
        assert ok["started_BJT"]=="2026-12-27 23:59:56"and ok["elapsed_sec"]==9
        assert ok["estimate_BJT"]==""
        put(p,dict(report,failed=["a"]))
        assert result()["status"]=="failed"
        put(p,dict(report,success=4))
        assert result()["status"]=="review"and result()["finished_BJT"]==""
        put(p,report)
        f=state/"sample_b.json"
        obj=view.read(f)
        put(f,dict(obj,end=obj["start"]-2))
        assert result()["status"]=="review"
        assert view.graph(base,"unknown",1)["status"]=="waiting"
        observations=[dict(start=10.*j,end=10.+j*10)for j in range(3)]
        assert view.estimated_end(observations[:2],9,20.)is None
        assert view.estimated_end(observations,9,30.)==90.
        assert view.estimated_end(observations,9,90.)is None
    print("clock, unfinished, success, failure, altered receipts, missing stages and estimates checked")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--scratch",type=Path,required=True)
    check(p.parse_args().scratch)
