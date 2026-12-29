"""Restore a missing aggregate-only import. Keep all original programs and deadlines immutable."""
import json
import os
import sys
from pathlib import Path
import mx_dxissueclock as clock
from dx_servo import preference
from mx_flow import DIR,Task,digest,verify,verify_graph,summary

BASE=DIR/"dxissueclock"
INPUTS=clock.ISSUE_FILES+("mx_dxissueclock.py","dx_servo.py")
NAMES=("timed",*(f"r{i}"for i in range(0,clock.ISSUE_N,clock.ISSUE_B)))

def confirmed_sources():
    if not BASE.exists():return ()
    status=summary(BASE)
    assert status["state"]=="failed"and status["failed"]==["summary"]and status["done"]==len(NAMES)==19
    manifest=BASE/"manifest.json"
    error=BASE/"summary/run001/log"
    assert "NameError: name 'preference' is not defined"in error.read_text()
    for name,sha in json.loads(manifest.read_text())["inputs"].items():assert digest(Path(name))==sha,name
    rc=list(DIR.glob("dxissueclock.wrapper.??????.exit"))
    assert len(rc)==1 and rc[0].read_text().strip()=="1"
    prior=[manifest,error,BASE/"state.json",rc[0]]
    for k in NAMES:
        dest=verify(BASE/k)
        stamp=BASE/k/"done.json"
        row=json.loads(stamp.read_text())
        expect={}if k=="timed"else {"timed":digest(BASE/"timed/done.json")}
        assert row["deps"]==expect and row["command"][-1]==("timed"if k=="timed"else k[1:])
        info=json.loads((dest/"result.json").read_text())
        if k=="timed":
            assert info["n"]==72 and info["methods"]==list(clock.ISSUE_NAMES)and info["seed"]==4019491
        else:assert info["first"]==int(k[1:])and info["maximum"]<1.e-7
        prior.append(stamp)
    return tuple(prior)

def plan():
    verify_graph("dxadvance",True)
    prior=confirmed_sources()
    jobs={}
    if not prior:
        jobs=clock.plan()
        jobs.pop("summary")
        assert tuple(jobs)==NAMES
    jobs["summary"]=Task("mx_dxissuegrade.py",("resume"if prior else "fresh",),tuple(jobs),files=INPUTS+prior)
    return jobs

if __name__=="__main__":
    if sys.argv[1]=="resume":
        assert confirmed_sources()
        os.environ["MX_DEPS"]=json.dumps({k:str(verify(BASE/k))for k in NAMES})
    else:assert sys.argv[1]=="fresh"
    clock.preference=preference
    clock.grade_issue(Path(os.environ["MX_OUT"]))
