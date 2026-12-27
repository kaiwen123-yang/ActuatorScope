"""Disposable micrograph. No deployed receipt is altered by this test."""
from pathlib import Path
import argparse
import json
import tempfile
import audit_queue39 as audit


def emit(p,x):
    p.write_text(json.dumps(x,sort_keys=True)+"\n")
    return audit.digest(p)


def example(base):
    state=base/"state"
    logs=base/"logs"
    for d in (state,logs):
        d.mkdir(parents=True)
    src=Path(__file__).relative_to(audit.CODE).as_posix()
    step=lambda out,prior:dict(args=["dummy"],pool="cpu",outputs=[out],inputs={},deps=prior,code={src:audit.digest(Path(__file__))})
    graph={"one":step("a",[]),"two":step("b",["one"])}
    signature=emit(state/"demo.graph.json",graph)
    stamps={}
    for elapsed,(key,recipe)in enumerate(graph.items()):
        out=recipe["outputs"][0]
        target=base/out
        target.write_bytes(bytes([elapsed]))
        log=logs/(key+".log")
        log.write_text(key+"\n")
        parent={k:stamps[k]for k in recipe["deps"]}
        stamp=dict(job=key,recipe=recipe,start=elapsed,end=elapsed+.5,log=log.name,
            log_sha=audit.digest(log),parents=parent,files={out:audit.digest(target)})
        stamps[key]=emit(state/f"demo_{key}.json",stamp)
    emit(state/"demo.report.json",dict(graph="demo",sha=signature,success=2,edges=1,bytes=2,files=2,
           failed=[],blocked=[],tickets=stamps))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scratch",type=Path,required=True)
    args=p.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch)as root:
        base=Path(root).resolve()/"r39"
        example(base)
        def status(content=True):
            return audit.snapshot(base,["demo"],content)["status"]
        assert status()=="signed"
        (base/"a").write_bytes(b"X")
        assert status()=="review"and status(False)=="signed"
        (base/"a").write_bytes(b"\x00")
        (base/"logs/two.log").write_text("changed")
        assert status(False)=="review"
        (base/"logs/two.log").write_text("two\n")
        assert status()=="signed"
        q=base/"state/demo_one.json"
        original=q.read_bytes()
        entry=json.loads(original)
        entry["end"]=20.
        emit(q,entry)
        assert status()=="review"
        q.write_bytes(original)
        assert status()=="signed"
        (base/"state/demo.report.json").unlink()
        assert status()=="pending"
    print("read-only auditor checks passed")


if __name__=="__main__":
    main()
