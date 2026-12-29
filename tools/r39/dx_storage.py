"""Read-only equality verification for the two obsolete inference attempts and their successful replacements.
Only normalized synthetic prediction arrays are in scope. Never traverse unrelated job or project directories.
"""
from mx_flow import DIR,TOP,verify,digest,summary
from pathlib import Path
import json,os,subprocess as sp
PAIRS=(("dxbalscore","dxbalfix",15,"dx_balance_transfer.json"),
       ("dxwavescore","dxwavecheck",90,"dx_wave_score.json"))

def exact_pairs():
    for left,right,expected_count,f in PAIRS:
        a=DIR/left;b=DIR/right
        assert summary(a)["state"]=="failed" and summary(b)["state"]=="complete"
        for path,code in ((a,1),(b,0)):
            files=list(DIR.glob(path.name+".wrapper.??????.exit"))
            assert len(files)==1 and int(files[0].read_text())==code
        outcome=verify(b/"summary")/"result.json"
        assert digest(TOP/"experiments/r39"/f)==digest(outcome)
        count=0
        for done in sorted(a.glob("*/done.json")):
            old=done.parent;new=b/old.name
            p=verify(old);q=verify(new)
            first=json.loads(done.read_text())["files"]
            retry=json.loads((new/"done.json").read_text())["files"]
            for k,(n,h)in first.items():
                if not k.endswith(".npz"):continue
                x=p/k;y=q/k
                assert k==Path(k).name and retry[k]==[n,h]
                assert x.resolve()==x and y.resolve()==y and x.is_relative_to(a) and y.is_relative_to(b)
                assert not x.samefile(y) and x.stat().st_dev==y.stat().st_dev
                assert x.stat().st_nlink==y.stat().st_nlink==1
                count+=1
                yield left,x,y,n,h
        assert count==expected_count,(left,count)

def shared(p):
    q=sp.run(["filefrag","-v",str(p)],capture_output=True,check=True)
    return b"shared" in q.stdout

def check():
    rows=[]
    for name,x,y,n,h in exact_pairs():
        rows.append((name,n,shared(x)and shared(y)))
    print(json.dumps(dict(pairs=len(rows),distinct=sum(1 for _ in rows),
                bytes=sum(q[1]for q in rows),with_shared_extents=sum(int(q[2])for q in rows),
                failed_sources=sorted({q[0]for q in rows})),sort_keys=True))
if __name__=="__main__":check()
