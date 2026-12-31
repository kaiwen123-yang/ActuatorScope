"""Verify private exact-duplicate evidence without exposing raw arrays or changing any files."""
from pathlib import Path
from collections import defaultdict,Counter
import os,stat,json,subprocess as sp,hashlib
from mx_flow import DIR,TOP,digest
ROOT=DIR.parent
LOG=TOP.parent/"state"/"AS-R39YS1"
REFERENCE={"loop/select":"loop.md","branch/pilot":"branch_result.md","recourse/first":"recourse_result.md",
 "feedback/preview":"feedback_preflight.md","feedback/sim":"feedback_potential.csv","phase/policy":"phase_result.md",
 "preparation/plans":"preparation_result.md","risk/prefix":"risk_result.md","b13_fit2/out":"pace_bam_50hz.md",
 "b13_repeat/fit":"pace_bam_50hz.md","abcnext/fieldDev":"mx_field.json","abcnext/field":"mx_field.json",
 "abcnext/dxrategru":"dx_rate.md","abcnext/dxrecheck":"dx_rate.md","abcnext/zlgrade2":"zl_b_result.json",
 "abcnext/zpgrade":"zp_response.md"}
def group(p):
    key="/".join(p.relative_to(ROOT).parts[:2])
    assert key in REFERENCE,key
    return key
def validate(p):
    assert p.is_absolute()and p==p.resolve(strict=True)and p.suffix==".npz"and p.is_relative_to(ROOT)
    q=p.lstat()
    assert stat.S_ISREG(q.st_mode)and q.st_nlink==1 and q.st_size>2**20 and q.st_dev==ROOT.stat().st_dev
    return (group(p),q.st_dev,q.st_ino,q.st_size)
def pairs():
    sizes=defaultdict(list)
    for family in sorted(REFERENCE):
        d=ROOT/family
        assert d==d.resolve(strict=True)and d.is_dir()
        for p in d.rglob("*.npz"):
            if p.stat().st_size<=2**20 or p.is_symlink():continue
            family,dev,ino,n=validate(p)
            sizes[n].append(p)
    for n,items in sizes.items():
        if len(items)<2:continue
        by=defaultdict(list)
        for p in sorted(items):
            with open(p,"rb")as f:
                a=f.read(4096);f.seek(n//2);b=f.read(4096);f.seek(n-4096);c=f.read()
            by[hashlib.sha256(a+b+c).digest()].append(p)
        for b in by.values():
            if len(b)<2:continue
            exact=defaultdict(list)
            for p in b:exact[digest(p)].append(p)
            for sha,v in exact.items():
                if len(v)<2:continue
                for q in v[1:]:yield v[0],q,n,sha
def shared(p):
    return b"shared"in sp.check_output(["filefrag","-v",str(p)])
def records():
    for a,b,n,x in pairs():
        assert not a.samefile(b)
        yield dict(left=a.relative_to(ROOT).as_posix(),right=b.relative_to(ROOT).as_posix(),n=n,sha=x,
          primary=validate(a)[2],secondary=validate(b)[2],already=shared(a)and shared(b))
def check():
    pre=json.loads((LOG/"before.json").read_text())
    used=json.loads((LOG/"applied.json").read_text())
    assert len(used)==len(pre)
    for row in pre:
        for k,l in (("left","primary"),("right","secondary")):
            p=ROOT/row[k];z=validate(p)
            assert z[2]==row[l]and z[3]==row["n"]and digest(p)==row["sha"]
            assert shared(p)
        assert used[row["right"]]==(0 if row["already"]else row["n"])
    return dict(checked=len(pre),skipped=sum(r["already"]for r in pre),changed=sum(int(v>0)for v in used.values()),bytes=sum(used.values()))
if __name__=="__main__":print(json.dumps(check(),sort_keys=True))
