"""Only read the block-sharing proofs of completed synthetic jobs. No deduplication or deletion here."""
from pathlib import Path
from mx_flow import DIR,TOP,digest,verify
import json,stat,subprocess as sp,struct,fcntl
WORK=TOP.parent/"state"/"AS-R39TST1"
def extents(p):
    chunks=[];at=0
    with p.open("rb")as fh:
        while True:
            out=bytearray(32+56*512)
            struct.pack_into("=QQIIII",out,0,at,(1<<64)-1-at,1,0,512,0)
            fcntl.ioctl(fh.fileno(),0xc020660b,out,True)
            count=struct.unpack_from("=I",out,20)[0]
            if not count:break
            assert count<=512
            for k in range(count):
                a,b,n,f=struct.unpack_from("=QQQ16xI",out,32+56*k)
                chunks.append((a,b,n,f))
            if f&1:break
            at=a+n
    return chunks
def address(ext,pos,n):
    end=pos+n;v=[]
    for a,b,k,flags in ext:
        if pos>=a+k:continue
        if a>=end:break
        assert a<=pos and flags&0x2000
        h=min(a+k,end)
        v.extend(range(b+pos-a,b+h-a,4096))
        pos=h
    assert pos==end and 4096*len(v)==n
    return v
def run():
    groups=set();public=set();tracked={};map0={};seen=set();rows=[]
    for key,idx in (("scan","review"),("small","eligible")):
        path=WORK/(key+".json")
        pre=WORK/(key+".json."+idx)
        log=WORK/(key+".json.done")
        v=json.loads((WORK/(key+".json.verified")).read_text());d=json.loads(pre.read_text())
        assert digest(pre)==v["before"]and digest(log)==v["actions"]and digest(path)==v["scan"]
        assert v["commit"]==d["base"]
        git=lambda *args:sp.check_output(["git",*args])
        assert git("rev-parse",d["base"]+"^{tree}").decode().strip()==v["tree"]
        for g,tables in d["published"].items():
            folder=verify(DIR/g/"summary")
            for src,t in tables.items():
                assert (folder/src).read_bytes()==git("show",d["base"]+":"+t)
                public.add(t)
            groups.add(g)
        for j,(name,meta,sha)in d["files"].items():
            p=DIR/name
            assert p==p.resolve(strict=True)and p.is_relative_to(DIR)and p.suffix==".npz"
            q=p.lstat()
            assert stat.S_ISREG(q.st_mode) and q.st_nlink==1
            assert [q.st_dev,q.st_ino,q.st_size,q.st_mtime_ns]==meta
            if p not in tracked:
                tracked[p]=digest(p);map0[p]=extents(p)
            assert tracked[p]==sha
        amount=0
        lines=log.read_text().splitlines()
        for data,record in zip(d["pairs"],lines,strict=True):
            i,x,j,y,n=data
            assert json.loads(record)==[*data,0,n]
            a,b=(DIR/d["files"][str(k)][0] for k in (i,j))
            assert a!=b and address(map0[a],x,n)==address(map0[b],y,n)
            for off in range(y,y+n,4096):
                assert (b,off)not in seen
                seen.add((b,off))
            amount+=n
        assert amount==v["size"]and len(lines)==v["pairs"]
        rows.append(dict(unit=d["units"],bytes=amount,segments=len(lines),files=len(d["files"]),
                 counts=d["counts"],commit=d["base"],tree=v["tree"],action_sha256=v["actions"],review_sha256=v["before"]))
    total=sum(r["bytes"]for r in rows)
    assert total==len(seen)*4096
    return dict(files=len(tracked),group_count=len(groups),public_evidence=len(public),bytes=total,passes=rows)
if __name__=="__main__":print(json.dumps(run(),indent=2,sort_keys=True))
