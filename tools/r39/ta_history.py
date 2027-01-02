"""Read the entire public main history at UZ1. A full Git object store is required."""
from pathlib import Path
import ast, csv, collections, hashlib, io, json, re, subprocess as sp, sys, zipfile
BASE="65893c6326bf927cd425e35459b9a314c113cb20"
ROOT=Path(__file__).resolve().parents[2]
def git(*cmd):
    return sp.check_output(["git","-c","core.quotepath=false",*cmd],cwd=ROOT)
def blocks(oids):
    for j in range(0,len(oids),128):
        with sp.Popen(["git","cat-file","--batch"],cwd=ROOT,stdin=sp.PIPE,stdout=sp.PIPE)as p:
            part=oids[j:j+128]
            p.stdin.write(("\n".join(part)+"\n").encode());p.stdin.close()
            for oid in part:
                obj,kind,n=p.stdout.readline().split()
                data=p.stdout.read(int(n))
                assert obj.decode()==oid and len(data)==int(n)and p.stdout.read(1)==b"\n"
                h=hashlib.sha1(kind+b" "+n+b"\0");h.update(data)
                assert h.hexdigest()==oid
                yield oid,kind.decode(),data
            assert p.stdout.read(1)==b""and p.wait()==0

def run():
    files=collections.defaultdict(list)
    for rec in git("ls-tree","-rz",BASE).split(b"\0")[:-1]:
        meta,path=rec.decode().split("\t",1)
        _,kind,oid=meta.split()
        assert kind=="blob"
        files[oid].append(path)
    ids=git("rev-list","--objects","--no-object-names",BASE).decode().splitlines()
    assert len(ids)==len(set(ids))
    counts=collections.Counter();size=collections.Counter();types=collections.Counter()
    docs={};notes={};stats=collections.Counter()
    for oid,kind,b in blocks(ids):
        counts[kind]+=1;size[kind]+=len(b)
        for path in files.get(oid,[]):
            ext=Path(path).suffix;types[ext]+=1;stats["bytes"]+=len(b)
            if ext==".py":ast.parse(b,filename=path)
            if ext==".npz":
                with zipfile.ZipFile(io.BytesIO(b))as z:
                    assert z.testzip()is None
                    stats["npz_members"]+=len(z.namelist())
            if ext==".csv":
                csv.field_size_limit(2_000_000)
                stats["csv_records"]+=sum(1 for _ in csv.reader(io.StringIO(b.decode("utf-8-sig"))))
            if ext==".json":json.loads(b)
            if ext!=".md":continue
            lines=b.decode("utf-8-sig").splitlines()
            title=next((v.lstrip("# ").strip()for v in lines if v.startswith("# ")),"")
            docs[path]=(title,len(b))
            if path.startswith("logs/daily/"):
                for j,line in enumerate(lines,1):
                    if not line.startswith("## "):continue
                    event=line.split()[1]
                    assert event not in notes
                    notes[event]=(path,j,line.split(None,2)[-1])
    entries=[]
    for row in git("log","--reverse","--format=%H %s",BASE).decode().splitlines():
        sha,event,title=row.split(" ",2)
        log,line,heading=notes.pop(event)
        entries.append((event,sha,log,line,heading))
    assert not notes and len(entries)==counts["commit"]==1215 and sum(types.values())==9471
    return dict(head=BASE,objects=counts,content_bytes=size,files=types,totals=stats),entries,docs

def main(out=None):
    metrics,entries,docs=run()
    print(json.dumps(metrics,sort_keys=True))
    if not out:return
    for name,headers,rows in [
        ("events",("event","commit","daily_log","line_at_UZ1","heading"),entries),
        ("documents",("document","bytes","first_h1"),[(p,n,title)for p,(title,n)in sorted(docs.items())])]:
        f=io.StringIO();w=csv.writer(f,lineterminator="\n");w.writerow(headers);w.writerows(rows)
        path=Path(out)/("ta_"+name+".csv")
        if path.exists():assert path.read_text()==f.getvalue()
        else:path.write_text(f.getvalue())
if __name__=="__main__":
    assert __debug__
    main(*sys.argv[1:])
