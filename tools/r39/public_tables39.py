"""Lossless public CSV slices. Verification is offline and needs Python's standard library only."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import os

HERE=Path(__file__).resolve().parents[2]/"experiments/r39"
SHEETS={"control":("loop/report",("burden","cells","requests","stress"))}
LIMIT=590000


def digest(v):
    return hashlib.sha256(v).hexdigest()


def path(key,sheet):
    assert key in SHEETS and sheet in SHEETS[key][1]
    return key+"_"+sheet


def partition(orig):
    assert orig.endswith(b"\n")and b"\r"not in orig
    lines=orig.splitlines(keepends=True)
    n=len(next(csv.reader([lines[0].decode("utf8")])))
    # Existing control ledgers deliberately contain no quoted multi-line values.
    assert all(len(next(csv.reader([s.decode("utf8")],strict=True)))==n for s in lines)
    header=lines[0]
    begin=1
    v=bytearray(header)
    for j,line in enumerate(lines[1:],1):
        if len(v)+len(line)>LIMIT:
            assert j>begin
            yield begin,j-1,bytes(v)
            v=bytearray(header)
            begin=j
        v.extend(line)
        assert len(v)<=LIMIT
    yield begin,len(lines)-1,bytes(v)


def create(key):
    folder,names=SHEETS[key]
    src=Path(os.environ["RUN"])/"r39"/folder
    manifest={}
    def install(f,data):
        if f.exists():
            assert f.is_file() and not f.is_symlink()and f.read_bytes()==data,f
        else:
            with f.open("xb")as output:
                output.write(data)
    for name in names:
        stem=path(key,name)
        b=(src/(stem+".csv")).read_bytes()
        pieces=[]
        for j,(s,e,p)in enumerate(partition(b),1):
            f=HERE/(stem+f"_{j:02d}.csv")
            install(f,p)
            pieces.append(dict(file=f.name,first=s,last=e,bytes=len(p),sha256=digest(p)))
        manifest[name]=dict(bytes=len(b),sha256=digest(b),rows=pieces[-1]["last"],parts=pieces)
    install(HERE/(key+"_slices.json"),(json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode())


def join(key,name):
    stem=path(key,name)
    ref=json.loads((HERE/(key+"_slices.json")).read_text())[name]
    data=bytearray()
    n=0
    for j,q in enumerate(ref["parts"],1):
        assert q["file"]==stem+f"_{j:02d}.csv"and q["first"]==n+1
        raw=(HERE/q["file"]).read_bytes()
        assert digest(raw)==q["sha256"] and len(raw)==q["bytes"]
        headline,rest=raw.split(b"\n",1)
        if n==0:
            header=headline
            data.extend(header+b"\n")
        assert headline==header and rest.endswith(b"\n")
        data.extend(rest)
        n+=rest.count(b"\n")
        assert n==q["last"]
    assert n==ref["rows"] and len(data)==ref["bytes"] and digest(data)==ref["sha256"]
    return bytes(data)


def rows(key,name):
    return csv.DictReader(io.StringIO(join(key,name).decode("utf8")))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("key",choices=tuple(SHEETS))
    parser.add_argument("--create",action="store_true")
    parser.add_argument("--verify",action="store_true")
    opt=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    if opt.create:
        create(opt.key)
    for name in SHEETS[opt.key][1]:
        raw=join(opt.key,name)
        print(name,len(raw),sum(1 for row in rows(opt.key,name)),digest(raw))


if __name__=="__main__":
    main()
