"""Selected public CALPAK data only. Byte ranges, CRC32 per member and no full archive.
K. Katsampiris Salgado and K. Haninger (2022), DOI 10.5281/zenodo.7240050, CC BY 4.0.
"""
import hashlib
import http.client
import json
import time
import struct
import fcntl
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib import request,error
from threading import Lock
from core38 import D,sha,read,write

ROOT=D/"records/press"
ROOT.mkdir(exist_ok=True)
IDENT="10.5281/zenodo.7240050"
DESC="https://zenodo.org/api/records/7240050"
URL=DESC+"/files/data.zip/content"
PUBLIC="https://zenodo.org/records/7240050/files/data.zip?download=1"
CHECK="md5:c67b6072ffc1ad5ae627fc464422d158"
LENGTH=788355579
MEMBERS={f"{day:02d}_{n:02d}":f"data/2022_08_{day:02d}_calpak/{n}.bag"
         for day,count in ((3,17),(4,38))for n in range(1,count+1)}
NOTES={f"doc_{day}":f"data/2022_08_{day:02d}_calpak/README_{day-2}.docx"for day in (3,4)}
META=ROOT/"source.json"
MUTEX=Lock()
LAST=0.


def limited():
    global LAST
    with MUTEX:
        time.sleep(max(0.,2.1+LAST-time.monotonic()))
        LAST=time.monotonic()


def stream(url,lo,hi):
    assert 0<=lo<=hi<LENGTH and url in (URL,PUBLIC)
    limited()
    r=request.urlopen(request.Request(url,headers={"Range":f"bytes={lo}-{hi}",
                    "Accept-Encoding":"identity"}),timeout=80)
    if r.status!=206 or r.getheader("Content-Range")!=f"bytes {lo}-{hi}/{LENGTH}":
        r.close()
        raise ValueError("missing verified range")
    return r


def metadata():
    if META.exists():
        h=read(META)
        assert h["doi"]==IDENT and h["md5_source"]==CHECK and h["size"]==LENGTH
        assert set(h["lookup"])==set(MEMBERS)|set(NOTES)
        return h
    with request.urlopen(DESC,timeout=60)as r:
        source=json.load(r)
    m=source["metadata"]
    assert m["doi"]==IDENT and m["license"]["id"]=="cc-by-4.0"
    s,=source["files"]
    assert s["size"]==LENGTH and s["checksum"]==CHECK and s["links"]["self"]==URL
    with stream(URL,LENGTH-65536,LENGTH-1)as r:
        tail=r.read(65536)
    end=tail.rfind(b"PK\x05\x06")
    assert end>=0
    _,disk,d2,count,n,size,start,_=struct.unpack("<4s4H2IH",tail[end:end+22])
    assert disk==d2==0 and count==n and start+size==end+LENGTH-65536
    pos=end-size
    assert pos>=0
    members={}
    offsets=[]
    for j in range(n):
        assert tail[pos:pos+4]==b"PK\x01\x02"
        header=struct.unpack("<6H3I5H2I",tail[pos+4:pos+46])
        key=tail[pos+46:pos+46+header[9]].decode("utf-8")
        assert key not in members
        members[key]=header
        offsets.append(header[-1])
        pos+=46+sum(header[9:12])
    assert pos==end and offsets==sorted(set(offsets))
    after=dict(zip(offsets,[*offsets[1:],start],strict=True))
    chosen={}
    for key,name in {**MEMBERS,**NOTES}.items():
        a=members[name]
        lo=a[-1]
        assert a[3] in (0,8) and not a[2]&1 and 0<a[8]<512*2**20
        assert 0<after[lo]-lo-a[7]<2048
        chosen[key]=dict(path=name,offset=lo,stop=after[lo],encoded=a[7],size=a[8],
                method=a[3],crc32=a[6])
    result=dict(title=m["title"],authors=[x["name"]for x in m["creators"]],doi=IDENT,license="CC BY 4.0",
            url=URL,size=LENGTH,md5_source=CHECK,whole_zip_verified=False,lookup=chosen,
            central_sha256=hashlib.sha256(tail[end-size:end]).hexdigest(),members=n)
    write(META,result)
    return result


def filename(key):
    assert key in MEMBERS or key in NOTES
    return ROOT/(key+".member")


def unpack(key,row):
    f=filename(key)
    a=f.read_bytes()
    assert len(a)==row["stop"]-row["offset"] and a[:4]==b"PK\x03\x04"
    size,extra=struct.unpack("<HH",a[26:30])
    assert a[30:30+size].decode("utf-8")==row["path"]
    skip=30+size+extra
    data=a[skip:skip+row["encoded"]]
    b=zlib.decompress(data,-15)if row["method"]==8 else data
    assert len(b)==row["size"] and zlib.crc32(b)==row["crc32"]
    if key in MEMBERS:
        assert b[:13]==b"#ROSBAG V2.0\n"
    return b


def transfer(key,row):
    start=time.monotonic()
    f=filename(key)
    receipt=f.with_suffix(".checked.json")
    if receipt.exists():
        result=read(receipt)
        assert result["source"]==row and result["sha256"]==hashlib.sha256(unpack(key,row)).hexdigest()
        return result
    partial=f.with_suffix(".part")
    lo,end=row["offset"],row["stop"]
    if not f.exists():
        tries=0
        while True:
            pos=lo+(partial.stat().st_size if partial.exists()else 0)
            assert pos<=end
            if pos==end:
                break
            hi=min(end-1,pos+4*2**20-1)
            service=(PUBLIC,URL)[(list({**MEMBERS,**NOTES}).index(key)+tries)%2]
            try:
                with stream(service,pos,hi)as response,partial.open("ab")as target:
                    while target.tell()<=hi-lo:
                        a=response.read1(min(65536,hi-lo+1-target.tell()))
                        if not a:
                            raise EOFError("incomplete range")
                        target.write(a)
                tries=0
            except (EOFError,OSError,error.URLError,ValueError,http.client.HTTPException)as exc:
                tries+=1
                print("retry",key,tries,type(exc).__name__,str(exc)[:90],flush=True)
                if tries>=8:
                    raise
                pause=6*tries
                if isinstance(exc,error.HTTPError)and exc.code==429:
                    pause=max(90,int(exc.headers.get("Retry-After","90")))
                time.sleep(pause)
        partial.replace(f)
    b=unpack(key,row)
    item=dict(source=row,sha256=hashlib.sha256(b).hexdigest())
    write(receipt,item)
    print(key,len(b),round(time.monotonic()-start,1),flush=True)
    return item


def run(mode):
    guard=(ROOT/"range.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    meta=metadata()
    table=meta["lookup"]
    names=[*NOTES,*MEMBERS]
    if mode=="sample":
        names=["04_01","03_02",*NOTES]

    with ThreadPoolExecutor(max_workers=4)as pool:
        jobs={pool.submit(transfer,key,table[key]):key for key in names}
        done,failures={},{}
        for future in as_completed(jobs):
            k=jobs[future]
            try:
                done[k]=future.result()
            except Exception as e:
                failures[k]=type(e).__name__+":"+str(e)[:95]
                print("failed",k,failures[k],flush=True)
    assert not failures,failures
    if mode=="all":
        assert len(done)==57
        write(ROOT/"verified.json",dict(archive=sha(META),data=done,code=sha(__file__)))
    print("verified",len(done),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="after":
        from after38 import wait_stage
        wait_stage(sys.argv[2])
        run("all")
        sys.exit(0)
    assert sys.argv[1] in ("sample","all","metadata")
    if sys.argv[1]=="metadata":
        print(len(metadata()["lookup"]))
    else:
        run(sys.argv[1])
