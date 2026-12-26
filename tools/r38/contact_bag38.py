"""Read three selected JointState channels from public CALPAK ROS bag v2 records in memory."""
from collections import Counter,defaultdict
import hashlib
import io
import struct
import sys
import zipfile
from xml.etree import ElementTree as ET
import numpy as np
from core38 import read,load,save,write,sha,signed
from closed38 import export
import contact_source38 as archive
from contact_source38 import ROOT,metadata,unpack,filename,MEMBERS,NOTES
from after38 import wait_stage

TOPICS={b"/joint_states":"joint",b"/external_ft_sensor":"external",b"/robot_state":"flange"}
JOINTS=[f"joint_{j+1}"for j in range(6)]
CACHE=ROOT/"data"
CACHE.mkdir(exist_ok=True)


def source():
    return signed(__file__,archive.__file__)


def take(b,i):
    n=struct.unpack_from("<I",b,i)[0]
    i+=4
    assert len(b)>=i+n
    return b[i:i+n],i+n


def fields(b):
    values={}
    i=0
    while i<len(b):
        q,i=take(b,i)
        k,v=q.split(b"=",1)
        assert k not in values
        values[k]=v
    return values


def record(b,i):
    a,p=take(b,i)
    body,q=take(b,p)
    return fields(a),body,q


def number(b):
    return int.from_bytes(b,"little")


def clock(b):
    sec,nano=struct.unpack("<II",b)
    assert nano<10**9
    return sec*10**9+nano


def joint(b,topic):
    _,at=take(b,12)
    n=number(b[at:at+4])
    at+=4
    names=[]
    for _ in range(n):
        name,at=take(b,at)
        names.append(name.decode("ascii"))
    if topic=="joint":
        assert names==JOINTS
    values=[]
    lengths=[]
    for j in range(3):
        size=number(b[at:at+4])
        at+=4
        assert size<100
        lengths.append(size)
        if topic=="joint" or j==2:
            values.extend(struct.unpack_from("<"+"d"*size,b,at))
        at+=size*8
    assert at==len(b)
    assert lengths==([6,6,6]if topic=="joint"else[6,12,6])
    return values


def ros(b):
    header,_,at=record(b,13)
    assert header[b"op"]==b"\3"
    boundary=number(header[b"index_pos"])
    k=boundary
    conn={}
    counts=Counter()
    while k<len(b):
        r,x,k=record(b,k)
        if r[b"op"]==b"\7":
            n=number(r[b"conn"])
            conn[n]=r[b"topic"]
            if conn[n] in TOPICS:
                assert fields(x)[b"type"]==b"sensor_msgs/JointState"
        elif r[b"op"]==b"\6":
            assert len(x)==8*number(r[b"count"])
            for who,total in struct.iter_unpack("<II",x):
                counts[who]+=total
        else:
            raise ValueError("Unexpected index record")
    assert len(conn)==number(header[b"conn_count"])
    streams=defaultdict(list)
    n=0
    checked=Counter()
    while at<boundary:
        r,x,at=record(b,at)
        if r[b"op"]==b"\4":
            continue
        assert r[b"op"]==b"\5" and r[b"compression"]==b"none"
        assert len(x)==number(r[b"size"])
        pos=0
        n+=1
        while pos<len(x):
            s,y,pos=record(x,pos)
            if s[b"op"]==b"\7":
                assert conn[number(s[b"conn"])]==s[b"topic"]
                continue
            assert s[b"op"]==b"\2"
            chan=number(s[b"conn"])
            checked[chan]+=1
            if conn[chan] not in TOPICS:
                continue
            key=TOPICS[conn[chan]]
            streams[key].append((clock(s[b"time"]),clock(y[4:12]),number(y[:4]),joint(y,key)))
    assert n==number(header[b"chunk_count"]) and at==boundary
    assert checked==counts
    return streams


def verified(name):
    r=read(filename(name).with_suffix(".checked.json"))
    assert r["source"]==metadata()["lookup"][name]
    b=unpack(name,r["source"])
    assert hashlib.sha256(b).hexdigest()==r["sha256"]
    return b,r["sha256"]


def notes():
    rows={}
    for tag in NOTES:
        day=int(tag[-1])
        doc,_=verified(tag)
        tree=ET.fromstring(zipfile.ZipFile(io.BytesIO(doc)).read("word/document.xml"))
        table,=tree.findall(".//{*}tbl")
        cells=[["".join(c.itertext()).strip() for c in r.findall("{*}tc")] for r in table.findall("{*}tr")]
        assert len(cells)==(18 if day==3 else 39)
        for r in cells[1:]:
            k=f"{day:02d}_{int(r[0]):02d}"
            assert k not in rows
            # Don't include measured peak in any input metadata, even for day 3.
            rows[k]=dict(day=day,trial=int(r[0]),override=r[1],pad=r[2],
                        reach=r[3],orientation=r[4],panel=r[6]if day==3 else r[7])
    assert set(rows)==set(MEMBERS)
    return rows


def known_peaks():
    doc,_=verified("doc_3")
    tree=ET.fromstring(zipfile.ZipFile(io.BytesIO(doc)).read("word/document.xml"))
    rows=tree.findall(".//{*}tbl/{*}tr")
    return {f"03_{j:02d}":float("".join(r.findall("{*}tc")[5].itertext()).strip())for j,r in enumerate(rows[1:],1)}


def file(key):
    assert key in MEMBERS
    return CACHE/(key+".npz")


def check_stream(key,topic,records):
    received,stamp,seq,values=zip(*records,strict=True)
    y=np.asarray(values,"<f8")
    r=np.asarray(received,"<i8")
    s=np.asarray(stamp,"<i8")
    n=np.asarray(seq,"<i8")
    assert np.isfinite(y).all()
    raw_bad=int((np.diff(r)<0).sum())
    order=np.argsort(r,kind="stable")
    r,s,n,y=[v[order]for v in (r,s,n,y)]
    interval=np.diff(r)/1.e6
    offset=(s-r)*1.e-9
    summary=dict(record=key,topic=topic,packets=len(y),channels=y.shape[1],
          duration_s=(r[-1]-r[0])*1.e-9,median_ms=np.median(interval),p99_ms=np.quantile(interval,.99),
          max_ms=interval.max(),equal=int((interval==0).sum()),arrival_reorder=raw_bad,
          sequence_reversal=int((np.diff(n)<0).sum()),sequence_repeat=int((np.diff(n)==0).sum()),
          sequence_gap=int((np.diff(n)>1).sum()),header_backwards=int((np.diff(s)<0).sum()),
          header_gap_s=np.median(offset),header_span_ms=np.ptp(offset)*1.e3,
          content=hashlib.sha256(y.tobytes()).hexdigest())
    fields={topic:y,topic+"_time":r,topic+"_seq":n,topic+"_header":s}
    return summary,fields


def readbag(key):
    buf,digest=verified(key)
    streams=ros(buf)
    assert set(streams)==set(TOPICS.values()),(key,list(streams))
    reports=[]
    values={}
    for k in TOPICS.values():
        obs,v=check_stream(key,k,streams[k])
        reports.append(obs)
        values.update(v)
    return values,reports,digest


def extract(key):
    path=file(key)
    info=path.with_suffix(".json")
    if not info.exists():
        v,clock_rows,digest=readbag(key)
        save(path,**v)
        write(info,dict(program=source(),input=digest,content=sha(path),rows=clock_rows))
    m=read(info)
    assert m["program"]==source() and m["input"]==read(filename(key).with_suffix(".checked.json"))["sha256"]
    assert m["content"]==sha(path)
    return m


def inputs(key):
    f=file(key)
    m=read(f.with_suffix(".json"))
    assert m["content"]==sha(f) and m["program"]==source()
    return load(f)


def collect(keys,scope):
    labels=notes()
    peaks=known_peaks()
    digests={}
    streams=[]
    same=defaultdict(list)
    table=[]
    for k in keys:
        a=extract(k)
        v=inputs(k)
        streams.extend(a["rows"])
        digests[k]=a["input"]
        for r in a["rows"]:
            same[(r["topic"],r["content"])].append(k)
        low=max(v[t+"_time"][0]for t in TOPICS.values())
        high=min(v[t+"_time"][-1]for t in TOPICS.values())
        terms=dict(record=k,**labels[k],synchronized_s=(high-low)*1.e-9,
                   source=a["input"],stream=sha(file(k)))
        assert high>low
        # Only the first date is used to check candidate unit conventions.
        checks=["listed_peak","external_raw","external_centered","dominant_axis","flange_delta"]
        if k in peaks:
            def force(topic):
                x=v[topic][:,:3]
                r=v[topic+"_time"]
                first=r<r[0]+250000000
                return x,x-np.median(x[first],axis=0)
            y,delta=force("external")
            _,flange=force("flange")
            norm=lambda z:np.linalg.norm(z,axis=1).max()
            terms.update(zip(checks,[peaks[k],norm(y),norm(delta),abs(delta).max(),norm(flange)],strict=True))
        else:
            terms.update({q:""for q in checks})
        table.append(terms)
        print(k,list(r["packets"]for r in a["rows"]),flush=True)
    repeats=[dict(topic=t,records=r)for (t,h),r in same.items()if len(r)>1]
    export(ROOT/(scope+"_timing.csv"),streams)
    export(ROOT/(scope+"_files.csv"),table)
    write(ROOT/(scope+"_checked.json"),dict(records=len(table),streams=len(streams),repeated=repeats,
         input_sha256=digests,unique_inputs=len(set(digests.values())),version=source()))


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="pilot":
        collect(("03_02","04_01"),"probe")
    elif mode in ("all","after"):
        if mode=="after":
            wait_stage(sys.argv[2])
        assert read(ROOT/"verified.json")["archive"]==sha(archive.META)
        collect(list(MEMBERS),"contact")
    elif mode=="train":
        collect([k for k in MEMBERS if k.startswith("03_")],"contact_fit")
    else:
        raise ValueError(mode)
