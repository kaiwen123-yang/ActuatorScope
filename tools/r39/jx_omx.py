"""NAD development data only. Evaluation rows are never used for normalization or fitting."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import yaml
from mx_flow import DIR,TOP,digest,Task,verify,result,dep,verify_graph
import base39
from base39 import export
from records38 import PUBLIC,check_public
from force38 import jacobian, inverse
from core38 import save
from collections import Counter

PIN="3926da3d8631fbe7d7f42ac6f6d116608a001d03"
UP_DIR=DIR.parent/"jx/official"
MIRROR=PUBLIC/"NAD"
SOURCE=UP_DIR/"configs/force_sensor.yaml"
DIGEST="edceee654507303227c2247217bf643aa316103e0b8b32b6df45c32c603b3776"
OMX_FILES=("base39.py","jx_omx.py",TOP/"tools/r38/force38.py",TOP/"tools/r38/records38.py",
        TOP/"tools/r38/core38.py",SOURCE,UP_DIR/"pin.tsv",PUBLIC/"SHA256SUMS")
OMX_SEEDS=(42201,42202,42203)
OO=("raw","informed","project","linked","linked_noenv")
OMX_STEPS=3200
OMX_BATCH=384

def git_digest(path):
    data=path.read_bytes()
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()

def manifest():
    assert git_digest(SOURCE)=="0667fe9399587dfb1f5a87850a976967cee5839c"
    doc=yaml.safe_load(SOURCE.read_text())
    records=doc["datasets"]+doc["val_datasets"]
    assert len(doc["datasets"])==96 and len(doc["val_datasets"])==12 and len(set(records))==108
    assert all("/"+("train"if j<96 else "validation")+"/"in r and r.startswith("data/force_sensor/")and ".."not in r for j,r in enumerate(records))
    return records

def audit_data():
    meta=check_public()
    original={s[0]:(int(s[1]),s[2])for s in csv.reader((UP_DIR/"pin.tsv").open(),delimiter="\t")}
    files=manifest();seen=set()
    for key in files:
        p=MIRROR/key
        assert (p.stat().st_size,git_digest(p))==original["NeuralActuator/"+key]
        chk=digest(p)
        assert chk==meta["NAD/"+key] and chk not in seen
        seen.add(chk)
    return len(seen)

def read_omx(r):
    path=MIRROR/r
    assert "/test/"not in r
    raw=np.genfromtxt(path,delimiter=",",names=True,dtype=np.float64,encoding="utf8")
    def axes(prefix,count=5):
        return np.column_stack([raw[prefix+str(i+1)]for i in range(count)])
    target,pos,grip=axes("goal_pos"),axes("pos",4),raw["aperture"]
    ideal=raw["goal_aperture"]
    # Order and units of the released current-frame interface.
    u=np.column_stack([target,pos,grip,axes("current"),axes("vel"),axes("volts"),axes("temp"),
                    ideal,target[:,:4]-pos,ideal-grip])
    force=np.column_stack([raw["force_"+k]for k in "xyz"])
    ref=path.parent.parent.name.endswith("_ref")
    assert ((force==-999).all()if ref else (force!=-999).all())
    assert np.isfinite(u).all()and np.isfinite(force).all()and u.shape[1]==36
    assert (np.diff(raw["timestamp"])>0.).all()
    return u[:-1].astype("f"),force[:-1],ref

def pack_omx():
    cells=[];labels=[];identity=[];free=[];period=[];files=manifest()
    for i,r in enumerate(files):
        a,f,ref=read_omx(r)
        cells.append(a)
        labels.append(f.astype("d"))
        identity.append(np.full(len(a),i))
        free.append(np.full(len(a),ref))
        period.append(np.arange(len(a)))
    obs=np.vstack(cells);y=np.vstack(labels);rec=np.concatenate(identity)
    marker=np.concatenate(free);k=np.concatenate(period)
    J=jacobian(obs[:,5:9].astype(float))
    P=inverse(obs[:,5:9].astype(float))
    assert len(set(rec))==108
    assert (y[marker]==-999).all()
    stats=dict(x=obs,J=J.astype("f"),P=P.astype("f"),rec=rec,at=k)
    return stats,dict(force=y,free=marker)

def validation_arrays():
    p=verify(DIR/"jxomxdata/prepare")
    with np.load(p/"sensors.npz")as d:
        return {k:d[k][d["rec"]>=96]for k in d}

def get_split(part):
    p=verify(DIR/"jxomxdata/prepare")
    assert part in ("train","dev")
    with np.load(p/"sensors.npz")as d:
        take=(d["rec"]<96)if part=="train"else(d["rec"]>=96)
        a={k:d[k][take]for k in d}
    with np.load(p/(part+".npz"))as d:z=dict(d)
    assert len(a["x"])==len(z["force"])
    return a,z

def mapped(d):
    extra=np.concatenate([d["J"].reshape(len(d["J"]),12),d["P"].reshape(len(d["P"]),12)],axis=1)
    return np.column_stack((d["x"],extra)).astype("f")

def center(x,scales=None):
    if scales is None:
        offset=x.astype(float).mean(0);std=x.astype(float).std(0)
        scales=(offset,np.where(std<1.e-5,np.inf,std))
    return ((x-scales[0])/scales[1]).clip(-8.,8.).astype("f"),scales

def nine(d,x):
    n=len(x);idx=np.arange(n)[:,None]-np.arange(8,-1,-1)
    valid=idx>=np.arange(n)[:,None]-d["at"][:,None]
    safe=np.where(valid,idx,0)
    assert np.all(d["rec"][safe][valid]==np.broadcast_to(d["rec"][:,None],safe.shape)[valid])
    return x[safe]*valid[...,None]
