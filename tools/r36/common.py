"""AS-R36B offline development. The run directory is always outside versioned output."""
from pathlib import Path
import hashlib, json, os, time
import numpy as np

TOP = Path(__file__).resolve().parents[2]
RUN = Path(os.environ["RUN"]).resolve()
SRC = Path(os.environ.get("SRC",RUN.parent)).resolve()
DATA = RUN/"data"
OUT = RUN/"exports"
CFG = json.loads((TOP/"config/r36.json").read_text())
SEEDS = CFG["seeds"]
for d in (DATA,OUT,RUN/"logs",RUN/"state",RUN/"models",RUN/"tmp"):
    d.mkdir(exist_ok=True,parents=True)

def sha(f):
    with Path(f).open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()

def check(ok,name):
    if not ok:
        raise ValueError(name)

def verify():
    check(CFG["version"]=="AS-R36B" and CFG["offline_only"] and not CFG["sealed"] and not CFG["hardware"],"research scope")
    for name,digest in CFG["sha256"].items():
        check(sha(TOP/name)==digest,name)

def write(path,data):
    path=Path(path)
    tmp=path.with_name(path.name+f".{os.getpid()}.part")
    tmp.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def save(path,**arrays):
    tmp=path.with_suffix(f'.{os.getpid()}.part')
    with tmp.open("wb") as f:np.savez(f,**arrays)
    tmp.replace(path)

def report(name,**metrics):
    verify()
    obj=dict(scope="development_only",design=CFG["version"],hardware=False,sealed=False,**metrics)
    write(OUT/(name+".json"),obj)
    print("DONE",name,sha(OUT/(name+".json")),flush=True)

def stats(x):
    return [float(i) for i in np.percentile(x,[0,50,95,100])]

def windows(t,q,current,u,valid,seg,dtmax,command,dt):
    """At submission use only the last 12 observed points and the new command."""
    n=len(t);check(q.shape==current.shape==u.shape,"signal shape")
    ix=np.arange(12,n);ids=ix[:,None]+np.arange(-12,1)
    ok=valid[ids].all(1)&(seg[ids[:,0]]==seg[ids[:,-1]])
    gap=np.diff(t[ids],axis=1)
    ok&=(gap>0).all(1)&(gap<=dtmax).all(1)
    ok&=(t[ix-1]<=command[ix])&(command[ix]<t[ix])
    idx=ids[ok]
    # Last-command residuals and backward differences. Next dt is nominal, never measured in the future.
    qh,ih,uh=[a[idx[:,:-1]] for a in (q,current,u)]
    a=idx[:,-1]
    move=np.diff(qh,axis=1,prepend=qh[:,:1])
    changes=np.diff(uh,axis=1,prepend=uh[:,:1])
    rel=qh-qh[:,-1:]
    times=np.diff(t[idx[:,:-1]],axis=1,prepend=t[idx[:,:1]])
    x=np.stack([move,uh-qh,changes,ih,np.diff(ih,axis=1,prepend=ih[:,:1]),rel,
                np.broadcast_to(times[...,None],move.shape)],-1)
    action=np.stack([u[a]-qh[:,-1],u[a]-uh[:,-1],ih[:,-1],np.full_like(u[a],dt)],-1)
    target=np.stack([q[a]-u[a],current[a]-ih[:,-1]],-1)
    return (x.transpose(0,2,1,3).astype("f"),action.astype("f"),target.astype("f"),a)
