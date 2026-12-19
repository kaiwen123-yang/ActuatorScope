"""Privileged error-source diagnostic on OPEN development data. No fitting and no rank claims."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from p15_data import WORK,OUT,ROOT,raw,engine,Observer,CUT,locked,now,record,fam,block
from p13_data import truth49

N=128
STATE={"load":(2,3),"motor":(0,1,4),"controller":(5,6,7,8,9,10),"state":tuple(range(19))}
PARAM={"gains":(0,1,2,3),"physical":(4,5,6,13,14,15),"clock_limits":(7,10,11,12),
       "mode":(8,9),"drive":(0,1,2,3,7,8,9,10,11,12),"all":tuple(range(16))}
VARIANTS=["reference",*STATE,*PARAM]


def metrics(angles,w,truth,ref):
    mu=(angles*w[:,:,None,None]).sum(1)
    err=mu-truth
    effect=err[:,1:]-err[:,:1]
    expected=(np.sqrt(((angles-ref[:,None,None])**2).mean(-1))*w[:,:,None]).sum(1)
    # Original native-ID and true-cost checks are reported separately.
    action=expected.argmin(1)
    true=np.sqrt(((truth-ref[:,None])**2).mean(-1))
    cost=true[np.arange(len(truth)),action]
    return np.stack([np.sqrt((err*err).mean(-1)).mean(1),
            np.sqrt((effect*effect).mean(-1)).mean(1),cost,cost-true.min(1),action],1)


def group(e,panel,first):
    d,u=raw(panel,first,8)
    prior=[]
    for i in range(len(u)):
        rx=d["rx"][i]
        with Observer(e,rx[:CUT],d["plan"][i],d["gain"][i],d["ref"][i],u[i],CUT,
                      signed=False,events=False) as model:
            model.prepare(0,0)
            model.update(rx[CUT:])
            f=model.features()
            prior.append((f["params"],f["state"],f["weight"],f["base"]))
    p,x,w,base=map(np.stack,zip(*prior))
    truth=truth49(d)*1000
    with np.load(block(panel,first)) as old:
        np.testing.assert_array_equal(old["truth"],truth.astype("f"))
        np.testing.assert_array_equal(old["base"],base.astype("f"))
    ref=d["ref"]*1000.
    rows=[metrics(base,w,truth,ref)]
    n=len(w)
    y0=d["rx"][:,:,0].repeat(4,0)
    for v in VARIANTS[1:]:
        params=p.copy()
        if v in STATE:
            state=x.copy()
            idx=list(STATE[v])
            state[:,:,idx]=d["cut"][:,None,idx]
        else:
            idx=list(PARAM[v])
            params[:,:,idx]=d["params"][:,None,idx]
            # Consistent cut: replay the entire command history with changed parameters.
            _,z,_=fam.simulate(fam.start(y0),params.reshape(-1,16),y0[:,None])
            state=z[:,0].reshape(n,4,19)
        data=dict(cut=state.reshape(-1,19),params=params.reshape(-1,16),
                  plan=d["plan"].repeat(4,0),gain=d["gain"].repeat(4,0))
        angles=1000*truth49(data).reshape(n,4,49,200)
        if v=="all":
            np.testing.assert_array_equal(angles,np.repeat(truth[:,None],4,1))
        rows.append(metrics(angles,w,truth,ref))
    return np.stack(rows)


def run(panel,worker):
    assert (WORK/"scores"/panel/"complete.json").exists()
    e=engine()
    folder=WORK/"privileged"/panel
    marker=folder/f"worker_{worker}"
    with locked(marker):
        for first in range(worker*8,N,16):
            file=folder/f"part_{first:04d}.npz"
            done=file.with_suffix(".done")
            tag=dict(code=fam.digest(Path(__file__)),panel=panel,first=first,exit=0)
            if done.is_file():
                assert json.loads(done.read_text())==dict(tag,sha=fam.digest(file))
                continue
            record(marker/"heartbeat.json",dict(time=now(),first=first))
            start=time.monotonic()
            result=group(e,panel,first)
            np.savez(file,values=result)
            record(done,dict(tag,sha=fam.digest(file)))
            print(panel,first+8,round(time.monotonic()-start,2),flush=True)
        record(marker/"complete.json",dict(panel=panel,worker=worker,exit=0))


def release():
    arrays={}
    for panel in ("repeat","shift"):
        parts=[]
        for first in range(0,N,8):
            f=WORK/"privileged"/panel/f"part_{first:04d}.npz"
            assert json.loads(f.with_suffix(".done").read_text())==dict(code=fam.digest(Path(__file__)),
                            panel=panel,first=first,sha=fam.digest(f),exit=0)
            with np.load(f) as z:
                parts.append(z["values"])
        arrays[panel]=np.concatenate(parts,1)
    np.savez_compressed(OUT/"p15_oracle_stats.npz",**arrays)


def score(write=False):
    from p15_tables import intervals,table
    rows=[];pairs=[]
    for panel in ("repeat","shift"):
        with np.load(OUT/"p15_oracle_stats.npz") as f:
            v=f[panel]
        with np.load(OUT/f"p15_{panel}_stats.npz") as f:
            actual=f["actual"][:1024]
        assert v.shape==(len(VARIANTS),N*8,5) and np.isfinite(v).all()
        assert abs(v[-1,:,[0,1,3]]).max()<1.e-8
        pick=v[:,:,4].astype(int)
        assert pick.min()>=0 and pick.max()<49
        np.testing.assert_allclose(actual[np.arange(N*8),pick],v[:,:,2],atol=5.e-5,rtol=0)
        for task in range(5):
            ids=np.arange(N*8)
            if task:
                ids=ids[ids//8%4==task-1]
            n=len(ids)//8
            m=v[:,ids,:4].mean(1)
            diff=(v[:,ids,:4]-v[:1,ids,:4]).reshape(len(VARIANTS),n,8,4).mean(2).transpose(1,0,2)
            limits=intervals(diff)
            for j,k in enumerate(VARIANTS):
                rows.append(dict(panel=panel,task=task,case=k,parents=n,segments=len(ids),
                    position=m[j,0],effect=m[j,1],tracking=m[j,2],regret=m[j,3],
                    above5=int((v[j,ids,3]>5).sum())))
                for col,name in enumerate(("position","effect","tracking","regret")):
                    pairs.append(dict(panel=panel,task=task,case=k,metric=name,parents=n,
                                mean=diff[:,j,col].mean(),low=limits[0,j,col],high=limits[1,j,col]))
    table("oracle_summary",rows,write)
    table("oracle_pairs",pairs,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--panel",choices=("repeat","shift"))
    cli.add_argument("--worker",type=int,choices=(0,1))
    cli.add_argument("--export",action="store_true")
    a=cli.parse_args()
    if a.panel:
        run(a.panel,a.worker)
    else:
        if a.export:
            release()
        score(a.export)
