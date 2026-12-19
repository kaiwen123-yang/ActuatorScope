"""Offline only: a shared-prefix comparison of model-internal GN4 replanning."""
import argparse
import ctypes as ct
import json
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import p15_data as data
from p15_tables import OUT,hash_file
from p16_intervene import replay
from p13_data import SelectedPlant
import p13_runtime as rt
from p14_cause_api import library,intervene,disturbance

ROOT = OUT.parent
SEED = 16000101
METHODS = ("gn4","C2","C3","C4","C3_one","C3_four")
HERE = Path(__file__).resolve().parent
SOURCE = HERE/"deploy/p16_shadow.cpp"
CACHE = ROOT/"local/p16/feedback"
SOURCES = [Path(__file__),SOURCE,HERE/"p16_intervene.py",HERE/"p15_data.py",
           rt.SOURCE,rt.LEGACY,rt.sim.SRC,HERE/"deploy/p13_data.py",HERE/"deploy/p13_runtime.py",
           HERE/"deploy/p14_cause_core.cpp",HERE/"deploy/p14_cause_api.py",
           HERE/"p13_menu_views.py",HERE/"p13_contact_menu.py",HERE/"p13_contact_precision.py"]


def config():
    return dict(root=SEED,methods=list(METHODS),cut=200,streams=[1,2,4],timed=False,
          hardware=False,source={src.name:hash_file(src) for src in SOURCES})


def engine():
    # Construct and query the planner within the same native translation unit.
    build=CACHE/hash_file(rt.SOURCE)[:16]
    with patch.object(rt,"SOURCE",SOURCE):
        e=rt.Engine(build)
    fn=e.lib.p16_score
    p,i=ct.c_void_p,ct.c_int
    fn.argtypes=[p,ct.c_double,i,p,p,i,p,p]
    fn.restype=i
    return e


def samples(pid,drive):
    s,z=[],[]
    for k in range(4):
        rng=np.random.default_rng([SEED,93,int(pid),drive,k])
        s.append(np.maximum.accumulate(np.arange(200)-rng.integers(1,4,200)))
        z.append(rng.normal(0,.15,(200,2)))
    return np.ascontiguousarray(s,dtype=np.int32),np.ascontiguousarray(z,dtype=np.float64)


def shadow(model,quant,known,s,z,mask=False):
    scores=np.empty((5,7),dtype=np.float64)
    changed=np.empty(2,dtype=np.int32)
    code=model.lib.p16_score(model.ptr,float(quant),int(known),s.ctypes.data,z.ctypes.data,
                             int(mask),scores.ctypes.data,changed.ctypes.data)
    if code or not np.isfinite(scores).all():
        raise ValueError(("shadow",code))
    if mask:
        np.testing.assert_array_equal(scores[0],scores[1])
        np.testing.assert_array_equal(scores[0],scores[2])
        assert changed.max()==0
    return scores,changed


def episode(e,d,pre,i,src,noise):
    rx,plan,gain,ref=[d[k][i] for k in ("rx","plan","gain","ref")]
    p=SelectedPlant(d,i)
    p.source=src[i]
    p.stale=np.diff(p.source,prepend=-1)==0
    p.stale[:3]=True
    p.stale[3]=False
    p.noise=noise[i]
    quant,known=rx[-1,6:]
    s,z=samples(d["parent"][i],i%8//2)
    first=rt.Observer(e,rx[:200],plan,gain,ref,pre[i],cut=200,signed=False,events=False)
    groups=[(list(range(len(METHODS))),first,p,0,rx[200:])]
    issued=np.full((len(METHODS),12),-1,np.int8)
    local=issued.copy()
    realized=np.full((len(METHODS),200),np.nan)
    pairs=np.full((len(METHODS),12,2),-1,np.int32)
    own=np.full((len(METHODS),12,5),-1,np.int8)
    n=0
    for tick,t in enumerate(range(0,200,17)):
        new=[]
        for ids,m,obj,last,received in groups:
            m.prepare(t,last)
            m.update(received)
            gn=int(m.indices[1]//7)
            local[ids,tick]=gn
            # Never expose obj, actual noise, labels or future packets to shadow().
            if i==0 and (tick in (0,1,11)):
                shadow(m,quant,known,s,z,True)
            values,changed=shadow(m,quant,known,s,z)
            n+=1
            options=values.argmin(1)
            own[ids,tick]=options
            pairs[ids,tick]=changed
            if tick==0:
                initial=values
            if tick==11:
                np.testing.assert_array_equal(options,options[0])
            by_act={}
            for j in ids:
                chosen=gn if j==0 else int(options[j-1])
                issued[j,tick]=chosen
                by_act.setdefault(chosen,[]).append(j)
            branches=[(m,obj)]+[(m.fork(),obj.fork()) for _ in range(len(by_act)-1)]
            for (act,child_ids),(child,plant) in zip(by_act.items(),branches):
                packet,y=plant.step(act)
                realized[child_ids,t:t+len(y)]=y
                if tick==11:
                    child.close()
                else:
                    new.append((child_ids,child,plant,act,packet))
        groups=new
    assert np.isfinite(realized).all() and issued.min()>=0 and issued.max()<=6
    return issued,realized,local,own,pairs,initial,n


def block(e,lib,offset):
    with patch.dict(data.SPLITS,{"p16":(SEED,128)}):
        d,pre=data.raw("p16",offset,8)
    n=len(d["parent"])
    src,noise=disturbance(d,SEED)
    start=time.monotonic()
    rows=[episode(e,d,pre,i,src,noise) for i in range(n)]
    acts,y,local,own,change,opening,nodes=map(np.stack,zip(*rows))
    spent=time.monotonic()-start
    np.testing.assert_array_equal(y,replay(d,acts))
    # Score candidates only after the complete decision paths are fixed.
    forced=np.full((n,8,12),-1,np.int8)
    forced[:,1:,0]=np.arange(7)
    future=intervene(lib,d,pre,forced,src,noise,workers=1)
    np.testing.assert_array_equal(future["y"][:,0],y[:,0])
    np.testing.assert_array_equal(future["action"][:,0],acts[:,0])
    base=np.repeat(acts[:,:1],7,1)
    base[:,:,0]=np.arange(7)
    # C0: unmodified 49-way first plan held to expiry, scored separately.
    fixed=base.copy()
    fixed[:,:,1:]=(future["policy"][:,0,0]%7)[:,None,None]
    # C5: an actual first packet sequence and fresh GN4 plan, held to expiry.
    once=base.copy()
    pairs=future["policy"][:,1:,1]
    once[:,:,1]=pairs//7
    once[:,:,2:]=(pairs%7)[:,:,None]
    def rms(seq):
        return 1000*np.sqrt(((seq-d["ref"][:,None])**2).mean(-1))
    score=rms(y)
    q=future["cost"][:,1:]
    np.testing.assert_allclose(q[np.arange(n),acts[:,0,0]],score[:,0],rtol=0,atol=1.e-9)
    print("offset",offset,"simulation_seconds",round(spent,3),"nodes",int(nodes.sum()),flush=True)
    return dict(acts=acts,tracking=score,local=local,choices=own,changes=change,opening=opening,
                q=q,follow=rms(replay(d,base)),once=rms(replay(d,once)),
                fixed=rms(replay(d,fixed))[np.arange(n),acts[:,0,0]],nodes=nodes)


def run(pilot):
    cfg=config()
    e=engine()
    lib=library(CACHE/"check")
    records=[]
    for start in range(0,8 if pilot else 32,8):
        path=CACHE/f"case_{start}.npz"
        meta=path.with_suffix(".json")
        if path.exists():
            assert json.loads(meta.read_text())==dict(cfg=cfg,start=start,sha=hash_file(path))
        else:
            x=block(e,lib,start)
            np.savez_compressed(path,**x)
            meta.write_text(json.dumps(dict(cfg=cfg,start=start,sha=hash_file(path))))
        with np.load(path,allow_pickle=False) as f:
            records.append({k:f[k] for k in f.files})
    if not pilot:
        out=OUT/"p16_shadow.npz"
        np.savez_compressed(out,**{k:np.concatenate([row[k] for row in records]) for k in records[0]})
        receipt=dict(config=cfg,sha=hash_file(out),parents=32,replay=True)
        out.with_suffix(".json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--pilot",action="store_true")
    run(cli.parse_args().pilot)
