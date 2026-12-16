"""Rolling P13N ablation with identical physics, one executed path per method.
This runner measures added CPU latency. It does not simulate real-time success.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns as clock
import numpy as np
import torch
from p13_views import CUT,WORK,Engine,Observer,visible,fam,signature
from p13_data import SelectedPlant
from p11_dag import locked,record,now
from p13_net_io import restore
from fork.p13_model import encode_inputs,costs

NETS = ("projected","content","static","gru")
METHODS = ("gn","signed","consensus",*NETS)
N = len(METHODS)
SEED = 5101
TICKS = tuple(range(0,200,17))
FIELDS = ("rx","A","B","innovation","base","events","weight")


def inputs(panel,n):
    if panel=="V":
        d = {k:v[:8*n] for k,v in fam.load("validation",True).items()}
        orders = visible("validation")[1][:8*n]
    else:
        from p13_transfer import pack
        d,orders = pack(512,n)
    np.testing.assert_array_equal(d["parent"],np.repeat(np.arange(512,512+n),8))
    np.testing.assert_array_equal(orders,d["rx"][:,CUT:,0])
    return d,orders


def intervention(model,rx,target,active,nets,rng):
    start = clock()
    model.update(rx)
    stop = clock()
    raw,signed = map(int,model.indices[1:])
    choice = {0:raw,1:signed}
    extra = {}
    if any(i>=2 for i in active):
        f = model.features()
        good = (f["cost"][:,signed]<f["cost"][:,raw]).sum()
        choice[2] = signed if good>=3 else raw
    if any(i>=3 for i in active):
        ref = torch.as_tensor(target[None],dtype=torch.float32)
        x = encode_inputs({k:torch.as_tensor(f[k][None],dtype=torch.float32) for k in FIELDS})
        setup = clock()-stop
        for i in rng.permutation([j for j in active if j>=3]):
            begin = clock()
            delta,w = nets[METHODS[i]](*x)
            value = costs(x[2],delta,w,ref)
            choice[i] = int(value.argmin())
            extra[i] = setup+clock()-begin
    return [(i,choice[i],extra.get(i,0),stop-start) for i in active]


def episode(engine,d,i,committed,nets):
    obs = Observer(engine,d["rx"][i,:CUT],d["plan"][i],d["gain"][i],d["ref"][i],committed,cut=CUT)
    groups = [(list(range(N)),obs,SelectedPlant(d,i),0,d["rx"][i,CUT:])]
    actions = np.full((N,12),-1,np.int8)
    late = np.zeros((N,12,2),np.int64)
    y = np.full((N,200),np.nan)
    rng = np.random.default_rng([13121691,i])
    for k,t in enumerate(TICKS):
        new = []
        target = d["ref"][i,np.minimum(199,np.arange(200)+t)]*1000.
        for ids,m,p,last,rx in groups:
            m.prepare(t,last)
            branch = {}
            for j,pair,dt,update in intervention(m,rx,target,ids,nets,rng):
                actions[j,k]=pair
                late[j,k]=[update,dt]
                branch.setdefault(pair//7,[]).append(j)
            forks = [(m,p)]+[(m.fork(),p.fork()) for _ in range(len(branch)-1)]
            for (act,ind),(child,plant) in zip(branch.items(),forks):
                packet,z = plant.step(act)
                y[ind,t:t+len(z)] = z
                if k==11:
                    child.close()
                else:
                    new.append((ind,child,plant,act,packet))
        groups = new
    assert np.isfinite(y).all() and actions.min()>=0 and actions.max()<49
    return actions,late,y


def verify(d,offset,actions,y):
    # Independent replay, batched over history and method, without the selector.
    n=len(actions)
    params,cut,plan,gain = [np.repeat(d[k][offset:offset+n],N,axis=0) for k in ("params","cut","plan","gain")]
    idx=np.arange(n*N)
    for k,t in enumerate(TICKS):
        a=actions[:,:,k].ravel()//7
        pred,end,_=fam.simulate(cut,params,plan[idx,a,t:t+17][:,None],gain[idx,a,None])
        np.testing.assert_array_equal(pred[:,0],y.reshape(n*N,200)[:,t:t+17])
        cut=end[:,0]


@torch.inference_mode()
def run(panel,pilot):
    torch.set_num_threads(1)
    folder=WORK/"rolling"/panel
    n=4 if pilot else 128
    with locked(folder):
        nets={}
        base=Path(__file__).parent
        sources=(Path(__file__),base/"p13_net_io.py",base/"p13_transfer.py",base/"p13_contact.py")
        sig=dict(code={**signature(),**{p.name:fam.digest(p) for p in sources}},seed=SEED,
                 panel=panel,nets={},methods=list(METHODS),cut=CUT,real_time=False,hardware=False)
        for k in NETS:
            nets[k],meta,_=restore(k,SEED)
            sig["nets"][k]=meta["hashes"]["last.pt"]
        engine=Engine(WORK/"roll_build")
        fam._LIB=engine.lib.rollout
        d,known=inputs(panel,n)
        for off in range(0,8*n,32):
            part=folder/f"part_{off:04d}.npz"
            marker=part.with_suffix(".done")
            if marker.is_file():
                assert json.loads(marker.read_text())==dict(config=sig,begin=off,output=fam.digest(part),exit=0)
                with np.load(part) as x:
                    verify(d,off,x["actions"],x["y"])
                continue
            record(folder/"heartbeat.json",dict(begin=off,panel=panel,updated=now()))
            start=clock()
            arrays=[episode(engine,d,i,known[i],nets) for i in range(off,off+32)]
            a,late,y=map(np.stack,zip(*arrays))
            verify(d,off,a,y)
            ref=d["ref"][off:off+len(a)]
            rms=np.sqrt(((y-ref[:,None])**2).mean(-1))*1000
            assert np.isfinite(rms).all()
            np.savez(part,actions=a,late=late,y=y,ref=ref,rms=rms)
            record(marker,dict(config=sig,begin=off,output=fam.digest(part),exit=0))
            print(panel,off+32,round((clock()-start)/1e9,2),rms.mean(0).round(4),flush=True)
        record(folder/("pilot.done" if pilot else "final.done"),dict(config=sig,parents=n,exit=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("panel",choices=("V","H"))
    cli.add_argument("--pilot",action="store_true")
    args=cli.parse_args()
    run(args.panel,args.pilot)
