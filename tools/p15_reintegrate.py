"""Secondary mechanistic intervention: route trained posterior corrections through the ODE."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from p15_data import WORK,ROOT,raw,engine,read,Observer,CUT,locked,now,record,fam
from p13_data import truth49

N=32
KEYS=[f"long_{s}_{k}_5101" for s in ("1440k","14400k") for k in ("fork","plain","gru")]
PLANS={"unchanged":(0.,0.),"quarter":(.25,.25),"state":(1.,0.),"parameters":(0.,1.),"both":(1.,1.)}
AXES=[0,1,2,3,4,5,6,10,13,15]
DELTA=[11,12,13,14,15,16,17,18,21,23]
LOW=[16.8,.39,51.,1.701,.0033,110.,0.,.16,-.30,.60]
HIGH=[39.2,.91,119.,3.969,.0087,320.,.0018,1.,.30,1.4]
SCALES=[28.,.65,85.,2.835,.006,210.,.001,1.,.3,1.]


def predict(panel):
    import torch
    from fork.p15_world import SCALE
    from p15_collection import members,restore
    from p15_train import prepare
    from itertools import islice
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    dest=WORK/"reintegration"/panel
    lock=json.loads((WORK/"evaluation.lock").read_text())
    with torch.inference_mode(),locked(dest):
        blocks=[prepare(v)[0] for v in islice(read(panel),N//8)]
        for name in KEYS:
            model,info=restore(members()[name])
            assert info["checkpoint"]==lock["models"][name]["checkpoint"]
            draws=[]
            for x in blocks:
                latent,_,w,*_=model.identify(x)
                res=(latent-x["init"]).cpu().numpy()
                draws.append((res,w.cpu().numpy()))
            deltas,w=map(np.concatenate,zip(*draws))
            assert np.isfinite(deltas).all()
            dz=deltas[...,:11]*np.array(SCALE)
            dp=deltas[...,DELTA]*np.array(SCALES)
            np.savez(dest/(name+".npz"),state=dz,params=dp,w=w)
        record(dest/"estimates.done",dict(panel=panel,exit=0,files={
               k:fam.digest(dest/(k+".npz")) for k in KEYS}))


def propagate(d,state,param):
    n=len(state)*4
    inp=dict(cut=state.reshape(n,19),params=param.reshape(n,16),
             plan=d["plan"].repeat(4,0),gain=d["gain"].repeat(4,0))
    return 1000*truth49(inp).reshape(len(state),4,49,200)


def score(pred,y,ref,w):
    w=w/w.sum(1,keepdims=True)
    q=(pred*w[:,:,None,None]).sum(1)
    e=q-y
    gap=e[:,1:]-e[:,:1]
    bill=np.sqrt(((pred-ref[:,None,None])**2).mean(-1))
    pick=(bill*w[:,:,None]).sum(1).argmin(1)
    labels=np.sqrt(((y-ref[:,None])**2).mean(-1))
    selected=labels[np.arange(len(y)),pick]
    return np.stack((np.sqrt((e**2).mean(-1)).mean(-1),np.sqrt((gap**2).mean(-1)).mean(-1),
                   selected,selected-labels.min(1),pick),1)


def integrate(panel):
    folder=WORK/"reintegration"/panel
    receipt=json.loads((folder/"estimates.done").read_text())
    assert receipt["panel"]==panel and receipt["exit"]==0
    e=engine()
    with locked(folder):
        for j in range(N//8):
            out=folder/f"out_{j}.npz"
            tag=dict(code=fam.digest(Path(__file__)),part=j,receipt=receipt,exit=0)
            if out.with_suffix(".done").exists():
                assert json.loads(out.with_suffix(".done").read_text())==dict(tag,sha=fam.digest(out))
                continue
            t=time.monotonic()
            record(folder/"heartbeat.json",dict(part=j,updated=now()))
            d,pre=raw(panel,j*8,8)
            simulated=[]
            for i in range(64):
                rx=d["rx"][i]
                with Observer(e,rx[:CUT],d["plan"][i],d["gain"][i],d["ref"][i],pre[i],CUT,
                              signed=False,events=False) as obs:
                    obs.prepare(0,0)
                    obs.update(rx[CUT:])
                    f=obs.features()
                    simulated.append([f[k] for k in ("params","state","weight","base")])
            p,s,w,base=map(np.stack,zip(*simulated))
            # Prior must be identical before the effect of a learned change is measured.
            with np.load(WORK/"data"/panel/f"part_{8*j:04d}.npz") as f:
                for key,val in zip(("params","state","weight","base"),(p,s,w,base)):
                    np.testing.assert_array_equal(val.astype("f"),f[key])
                y=f["truth"].astype(float)
            np.testing.assert_array_equal(propagate(d,s,p),base)
            ref=d["ref"]*1000
            stats=[];clipping=[]
            for name in KEYS:
                path=folder/(name+".npz")
                assert fam.digest(path)==receipt["files"][name]
                sl=slice(j*64,(j+1)*64)
                with np.load(path,allow_pickle=False) as z:
                    dz,dp,new=[z[k][sl] for k in ("state","params","w")]
                for mode,(cs,cp) in PLANS.items():
                    updated=s.copy()
                    if cs:
                        updated[:,:,:11]+=cs*dz
                        updated[:,:,5]=np.where(p[:,:,8]==0.,0.,updated[:,:,5])
                        updated[:,:,8]=np.maximum(0.,updated[:,:,8])
                    np.testing.assert_array_equal(updated[:,:,11:],s[:,:,11:])
                    coeff=p.copy()
                    proposals=p[:,:,AXES]+cp*dp
                    if cp:
                        coeff[:,:,AXES]=np.clip(proposals,LOW,HIGH)
                    clipping.append(int((proposals!=coeff[:,:,AXES]).sum()))
                    np.testing.assert_array_equal(coeff[:,:,7:10],p[:,:,7:10])
                    pred=base if mode=="unchanged" else propagate(d,updated,coeff)
                    for weights in (w,new.astype(float)):
                        stats.append(score(pred,y,ref,weights))
            np.savez(out,values=np.asarray(stats),clipped=np.asarray(clipping))
            record(out.with_suffix(".done"),dict(tag,sha=fam.digest(out)))
            print(panel,j,round(time.monotonic()-t,2),"seconds",flush=True)
        record(folder/"complete.json",dict(config=receipt,exit=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=("estimate","simulate"))
    cli.add_argument("panel",choices=("repeat","shift"))
    args=cli.parse_args()
    (predict if args.phase=="estimate" else integrate)(args.panel)
