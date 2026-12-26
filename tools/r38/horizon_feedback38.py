"""Separate response, command-feedback, quantization and horizon effects on seen N development roots."""
import csv
import sys
import numpy as np
import torch as t
from core38 import D,DOC,SEEDS,checked,load,save,sha,read,write,signed
from latent_data38 import N,FORECAST
from latent_predict38 import network,old,STORE,SCORE,signature,snapshot,file,tensor,setup
from horizon_data38 import T
import laws37
from closed38 import export

DOMAIN=T/"stage"
MODELS=("belief","point","neural")
TAGS=(*MODELS,"neural_raw")


def neural(net,state,prev,y,ref,offsets,coeff,raw,forced=None):
    """No unquantized observation enters the controller. Only the internal GRU update can vary."""
    n,k,h=offsets.shape
    hidden=net.neural_init(*state,y).repeat_interleave(k,0)
    observed=y[:,None].expand(-1,k,-1)
    prior=observed
    previous=prev[:,None].expand(-1,k)
    mem=t.zeros_like(previous)
    states=[]
    for j in range(h):
        if forced is None:
            u,mem=laws37.action(observed,ref[:,j,None],mem,previous,coeff[None],offsets[:,:,j])
        else:
            u=forced[:,:,j]
        hidden,v=net.neural_advance(hidden,u.reshape(-1),prior.reshape(-1,3))
        v=v.view(n,k,6)
        observed=(v[:,:,:3]/net.resolution).round()*net.resolution
        prior=v[:,:,:3] if raw else observed
        states.append(t.cat([u[...,None],v],-1))
        previous=u
    return t.stack(states,2)


def load_data(tag):
    # No teacher fields. Data from the eight previously scored N roots are reused intentionally.
    b=old.inputs(tag)
    return [{k:v[j:j+256]for k,v in b.items()}for j in range(0,len(b["cmd"]),256)]


def start(m,net,b):
    s=snapshot(m,net,b["cmd"],b["packet"],b)
    ref=tensor(b["ref"])
    y=tensor(b["packet"][:,-1])
    prev=tensor(b["cmd"][:,-1])
    coef=laws37.config(old.HELD,y.device)
    return (s,prev,y,ref,ref.new_zeros((len(ref),len(coef),50)),coef)


@t.inference_mode()
def lock():
    setup()
    recorded={}
    for seed in SEEDS:
        model=network("neural",seed)
        for tag in FORECAST:
            all_y=[]
            for b in load_data(tag):
                args=start("neural",model,b)
                legacy=neural(model,*args,False)
                raw=neural(model,*args,True)
                _,match=model.control(*args[0],*args[1:])
                t.testing.assert_close(legacy,match[:,:,0],atol=0.,rtol=0.)
                t.testing.assert_close(raw[:,:,0],legacy[:,:,0],atol=0.,rtol=0.)
                all_y.append(raw.cpu().numpy())
            p=DOMAIN/f"neural_raw_{tag}_{seed}.npz"
            save(p,sequence=np.concatenate(all_y))
            recorded[p.name]=sha(p)
        print("frozen raw",seed,flush=True)
    write(DOMAIN/"quantization.json",dict(files=recorded,source=signed(__file__),original=sha(STORE/"locked.json")))


def moments(y,pred,teacher):
    stats={}
    for i,name,scale in [(4,"q_mrad",1000.),(5,"shaft_Nm",1.)]:
        a=(teacher[...,i-1].astype("d")-y[...,i])*scale
        b=(pred[...,i].astype("d")-teacher[...,i-1].astype("d"))*scale
        c=(pred[...,i].astype("d")-y[...,i])*scale
        for window,sl in [("early",slice(0,10)),("late",slice(10,50)),("all",slice(None))]:
            means=lambda x:x[:,:,sl].mean(-1)
            response=means(a*a)
            control=means(b*b)
            mixed=means(2.*a*b)
            full=means(c*c)
            np.testing.assert_allclose(response+control+mixed,full,atol=1.e-9,rtol=1.e-10)
            fields=dict(response_mse=response.mean(),feedback_mse=control.mean(),
                          cross=mixed.mean(),total_mse=full.mean(),mean_rms=np.sqrt(full).mean(),
                          same_commands_mean_rms=np.sqrt(response).mean())
            stats[name,window]=fields
    return stats


@t.inference_mode()
def score():
    setup()
    raw=read(DOMAIN/"quantization.json")
    assert raw["source"]==signed(__file__) and sha(STORE/"locked.json")==raw["original"]
    locked=read(STORE/"locked.json")
    rows=[]
    for tag in FORECAST:
        data=load_data(tag)
        truth=SCORE/(tag+".npz")
        assert sha(truth)==read(truth.with_suffix(".json"))["sha"]
        y=load(truth,"sequence")["sequence"]
        for seed in SEEDS:
            for m in MODELS:
                manifest=STORE/f"{m}_{seed}.json"
                source=file(m,seed,tag)
                assert sha(manifest)==locked["predictors"][manifest.stem]
                assert sha(source)==read(manifest)["files"][tag][0]
                assert read(manifest)["source"]==signature(m,seed)
                model=network(m,seed)
                pieces={m:[]}
                if m=="neural":
                    pieces["neural_raw"]=[]
                for j,b in enumerate(data):
                    args=start(m,model,b)
                    s,prev,sensed=args[:3]
                    u=tensor(y[j*256:(j+1)*256,:,:,0])
                    w,worlds=model.given(*s,prev,sensed,u)
                    given=(worlds*w[:,None,:,None,None]).sum(2)
                    if m=="neural":
                        unrounded=neural(model,*args,True,u)[...,1:]
                        t.testing.assert_close(given,unrounded,rtol=0.,atol=0.)
                        pieces["neural_raw"].append(given.cpu().numpy())
                        given=neural(model,*args,False,u)[...,1:]
                    pieces[m].append(given.cpu().numpy())
                for method,same in pieces.items():
                    p=source if method==m else DOMAIN/f"neural_raw_{tag}_{seed}.npz"
                    if method!=m:
                        assert sha(p)==raw["files"][p.name]
                    series=load(p,"sequence")["sequence"]
                    forced=np.concatenate(same)
                    for (kind,window),values in moments(y,series,forced).items():
                        rows.append(dict(group=tag,method=method,seed=seed,parents=len(y)//2,
                                       metric=kind,window=window,**values))
        print(tag,len(rows),flush=True)
    assert len(rows)==576
    export(T/"results/feedback.csv",rows)
    write(T/"results/feedback.json",dict(files=sha(DOMAIN/"quantization.json"),rows=len(rows),
          result=sha(T/"results/feedback.csv"),source=sha(__file__)))


if __name__=="__main__":
    lock()
    score()
