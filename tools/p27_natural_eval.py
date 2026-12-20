"""Fixed, bounded use of a 108-class history posterior inside an eight-path world model."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from p19_bench import digest,store_json
from p26_model import batch,slice_data,tensor,altered,plain_integrate
import p26_core as core
from p27_natural import MODES,CODE,bank,histories,classes,signature,rec,Recognizer
from p27_eval import load,simulate,mean,history,SEEDS,VIEWS

ROOTS={"new":27122101,"follow":27122103}
RES=Path(__file__).resolve().parents[1]/"results"
NAMES=["vote","vote_plain","vote_responses","vote_events","vote_delay","vote_shift",
       "joint","joint_events","joint_delay"]
CLASSIFIERS=[*MODES,"shift"]


def init(x,d):
    folder=d/"private/natural"
    src=json.loads((folder/"inputs.json").read_text())
    assert src["source"]==signature(x) and src["code"]==CODE
    receipts=[];nets=[]
    for s in SEEDS:
        part={k:load(x,d,s,k)[0] for k in ("vote","joint")}
        for k in MODES:
            f=folder/f"{k}_{s}.pt"
            r=json.loads(f.with_suffix(".json").read_text())
            assert (r["mode"],r["seed"],r["code"],r["sha"])==(k,s,CODE,digest(f))
            assert r["trace"][-1][0]==768 and r["inputs"]==digest(folder/"inputs.json")
            net=Recognizer(k)
            net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
            part[k]=net.eval()
            receipts.append(r)
        nets.append(part)
    return nets,receipts


def bounded(w,logits):
    v=w*np.exp(np.maximum(-1.,.25*(logits-logits.max(1,keepdims=True))))
    return v/v.sum(1,keepdims=True)


def classify(rx,params,nets):
    x,u=histories(rx)
    unique,ix=np.unique(u,axis=0,return_inverse=True)
    lookup=bank(unique)[torch.from_numpy(ix)]
    keys=classes(torch.from_numpy(params[:,:,[7,10,11,12]]))
    values={}
    for k in CLASSIFIERS:
        z=nets["events" if k=="shift" else k](x,lookup,shift=k=="shift")
        values[k]=z
    scores={k:torch.gather(z.flatten(1),1,keys).double().numpy() for k,z in values.items()}
    timing=values["events"].reshape(len(x),4,27).logsumexp(2)
    scores["delay"]=torch.gather(timing,1,keys//27).double().numpy()
    return values,scores


@torch.inference_mode()
def predict(d,root,a,models):
    z=simulate(d,a,1)
    h=history(dict(a,hist=z["hist"]))
    actions=tensor(z["action"])
    raw=z["pilot"]
    prior=h["prior"].double().numpy()
    prior/=prior.sum(1,keepdims=True)
    ref=mean(prior,raw)[...,0]
    params=np.concatenate([a["p"],a["extra"]],1)
    results=[]
    for nets in models:
        logs,scores=classify(a["rx"],params,nets)
        output={}
        for k in ("vote","joint"):
            post,update,g=nets[k](h,actions)
            w=post.double().numpy()
            w/=w.sum(1,keepdims=True)
            gate=g.double().numpy()
            paths=raw
            if k=="joint":
                p=altered(a["extra"],update.numpy())
                paths=np.concatenate([raw[:,:4],plain_integrate(root,a,p)],1)
            for suffix in (["","plain","responses","events","delay","shift"] if k=="vote"
                           else ["","events","delay"]):
                w1=bounded(w,scores[suffix]) if suffix else w
                y=ref+gate*(mean(w1,paths)[...,0]-ref)
                index=np.mean((y-a["ref"][:,None])**2,-1).argmin(1)
                output[k+("_"+suffix if suffix else "")]=(y,index,.5*np.abs(w-w1).sum(1))
        results.append((logs,output))
    return results


def measure(pred,lab):
    theta=torch.from_numpy(lab["theta"][:,2:])
    target=classes(theta)
    ids=[];actions=[];picks=[]
    for logs,output in pred:
        classes_result=[]
        for k in CLASSIFIERS:
            z=logs[k]
            out=(z.logsumexp(2).reshape(-1,4,3),z.logsumexp(1).reshape(-1,3,3))
            classes_result.append(np.column_stack([rec.error(out,theta),
                (z.flatten(1).argmax(1)!=target).numpy(),-z.flatten(1)[torch.arange(len(z)),target].numpy()]))
        ids.append(np.stack(classes_result))
        metrics=[];idx=[]
        for name in NAMES:
            y,j,change=output[name]
            err=1000.*(y-lab["y"][...,0])
            delta=err[:,1:]-err[:,:1]
            regret=lab["score"][np.arange(len(j)),j]-lab["score"].min(1)
            metrics.append(np.column_stack([np.sqrt((delta**2).mean((1,2))),
                  np.sqrt((err**2).mean((1,2))),regret,change]))
            idx.append(j)
        actions.append(np.stack(metrics));picks.append(np.stack(idx))
    return np.stack(ids),np.stack(actions),np.stack(picks)


def one(job):
    x,d,group,view,start=job
    rec.configure(5101);core.ROOTS["fresh"]=ROOTS[group]
    root=d/group/view
    nets,receipts=init(x,d)
    rows=[]
    for j in range(start,start+128,32):
        a=batch(root,"fresh",j)
        pred=[predict(d,root,slice_data(a,slice(k,k+16)),nets) for k in range(0,256,16)]
        lab=core.labels(root,"fresh",j)
        rows.extend(measure(v,slice_data(lab,slice(i*16,i*16+16))) for i,v in enumerate(pred))
        print(group,view,j,flush=True)
    return [np.concatenate(r,axis=2) for r in zip(*rows)],receipts


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("x",type=Path);p.add_argument("d",type=Path);p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    jobs=[(a.x,a.d,k,v,j) for k in ROOTS for v in VIEWS for j in (0,128)]
    with ProcessPoolExecutor(a.jobs) as pool:
        result=list(pool.map(one,jobs))
    assert all(r[1]==result[0][1] for r in result)
    packed={}
    for idx,k in enumerate(("identity","metrics","picks")):
        v=np.stack([np.concatenate([result[j][0][idx],result[j+1][0][idx]],2) for j in range(0,8,2)])
        packed[k]=v.astype("u1" if k=="picks" else "f")
    file=a.d/"diagnostic"/"p27_natural.npz"
    assert not file.exists()
    np.savez_compressed(file,**packed)
    store_json(file.with_suffix(".json"),dict(sha=digest(file),code={**CODE,Path(__file__).name:digest(Path(__file__))},
        roots=ROOTS,panels=[k+"_"+v for k in ROOTS for v in VIEWS],seeds=list(SEEDS),train=19122001,
        methods=NAMES,classifiers=CLASSIFIERS,metrics=["dq","angle","regret","tv"],hardware=False,
        fields=[*rec.METRICS,"map_wrong","nll_joint"],fits=result[0][1],
        sources={k:digest(RES/f"p27_{k}.json") for k in ("results","follow","order")}))
    print("PASS shared posterior, held frozen at all candidate times")
