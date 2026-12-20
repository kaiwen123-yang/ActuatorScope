"""Exploratory gating controls. Same encoder initialization and budget as P21F."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import p21_train as t
from fork.p21_model import Actuator
from p21_eval import measures
from p21_data import FEATURES,read
from p19_bench import store_json,digest,require

EXTRA=("no_gate","no_bias","unprojected","shift","average","rotated","gru_gate","gru_both")


def gate(info):
    e=torch.log1p(info.mean(-1))
    return e/(1.+e)


class Reroute(nn.Module):
    def __init__(self,backbone,mode,avg):
        super().__init__()
        self.inner=backbone
        self.mode=mode
        self.register_buffer("average",torch.tensor(avg,dtype=torch.float32)[None])

    def forward(self,rx,info):
        if self.mode in ("average","rotated","gru_gate"):
            # no_gate already includes the correct temporal bias. Plain GRU does not.
            out=self.inner(rx,info)
            scale=gate(info)
            if self.mode=="average":
                scale=self.average.expand_as(scale)
            elif self.mode=="rotated":
                scale=scale.roll(1,1)
            scale=scale*(out["strength"]>0)
            return dict(context=out["context"]*scale[...,None],strength=scale,attention=out["attention"])
        # Reproduce the GRU path exactly, then insert the two mechanism signals.
        m=self.inner
        active=(rx[...,4]==0)&(rx[...,3]>=0)
        r=torch.where(active[:,:,None],rx,0.)
        h=torch.stack([rx[...,0],r[...,1],r[...,2],r[...,5],r[...,3],active,r[...,6],r[...,7]],-1)
        h=(h*m.scale).reshape(len(rx),24,80)
        x=torch.cat([h,h.new_zeros((len(h),24,6))],-1)
        x=m.input(x)+m.position
        h=m.norm(m.compress(m.blocks(x)[0]))
        valid=active.reshape(len(rx),1,24,10).any(3)
        info=torch.where(valid,info,0.)
        bias=torch.log1p(info/(info.mean(-1,keepdim=True)+1.e-6))
        logits=F.linear(h,m.query).transpose(1,2).float()*(h.shape[-1]**-.5)
        a=(logits+bias).masked_fill(~valid,torch.finfo(logits.dtype).min).softmax(-1)*valid
        pooled=a.to(h.dtype)@m.value(h)
        strength=gate(info)
        return dict(context=pooled*strength[...,None],strength=strength,attention=a)


def make(kind,size,avg):
    base={"average":"no_gate","rotated":"no_gate","gru_gate":"gru","gru_both":"gru"}.get(kind,kind)
    model=Actuator(base,size)
    if kind!=base:
        model.encoder=Reroute(model.encoder,kind,avg)
    return model


def config(root):
    meta=t.settings(root)
    info=np.asarray(read(root,"train",["info"])["info"])
    e=np.log1p(info.mean(-1,dtype=float))
    mean=(e/(1+e)).mean(0).tolist()
    meta.update(small=[],base=list(EXTRA),constant=mean,additional=digest(Path(__file__)))
    return meta


def run(root,worker):
    cfg=config(root)
    data=t.train_arrays(root)
    with patch.object(t,"settings",lambda _:cfg),patch.object(t,"Actuator",
            lambda k,s:make(k,s,cfg["constant"])):
        for kind in EXTRA:
            t.train(root/"gates",data,("base",kind,t.SEEDS[worker]))


@torch.inference_mode()
def evaluate(root,output):
    cfg=config(root)
    inputs=read(root,"dev",[*FEATURES,"y","theta","ref","score"])
    data={k:torch.tensor(np.asarray(v),device="cuda",dtype=torch.float64 if k in ("score","ref")
            else torch.float32) for k,v in inputs.items()}
    names,stats,actions,records=[],[],[],[]
    for kind in EXTRA:
        for seed in t.SEEDS:
            name=f"base_{kind}_{seed}"
            d=root/"gates"/"run"/name
            meta=json.loads((d/"done.json").read_text())
            require(meta["cfg"]==dict(settings=cfg,name=name,order=hashlib.sha256(
                t.ordering(seed).tobytes()).hexdigest()),"data or order")
            require(meta["steps"]==t.STEPS and meta["history"][-1][0]==t.STEPS and
                meta["sha"]==digest(d/"final.pt"),"weight")
            model=make(kind,"base",cfg["constant"])
            model.load_state_dict(torch.load(d/"final.pt",map_location="cpu",weights_only=True))
            model.cuda().eval()
            scores=[]
            choices=[]
            for i in range(0,8192,128):
                result=model({k:data[k][i:i+128] for k in FEATURES})
                y=result["y"].double()
                choice=((y[...,0]-data["ref"][i:i+128,None]).square().mean(-1)).argmin(1)
                choices.append(choice)
                scores.append(measures(y,choice,result["theta"],{k:data[k][i:i+128]
                                                   for k in ("y","theta","score")}))
            values=torch.cat(scores).cpu().numpy()
            values[:,[0,3]]*=1000
            require(np.isfinite(values).all(),"finite metrics")
            names.append(name)
            stats.append(values.astype(np.float32))
            actions.append(torch.cat(choices).cpu().numpy().astype(np.uint8))
            records.append(dict(name=name,sha=meta["sha"],steps=meta["steps"],params=meta["params"],
                             seconds=meta["seconds"],order=meta["cfg"]["order"]))
            print("PASS",name,flush=True)
    dest=output/"p21_gate.npz"
    require(not dest.with_suffix(".json").exists(),"existing gate scores")
    np.savez_compressed(dest,names=np.array(names),values=np.stack(stats),pick=np.stack(actions))
    store_json(dest.with_suffix(".json"),dict(cfg=cfg,models=records,sha=digest(dest)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--worker",type=int,choices=range(3))
    cli.add_argument("--eval",type=Path)
    opt=cli.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.09)
    if opt.eval:
        evaluate(opt.root,opt.eval)
    else:
        require(opt.worker is not None,"worker")
        run(opt.root,opt.worker)
