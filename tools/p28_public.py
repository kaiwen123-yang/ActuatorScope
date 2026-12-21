"""Retrain (rather than ablate at inference) each P27 operator removal on P11 development panels."""
import argparse,json,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import torch
import numpy as np
import p26_public as b
from p26_public_long import normalize,train
from p27_public import CASES,branches
from p26_public_score import inputs,read,sha,RES,ROOT
from p19_bench import store_json

GROUPS=[("pace","franka","ur5","kr300","xl330"),("ced","emps","sts","omx","so101")]
BASE=b.Bridge
CODE={n:sha(ROOT/"tools"/n) for n in ("p28_public.py","p26_public.py","p26_public_long.py","p27_public.py")}


class Removed(BASE):
    def forward(self,h,op):
        z=self.head(self.encoder(h)[0][:,-1]).view(len(h),self.n,18)
        u=z[:,:,:10]
        w=z[:,:,10:14].softmax(-1)
        f=.1+.89*z[:,:,14:15].sigmoid()
        vm=.02+2.*z[:,:,15:16].sigmoid()
        am=.01+1.5*z[:,:,16:17].sigmoid()
        v=.7*z[:,:,17:18].tanh()
        delays=torch.nn.functional.pad(u,(3,0)).unfold(-1,4,1).flip(-1)
        q=torch.zeros_like(w);filtered=q;out=[]
        for t in range(10):
            x=u[:,:,t:t+1] if op in ("d","df") else delays[:,:,t]
            filtered=x if op in ("f","df") else filtered+f*(x-filtered)
            dv=filtered-q
            velocity=dv if op in ("v","va") else vm*torch.tanh(dv/vm)
            v=velocity if op in ("a","va") else v+am*torch.tanh((velocity-v)/am)
            q=q+v
            out.append((w*q).sum(-1))
        return torch.stack(out,1)


def check():
    torch.manual_seed(5101)
    old=BASE(8,2);new=Removed(8,2)
    new.load_state_dict(old.state_dict())
    x=torch.randn(16,8,8)
    with torch.no_grad():v=branches(old,x)[0]
    for j,op in enumerate(CASES):
        new.zero_grad()
        y=new(x,op)
        np.testing.assert_array_equal(y.detach().numpy(),v[:,j])
        y.square().mean().backward()
        assert torch.isfinite(new.encoder.weight_ih_l0.grad).all()
    print("PASS all seven reference computations",flush=True)


def work(task):
    a,group,op=task
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    idx,lookup,_=inputs(a.source)
    full=json.loads((RES/"p26_public_data.json").read_text())
    for k,v in full["sources"].items():assert sha(a.source/k)==v
    out=a.dest/"private/public"
    store=[];receipts={}
    for dataset in GROUPS[group]:
        data=[b.panel.make(r) for r in b.base.dataset(dataset,a)]
        for r in data:
            for key in ("sha256","input_sha256","target_sha256","prefix_sha256"):
                assert lookup[dataset,r.key][key]==r.audit[key]
        for split,fit,test in b.panel.partitions(dataset,data):
            assert not set(t.audit["sha256"] for t in fit)&set(t.audit["sha256"] for t in test)
            assert {t.key for t in test}=={k[2] for k in idx if k[:2]==(dataset,split)}
            x,y,fn,scale=normalize(fit)
            tx=fn(b.panel.cat(test,"seq"))
            ids=[(t.audit["prefix_sha256"],t.audit["target_sha256"]) for t in fit]
            for s in b.SEEDS:
                tag=hashlib.sha256(json.dumps([CODE,dataset,ids,op,s,1000],sort_keys=True).encode()).hexdigest()
                f=out/(tag+".pt")
                if f.with_suffix(".json").exists():
                    r=json.loads(f.with_suffix(".json").read_text())
                    assert r["sha"]==sha(f) and r["tag"]==tag
                    model=Removed(x.shape[2],y.shape[2])
                    model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True));model.eval()
                else:
                    with patch.object(b,"Bridge",Removed):model=train(x,y,op,s)
                    torch.save(model.state_dict(),f)
                    r=dict(sha=sha(f),tag=tag,dataset=dataset,mode=op,seed=s,steps=1000)
                    store_json(f.with_suffix(".json"),r)
                receipts[tag]=r
                with torch.no_grad():pred=torch.cat([model(u,op) for u in tx.split(256)]).numpy()*scale
                for rec in b.panel.score(dataset,split,fit,test,"history",op,pred,s):
                    store.append([idx.index((dataset,split,rec["record"])),s,rec["rmse"]])
            print(group,op,dataset,split,len(receipts),flush=True)
    return store,list(receipts.values())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("x",type=Path);p.add_argument("dest",type=Path);p.add_argument("source",type=Path)
    p.add_argument("--jobs",type=int,default=12);p.add_argument("--check",action="store_true")
    a=p.parse_args()
    a.raw=a.x/"public/P11";a.na=a.x/"public/NAD"
    if a.check:check();raise SystemExit(0)
    (a.dest/"private/public").mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        rows=list(pool.map(work,[(a,g,k) for k in CASES[1:] for g in (0,1)]))
    z=np.full((430,6,3),np.nan)
    signatures=[]
    for j,(data,r) in enumerate(rows):
        for i,s,v in data:
            assert np.isnan(z[i,j//2,b.SEEDS.index(s)])
            z[i,j//2,b.SEEDS.index(s)]=v
        signatures+=r
    assert len({t["tag"] for t in signatures})==len(signatures)==396 and np.isfinite(z).all()
    f=a.dest/"export/p28_public.npz"
    assert not f.exists()
    np.savez_compressed(f,rmse=z)
    store_json(f.with_suffix(".json"),dict(sha=sha(f),code=CODE,models=signatures,arms=CASES[1:],
              parent=sha(RES/"p27_public.json"),seeds=list(b.SEEDS)))
    print("PASS 396 independent retraining runs on overlapping splits")
