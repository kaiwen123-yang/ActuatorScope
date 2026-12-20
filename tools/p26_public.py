"""Causal real-panel adaptation on original P11 development splits. No inferred future telemetry."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import p11_public as base
from public11 import panel

SEEDS=(5101,5102,5103)
MODES=("direct","drive","no_aux")
UPDATES=192
GROUPS=(("pace","emps","ced"),("sts","ur5","franka"),("xl330",),("omx","so101"),("kr300",))


class Bridge(nn.Module):
    """Four effective sample delays on a latent trajectory. Not physical ms identification."""
    def __init__(self,nc,n):
        super().__init__()
        self.n=n
        self.encoder=nn.GRU(nc,32,batch_first=True)
        self.head=nn.Sequential(nn.Linear(32,48),nn.SiLU(),nn.Linear(48,n*18))

    def forward(self,h,mode):
        z=self.head(self.encoder(h)[0][:,-1]).view(len(h),self.n,18)
        target=z[:,:,:10]
        if mode=="direct":return target.transpose(1,2)
        # The same unknown future is proposed solely from history for all four latent branches.
        weights=z[:,:,10:14].softmax(-1)
        f=.1+.89*z[:,:,14:15].sigmoid()
        vmax=.02+2.*z[:,:,15:16].sigmoid()
        amax=.01+1.5*z[:,:,16:17].sigmoid()
        v=.7*z[:,:,17:18].tanh()
        q=torch.zeros_like(weights)
        filtered=q
        # Four shifts of 0..3 sample steps. Prior latent target during the initial latency is zero.
        lagged=nn.functional.pad(target,(3,0)).unfold(-1,4,1).flip(-1)
        out=[]
        for t in range(10):
            filtered=filtered+f*(lagged[:,:,t]-filtered)
            speed=vmax*torch.tanh((filtered-q)/vmax)
            v=v+amax*torch.tanh((speed-v)/amax)
            q=q+v
            out.append((weights*q).sum(-1))
        return torch.stack(out,1)


def setup(train):
    trainx=panel.cat(train,"seq")
    trainy=panel.cat(train,"y")
    m=trainx.mean((0,1));s=trainx.std((0,1)).clip(1.e-7)
    scale=np.sqrt((trainy**2).mean((0,1))).clip(1.e-7)
    def feature(q):
        return torch.tensor(((q-m)/s).clip(-10,10),dtype=torch.float32)
    return feature(trainx),torch.tensor(trainy/scale,dtype=torch.float32),feature,scale


def train_model(x,y,mode,seed):
    torch.manual_seed(seed)
    net=Bridge(x.shape[2],y.shape[2])
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    rng=np.random.default_rng(seed)
    for _ in range(UPDATES):
        ix=rng.integers(len(x),size=64)
        inputs=x[ix].clone()
        if mode=="no_aux":inputs[:,:,4*y.shape[2]:]=0.
        loss=nn.functional.smooth_l1_loss(net(inputs,mode),y[ix],beta=.3)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return net.eval()


def evaluate(name,args):
    rows=[panel.make(r) for r in base.dataset(name,args)]
    ref={(r["record"],r["role"],r["split"]) for r in base.read(args.source/"p11_public_splits.csv")
         if r["dataset"]==name}
    inputs={r["record"]:r for r in base.read(args.source/"p11_public_inputs.csv") if r["dataset"]==name}
    for r in rows:
        for k in ("sha256","prefix_sha256","target_sha256","input_sha256"):
            assert inputs[r.key][k]==r.audit[k]
    result=[];trained=set()
    for split,train,test in panel.partitions(name,rows):
        assert {(r.key,k,split) for k,s in (("train",train),("evaluate",test)) for r in s}=={x for x in ref if x[2]==split}
        assert not set(r.audit["sha256"] for r in train)&set(r.audit["sha256"] for r in test)
        x,y,feature,scale=setup(train)
        # Test inputs come only from the arrived history sequence, never future_u or future_aux.
        tx=feature(panel.cat(test,"seq"))
        for mode in MODES:
            for seed in SEEDS:
                tag=hashlib.sha256(json.dumps([name,[r.audit["prefix_sha256"] for r in train],
                        [r.audit["target_sha256"] for r in train],mode,seed,UPDATES,
                        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]).encode()).hexdigest()
                folder=args.out/"fits"
                folder.mkdir(exist_ok=True)
                path=folder/(tag+".pt")
                if path.exists():
                    net=Bridge(x.shape[2],y.shape[2])
                    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
                    net.eval()
                else:
                    net=train_model(x,y,mode,seed)
                    torch.save(net.state_dict(),path.with_suffix(".tmp"))
                    path.with_suffix(".tmp").replace(path)
                trained.add(tag)
                z=tx.clone()
                if mode=="no_aux":z[:,:,4*y.shape[2]:]=0.
                with torch.inference_mode():
                    pred=torch.cat([net(a,mode) for a in z.split(256)]).numpy()*scale
                for r in panel.score(name,split,train,test,"history",mode,pred,seed):
                    result.append(dict(**r,fit=tag))
        print("ready",name,split,len(test),len(trained),flush=True)
    base.write(args.out/f"{name}.csv",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("public",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--worker",type=int,required=True,choices=range(5))
    a=p.parse_args()
    a.raw=a.public/"P11";a.na=a.public/"NAD"
    a.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in GROUPS[a.worker]:
        evaluate(name,a)
