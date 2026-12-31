"""Joint common-level, signed intervention and relative constraint risk model.
The only learned inputs are history, hold replay and a single alternative trajectory."""
from zq_value import ZQ_FILES,inputs,labels,spec,sources,read,np
from kv_learn import torch,nn,setup,optimize,tensors,save
from mx_flow import Task,DIR,verify,result
import os,sys,time
from pathlib import Path
KINDS=("joint","gru","flat","noanchor","nodelta","nohistory")
SEEDS=(51101,51102,51103)
STEPS=2600
FILES=ZQ_FILES+("mx_zqrisk.py",)
def tag(k,j):return k+str(j)
def mlp(a,b,c):return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))
class Channel(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.seed=mlp(253,80,48);self.hist=mlp(197,64,48)
        self.read=nn.GRU(48,48,batch_first=True)
        self.hold=nn.GRU(98,64,batch_first=True)
        self.init=nn.Linear(48,64);self.common=mlp(64,64,30)
        self.center=mlp(64,80,72)
        self.inc=nn.Linear(110,72,bias=False)
        self.step=nn.GRU(110,72,batch_first=True)
        self.direct=mlp(360,120,64)
        self.context=mlp(64+72+64+1,144,96)
        self.emb=nn.Parameter(torch.randn(30,24)*.15)
        self.gate=nn.Linear(96,32);self.port=mlp(12+24+32+2,64,2)
        self.out=mlp(96+30,96,5)
    def forward(self,h,s,x,du,dt,prior,amp,active):
        n,c=du.shape[:2]
        z=self.read(self.hist(h),self.seed(s)[None].contiguous())[1][0]
        if self.kind=="nohistory":z=z*0.
        orbit=self.hold(x,self.init(z)[None].contiguous())[0]
        level=self.common(orbit[:,-1])
        # The aggregation sees the entire counterfactual replay; real data stop at packet 24.
        # No access to sibling actions or their identities.
        if self.kind=="gru":
            dyn=self.step(dt.flatten(0,1))[1][0].reshape(n,c,72)
        else:
            dyn=(self.inc(dt)*(1.+self.center(orbit).tanh()[:,None])).mean(2)
        if self.kind=="flat":dyn=dyn*0.
        join=torch.cat([orbit[:,None,-1].expand(-1,c,-1),dyn,
                    self.direct(du.flatten(-2)),amp],-1)
        ctx=self.context(join)
        cl=self.gate(ctx)[:,:,None].expand(-1,-1,30,-1)
        token=self.emb[None,None].expand(n,c,-1,-1)
        lvl=level[:,None,:,None].expand(-1,c,-1,-1)
        if self.kind=="noanchor":lvl=lvl*0.
        q=self.port(torch.cat([du,token,cl,lvl,prior[...,None]],-1))
        delta=(prior+amp*q[...,0])*active
        risk=q[...,1]
        prob=self.out(torch.cat((ctx,risk),-1))
        return level,delta,risk,prob
    def loss(self,h,s,x,du,dt,prior,amp,active,mean,move,rise,cls):
        level,y,risk,v=self(h,s,x,du,dt,prior,amp,active)
        rho=lambda q:torch.sqrt(.04+q*q)-.2
        bce=nn.functional.binary_cross_entropy_with_logits
        loss=(bce(risk,rise,reduction="none")*active).mean()
        loss+=(bce(v,cls,reduction="none")*active).mean()*.55
        if self.kind!="noanchor":loss+=.19*rho(level-mean).mean()
        if self.kind!="nodelta":
            e=(y-move)/(.20+amp)
            loss+=.43*rho(e).mean()+.13*rho(e[...,:2]).mean()
        return loss
def checks(net,x):
    with torch.no_grad():
        item=tensors([v[:4]for v in x],"cpu")
        z=net(*item)
        test=[q.clone()for q in item]
        for a in test[3:]:a[:,2:]+=1.
        y=net(*test)
        order=[0,2,1,3,4,6,5,7,8,9,11,12,10]
        rev=net(*[t[:,order]if i>=3 else t for i,t in enumerate(item)])
        before=max(float((a[:,:2]-b[:,:2]).abs().max())for a,b in zip(z[1:],y[1:]))
        perm=max(float((a[:,order]-b).abs().max())for a,b in zip(z[1:],rev[1:]))
        common=float((z[0]-y[0]).abs().max())
        zero=float(z[1][:,0].abs().max())
        assert max(before,perm,common,zero)<1.e-6
    return dict(other=before,order=perm,anchor=common,zero=zero)
def fit(k,j,out=None,steps=STEPS,dataset=None):
    t=time.perf_counter();setup(j)
    f,y=read("fit")if dataset is None else dataset
    s=spec(f,y);x=inputs(f,s)
    model=Channel(k);log=optimize(model,(*x,*labels(f,y,s)),steps,36,j)
    model.cpu().eval();check=checks(model,x)
    info=dict(kind=k,seed=j,steps=len(log),preparations=len(y["label"]),**check,
          last=float(log[-40:,0].mean()),memory_mb=torch.cuda.max_memory_allocated()/1.e6,seconds=time.perf_counter()-t)
    if out:
        torch.save(model.state_dict(),out/"net.pt");save(out/"spec.npz",**s);save(out/"trace.npz",loss=log);result(info)
    return info
def ensemble(k,device="cpu"):
    group=[]
    for s in SEEDS:
        p=verify(DIR/"zqrisk"/tag(k,s));model=Channel(k)
        model.load_state_dict(torch.load(p/"net.pt",weights_only=True,map_location="cpu"))
        group.append((model.to(device).eval(),dict(np.load(p/"spec.npz"))))
    return group
@torch.no_grad()
def predict(f,group,device="cpu"):
    s=group[0][1];x=tensors(inputs(f,s),device)
    val=[]
    for net,_ in group:
        c,d,r,l=net(*x)
        val.append([c.cpu().numpy(),d.cpu().numpy(),r.sigmoid().cpu().numpy(),l.sigmoid().cpu().numpy()])
    c,d,r,l=[np.mean(a,0)for a in zip(*val)]
    gate=x[-1].cpu().numpy()
    return dict(common=f["anchor"]+s["yc"]*c,change=s["yd"]*d,rise=r*gate,label=l*gate)
def plan():
    files=FILES+sources("fit")+(DIR/"zpseal/summary/done.json",)
    return {tag(k,j):Task("mx_zqrisk.py",(k,j),files=files,gpu=8500)for j in SEEDS for k in KINDS}
if __name__=="__main__":fit(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
