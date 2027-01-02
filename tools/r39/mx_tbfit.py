"""Joint observation and response losses on the original VB physical-parent split. No future or ID input."""
from mx_vbfit import (FF,TOP,DIR,Task,verify,dep,result,data,targets,anchor,setup,tensor,scaling,groups,key,
                      np,torch,nn,Path,os,sys,json,export,Model,tag)
SEEDS=(81101,81102,81103)
METHODS=("plain","anchored","coupled","difference","filtered","filtered_main")
STEPS=2600
FILES=FF+("mx_tbfit.py","mx_vbfit.py","vb_signal.py","mx_vbdata.py","mx_tmux.sh","zk_pool.py",
          "qx_queue.py",TOP/"experiments/r39/tb_design.md")
class Filter(nn.Module):
    """The reference path carries persistent state. A second path sees only causal innovations."""
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Linear(178,128),nn.SiLU(),nn.Linear(128,96))
        self.memory=nn.GRU(96,96,batch_first=True)
        self.local=nn.GRU(144,64,batch_first=True)
        self.expected=nn.Linear(96,48)
        self.head=nn.Sequential(nn.Linear(256,128),nn.SiLU(),nn.Linear(128,182))
    def forward(self,x):
        z=self.stem(x)
        h=self.memory(z)[0]
        prev=nn.functional.pad(h[:,:-1],(0,0,1,0))
        # 12:60 in vb_signal include feedback and inferred load. No simulation-only channel.
        innovation=x[...,12:60]-self.expected(prev)
        r=self.local(torch.cat((innovation,z),-1))[0]
        a,b=self.head(torch.cat((z,h,r),-1)).chunk(2,-1)
        return a,.06+1.85*torch.sigmoid(b)
def make(k):return Filter()if k.startswith("filtered")else Model()
def kind(k):return "gru"if k=="plain"else"paired"
def differences(u):
    # m and action are axes 1,2; the final row is the difference of action differences.
    mech=u[:,1]-u[:,0];move=u[:,:,1:]-u[:,:,:1]
    return mech,move,move[:,1]-move[:,0]
def fit(k,seed,d,out,steps=STEPS):
    import time
    setup(seed);t0=time.monotonic()
    x=d["x"];target=targets(d)
    assert x.shape==(432,2,3,64,178)
    np.testing.assert_array_equal(x[:,0,:,:20],x[:,1,:,:20])
    y=target if k=="plain"else target-anchor(x)
    xp,xs=scaling(x);yp,ys=scaling(y)
    tx=tensor(np.clip((x-xp)/xs,-12,12),"cuda")
    ty=tensor((y-yp)/ys,"cuda")
    net=make(k).cuda()
    samples=torch.Generator("cuda").manual_seed(seed+501)
    order=torch.randint(len(y),(steps,32),device="cuda",generator=samples)
    fractions=np.r_[np.full(6,.72/6),np.full(5,.32/5),np.full(42,1./42),1.,np.full(6,.65/6),
        np.full(6,1./6),.12,np.full(24,.94/24)]
    w=tensor(fractions/fractions.sum(),"cuda")
    phase=np.ones(64);phase[[18,19,20,21,22,23,24,25,31,32,33,38]]=2.
    time_weight=tensor((phase/phase.mean())[:,None],"cuda")
    # Use physical scales derived from the same training labels for every head in both designs.
    dl=[tensor(np.minimum(8.,ys/np.maximum(1.e-7,v.reshape(-1,91).std(0))),"cuda")for v in differences(target)]
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
    log=[]
    for ids in order:
        obs=tx.index_select(0,ids);gt=ty.index_select(0,ids)
        mu,sd=net(obs.flatten(0,2))
        err=mu.view_as(gt)-gt;sd=sd.view_as(gt)
        level=(((.03+err.square()).sqrt()+.055*(sd.log()+.5*(err/sd).square()))*w*time_weight).sum(-1).mean()
        mech,move,did=[((e.abs()*d0*w*time_weight).sum(-1)).mean() for e,d0 in zip(differences(err),dl)]
        loss=level
        if k in ("coupled","difference","filtered","filtered_main"):loss=loss+.19*mech+.16*move
        if k in ("difference","filtered"):loss=loss+.20*did
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.5);opt.step();sch.step()
        log.append(torch.stack((level,mech,move,did)).detach())
    log=torch.stack(log).cpu().numpy()
    assert np.isfinite(log).all()
    info=dict(kind=k,seed=seed,n=len(y),steps=steps,parameters=sum(p.numel()for p in net.parameters()),
        seconds=time.monotonic()-t0,peak_MB=torch.cuda.max_memory_allocated()/1.e6,
        **dict(zip(("level","mech","move","interaction"),map(float,log[-64:].mean(0)))))
    if out is not None:
        np.savez(out/"trace.npz",loss=log,order=order.cpu().numpy())
        np.savez(out/"norm.npz",xp=xp,xs=xs,yp=yp,ys=ys)
        torch.save(net.cpu().state_dict(),out/"weights.pt")
    return info
def paths(k):
    return [DIR/"tbfit"/tag(k,s)for s in SEEDS]
def models(k,dev="cpu"):
    bundle=[]
    for path in paths(k):
        p=verify(path);net=make(k)
        net.load_state_dict(torch.load(p/"weights.pt",map_location="cpu",weights_only=True))
        with np.load(p/"norm.npz")as f:bundle.append((net.eval().to(dev),dict(f)))
    return kind(k),dev,bundle
def plan():
    f=FILES+tuple(DIR/"vbdata"/key(s,i)/"done.json"for s,i in groups()if s=="fit")
    q={tag(k,s):Task("mx_tbfit.py",(k,s),files=f,gpu=5600)for s in SEEDS for k in METHODS}
    q["summary"]=Task("mx_tbfit.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(tag(k,s))/"result.json").read_text())for s in SEEDS for k in METHODS]
        export(out/"training.csv",rows)
        result(dict(runs=len(rows),steps=sum(x["steps"]for x in rows)))
    else:result(fit(sys.argv[1],int(sys.argv[2]),data("fit"),out))
