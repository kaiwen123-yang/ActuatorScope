"""Separate direct increases from positive energy or a competing peak crossing the boundary.
The same softmax budget as the three-state head, now with mutually exclusive causes of increase.
"""
from mx_nrgrade import *
CAUSE_KEYS=("cause","paired","local","screened")
CAUSE_FILES=FITFILES+("mx_nrgrade.py",DIR/"nrgrade/summary/done.json")
def cause_labels(d,t):
    y=t["y"];e=t["exact"]
    base=y[:,:,:1,16:28]
    c=e[...,0];energy=e[...,1];prior=e[...,2];jump=e[...,3]
    threshold=(base+y[...,16:28])*DRY
    crossed=np.concatenate((c>threshold,prior>DRY),axis=-1)
    up=np.concatenate((c+energy>threshold,prior+jump>DRY),axis=-1)
    np.testing.assert_array_equal(up,changes(t)>DRY)
    assert not (crossed&~up).any()
    sets=np.stack([~up,crossed,up&~crossed],-1).astype(float)
    return sets.mean(1)
class Cause(Components):
    def __init__(self,k):
        super().__init__(k)
        self.register_buffer("cost",torch.tensor([1.,2.4,2.4]))
    def forward(self,c,b,x,q,f,w,anchor):
        n,r=x.shape[:2]
        past=self.history(c)
        if self.key=="local":past=past*0.
        state=self.state(torch.cat((b[:,:1],past[:,None,None,:].expand(-1,1,12,-1)),-1))
        h=self.motion(torch.cat((x,q[:,:,None].expand(-1,-1,12,-1),f),-1))
        u=self.temporal(w)
        v=torch.cat((u.mean(-2),u.amax(-2)),-1)
        z=self.encode(torch.cat((state.expand(-1,r,-1,-1),h,v),-1))
        raw=self.repair(z);a=raw[...,:4]+anchor
        fix=torch.stack((a[...,0],a[...,1].clamp_min(0.),a[...,2],a[...,3].clamp_min(0.),raw[...,4]),-1)
        score=self.risk(torch.cat((z,fix),-1)).view(n,r,12,2,3).transpose(2,3).reshape(n,r,24,3)
        rise=(1.-torch.softmax(score,-1)[...,0]).view(n,r,2,12)
        quality=self.joint(torch.cat((z.mean(2),q,past[:,None].expand(-1,r,-1),rise.mean(-1),rise.amax(-1)),-1))
        return score,quality,fix
    def loss(self,c,b,x,q,f,w,anchor,parts,truth,flip,extra,live):
        a,h,z=self(c,b,x,q,f,w,anchor)
        risk=(-torch.log_softmax(a,-1)*truth*self.cost).sum(-1).mean(-1)
        aux=nn.functional.smooth_l1_loss(z[...,:4],parts,reduction="none").mean((-1,-2))
        sw=nn.functional.binary_cross_entropy_with_logits(z[...,4],flip,reduction="none").mean(-1)
        taskloss=nn.functional.binary_cross_entropy_with_logits(h,extra,reduction="none")
        main=risk+.24*aux+.08*sw+.36*(taskloss*(1.+(self.importance-1.)*extra)).mean(-1)
        loss=(main*live).sum()/live.sum().clamp_min(1.)
        if self.key in ("local","paired"):
            logit=torch.logsumexp(a[...,1:],-1)-a[...,0]
            target=1.-truth[...,0]
            delta=target[:,:,None]-target[:,None,:]
            support=delta.clamp_min(0.)*live[:,:,None,None]*live[:,None,:,None]
            x=nn.functional.softplus(logit[:,None,:]-logit[:,:,None])
            den=support.sum((1,2))
            rank=(x*support).sum((1,2))/den.clamp_min(1.)
            loss+=.28*rank.sum()/(den>0.).sum().clamp_min(1)
        return loss
def fit_cause(k,s,out):
    setup(s);d=load_data("train");t=load_data("train",True)
    x,anchor=inputs(d,k);spec=normal(x);parts,_,flip,aux,live=targets(d,t)
    if k=="screened":live[:,K_DEPLOY:]=0.
    net=Cause(k)
    log=optimize(net,(*apply_norm(x,spec),anchor,parts,cause_labels(d,t),flip,aux,live),STEPS,10,s)
    save(out/"stats.npz",**spec);save(out/"curve.npz",loss=log)
    torch.save(net.cpu().eval().state_dict(),out/"state.pt")
    result(dict(k=k,seed=s,n=len(live),steps=len(log)))
def load_cause(k,s):
    p=verify(DIR/"nrcause"/task(k,s));net=Cause(k)
    net.load_state_dict(torch.load(p/"state.pt",map_location="cpu",weights_only=True))
    return net.eval(),dict(np.load(p/"stats.npz"))
def causal_infer(d,net,spec,x):
    z=infer(d,net,spec,x)
    p=z["prob"];p[abs(d["moves"]).max((-1,-2))<=1.e-10]=np.array([1.,0.,0.])
    return dict(z,rise=1.-p[...,0])
def emit(k,out):
    setup(45100)
    for part in ("cal","dev"):
        d=load_data(part);x=inputs(d,k)
        v=pack([causal_infer(d,*load_cause(k,s),x)for s in SEEDS])
        save(out/(part+".npz"),**v)
    result(dict(k=k,seeds=SEEDS))
def cut(out):
    d=load_data("cal");y=changes(load_data("cal",True));mask=d["gain"]>0.
    anchor=np.array(json.loads((verify(DIR/"nrgrade/calibrate")/"result.json").read_text())["reference"])
    v={}
    for k in CAUSE_KEYS:
        pred=np.load(dep(k)/"cal.npz")["rise"].mean(0)
        grid=np.arange(1,199)/200.
        opt=np.array([rates(pred>c,y,mask)[:,:2].mean(0)for c in grid])
        v[k]=float(grid[np.argmin((opt/anchor).max(1))])
    result(v)
def review(out):
    d=load_data("dev");t=load_data("dev",True);y=changes(t);mask=d["gain"]>0.
    label=cause_labels(d,t)
    rows=[];per=[];table=json.loads((dep("cut")/"result.json").read_text())
    for k in CAUSE_KEYS:
        f=np.load(dep(k)/"dev.npz")
        p=f["rise"].mean(0);raw=f["prob"].mean(0)
        z=rates(p>table[k],y,mask);a,n=rank_score(p,y,mask)
        for group,ix in (("all",np.arange(len(y))),("unseen",np.flatnonzero(t["parent"]%4>=2))):
            e=z[ix];ok=e[:,-1]>0;miss,alarm=e[ok,:2].mean(0)
            rows.append(dict(group=group,method=k,cut=table[k],n=len(ix),miss=miss,alarm=alarm,
                balanced=1.-.5*(miss+alarm),auc=a[ix][n[ix]>0].mean(),missed=int(e[:,4].sum()),false_count=int(e[:,5].sum())))
        for cause in (1,2):
            for j in range(24):
                yes=label[...,j,cause]*mask*3.
                per.append(dict(method=k,cause=cause,channel=j,n=int(round(yes.sum())),
                    alerted=int(round((yes*(p[...,j]>table[k])).sum())),brier=float(((raw[...,j,cause]-label[...,j,cause])**2)[mask].mean())))
    export(out/"scores.csv",rows);export(out/"classes.csv",per)
    result(dict(n=len(y),methods=CAUSE_KEYS,models=len(CAUSE_KEYS)*len(SEEDS)))
def plan():
    verify_graph("nrgrade",True)
    jobs={task(k,s):Task("mx_nrcause.py",("fit",k,s),files=CAUSE_FILES,gpu=2200)for s in SEEDS for k in CAUSE_KEYS}
    for k in CAUSE_KEYS:jobs[k]=Task("mx_nrcause.py",("pred",k),tuple(task(k,s)for s in SEEDS))
    jobs["cut"]=Task("mx_nrcause.py",("cut",),tuple(CAUSE_KEYS))
    jobs["summary"]=Task("mx_nrcause.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="fit":fit_cause(sys.argv[2],int(sys.argv[3]),out)
    elif op=="pred":emit(sys.argv[2],out)
    elif op=="cut":cut(out)
    else:review(out)
