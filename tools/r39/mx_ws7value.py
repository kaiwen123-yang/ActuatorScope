"""Control-dependent information value against an otherwise identical policy with a frozen sensing model.
All decisions are applied to each policy's own readings. The time-5 placebo must agree exactly."""
from mx_ws7act import (F,chunks,which,origin,ROOTS,ROOTS0,DIR,Task,dep,verify,result,np,torch,setup,load,checksum,
  json,os,sys,Path,export,time,STEP,METHODS,LABELS)
from ws7_policy import integrate,posterior,stop,packets,stamp,PRE,GRID,triple,cuda,NOISE,forecast
TIMES=(5,6,7);TYPES=("D","N","A")
S=F+("mx_ws7value.py","mx_ws7act.py","ws7_policy.py",DIR/"ws7score/summary/done.json",
           DIR.parents[1]/"work/experiments/r39/ws7_info.md")
def value(P,H,C,m,k):
    n,g,M=P.shape
    cost=C.flatten(3);valid=m.flatten(2)
    avg=(P@C.flatten(2)).reshape(n,g,7,49).masked_fill(~valid[:,None],torch.inf)
    blind=avg.amin(-1);limit=blind.amin(-1);D=blind.argmin(-1)
    assert torch.isfinite(limit).all()
    l=cost.masked_fill(~valid[:,None],1.e4).amin(-1);lb=P@l
    test=(lb<limit[...,None]-1.e-9)
    A=blind.clone();N=blind.clone();err=0.
    h=H[:,:,:,0,8:2*k]/cuda(np.tile(NOISE,k-4))
    if k==5:assert torch.equal(h,h[:,:,:1].expand_as(h))
    for actual in range(7):
        poss=test[...,actual]
        for source in (range(7)if k>5 else (actual,)):
            sel=poss if actual==source else poss&(D==source)
            use=sel.any(1)
            if not use.any():continue
            price=integrate(P[use],h[use,:,source],cost[use,:,actual],valid[use,actual])
            err=max(err,float((lb[use,:,actual]-price).max()),float((price-blind[use,:,actual]).max()))
            if actual==source:A[use,:,actual]=price
            trigger=(D[use]==source)if k>5 else torch.ones_like(D[use],dtype=torch.bool)
            N[use,:,actual]=torch.where(trigger,price,N[use,:,actual])
    assert err<1.e-7
    def pick(v):
        return torch.where(v.gather(-1,D[...,None])[...,0]-v.amin(-1)>1.e-9,v.argmin(-1),D)
    a=pick(A);x=pick(N)
    A1=lambda f:A.gather(-1,f[...,None])[...,0]
    if k==5:assert torch.equal(a,x)
    return (D,x,a),torch.stack((A1(D)-A1(a),A1(x)-A1(a)),2),err
def posterior_at(P,H,b,y):
    n=len(P)
    q=H[torch.arange(n,device="cuda")[:,None],:,b,0,8:8+y.shape[-1]]
    return posterior(P,y,q)
def apply(P,H,C,mask,order,t,live,e):
    n=len(P);moves=[];observed=[]
    i=torch.arange(n,device="cuda")[:,None]
    for b in order:
        b0=b.reshape(n,1,32,8)
        pkt=stamp(live,e,b0)[:,0].flatten(1,2)
        post=posterior_at(P,H,b,pkt[:,:,:2*(t-4)])
        v=C[i,:,b].flatten(-2);ok=mask[i,b].flatten(-2)
        risk=(post[:,:,None]@v).squeeze(-2).masked_fill(~ok,torch.inf)
        initial=b*49+risk.argmin(-1)
        y=(initial//7%7).reshape(n,1,32,8)
        ending=stamp(live,e,b0,y)[:,0].flatten(1,2)
        if t<7:post=posterior_at(P,H,b,pkt)
        final=stop(post,H,C,mask,initial,ending)
        assert torch.equal(final//7,initial//7)and torch.equal(initial//49,b)
        moves.append(torch.stack((initial,final),-1))
        observed.append(torch.cat((pkt,ending),-1))
    return torch.stack(moves,1),torch.stack(observed,1)
@torch.no_grad()
def program(d,valid,r,j,nets):
    n=len(valid);x=d["params"];p=PRE[d["pre"]]
    H,C=triple(x,p,GRID,40);C=C[...,0];m=torch.as_tensor(valid,device="cuda")
    real,noise=packets(r,j,d)
    f=stamp(real,noise)
    programs=[];log=[];gaps=[];hist=[]
    for name in METHODS:
        P=forecast(name,nets if name=="joint"else [],cuda(x).float(),cuda(p).float(),
                   f.flatten(1,2).float(),H[:,:,0,0,:8].float()).double()
        runs=[];rates=[];obs=[]
        for wait in TIMES:
            ids,cost,gap=value(P,H,C,m,wait)
            decision,meas=apply(P,H,C,m,ids,wait,real,noise)
            if wait==5:assert torch.equal(decision[:,1],decision[:,2])
            assert m.flatten(1).gather(1,decision.flatten(1)).all()
            runs.append(decision);rates.append(cost);obs.append(meas);gaps.append(gap)
        programs.append(torch.stack(runs,1));log.append(torch.stack(rates,1));hist.append(torch.stack(obs,1))
    choices=torch.stack(programs,1).cpu().numpy().reshape(n,2,3,3,32,8,2).astype("i2")
    return dict(plan=choices,expected=torch.stack(log,1).cpu().numpy().reshape(n,2,3,32,8,2)),dict(
        h4=checksum(f),h11=checksum(torch.stack(hist,1)),error=max(gaps))
def work(r,j,out):
    setup(64961);p=verify(DIR/"ws7mask"/which(r,j));net=load("joint","cuda")
    ticks=[];now=time.perf_counter()
    for h in range(j,j+STEP*4,STEP):
        fn=which(r,h)+".npz"
        d=origin(r,j,h);valid=np.load(p/fn)["mask"]
        z,proof=program(d,valid,r,h,net)
        np.savez(out/fn,**z);ticks.append(proof)
    result(dict(root=r,start=j,n=4*STEP,ticks=ticks,seconds=time.perf_counter()-now,peak_mb=torch.cuda.max_memory_allocated()/1.e6))
def plan():
    q={}
    for r,j in chunks():
        k=which(r,j)
        sources=tuple(DIR/g/k/"done.json"for g in ("ws7mask","wwbase"if r in ROOTS0 else"ws7prep"))
        q[k]=Task("mx_ws7value.py",(r,j),files=S+sources,gpu=6800)
    q["summary"]=Task("mx_ws7value.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        v=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in chunks()]
        result(dict(n=sum(q["n"]for q in v),peak_mb=max(q["peak_mb"]for q in v),gap=max(g["error"]for q in v for g in q["ticks"])))
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
