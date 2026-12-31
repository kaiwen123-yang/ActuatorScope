"""Estimate the value of choosing the preparation for later information, with the same feasible menu as direct control."""
from wb_envelope import *
from scipy.special import expit
MENUS=(("old",4,7),("suffix",4,49),("prefix",1001,7),("both",1001,49))
def reference(y,valid):
    n=y.shape[0];k=y.shape[3]
    index=y[...,0].mean(1).masked_fill(~valid,torch.inf).flatten(1).argmin(1)
    i=torch.arange(n,device=y.device)
    return i,index//k,index%k
def permitted(coarse,fine,kind,steps,budget):
    # Evaluate every comparison on each law and density against the same policy.
    i,j,h=steps
    allowed=coarse[:,0,:,:,3]<=budget[:,None,None]+1.e-12
    if kind=="track":return allowed
    rows=slice(1,3)if kind=="effort"else slice(0,3)
    for data in (coarse,fine):
        for t in (0,1):
            base=data[i,t,j,h,rows]
            for z,jj in enumerate(range(rows.start,3)):
                allowed&=data[:,t,:,:,jj]<=base[:,None,None,z]+1.e-7
    return allowed
def random_trace(X,T,epsilon,y,allowed,count,noise,score):
    # Apply the coarse model to a noisy observation from the denser simulator.
    diff=(X[:,1,:count]-X[:,0,:count])/NOISE/noise
    delta=(T[:,:,:count]-X[:,:,:count].mean(1)[:,None])/NOISE/noise
    obs=delta[:,:,None]+epsilon[:,:,:,:count]
    ll=(obs*diff[:,None,None]).sum((-1,-2))
    post=expit(ll)
    raw=y[:,0,None,None]*(1.-post[...,None])+y[:,1,None,None]*post[...,None]
    selected=np.where(allowed[:,None,None],raw,np.inf).argmin(-1)
    assert np.take_along_axis(allowed[:,None,None,:],selected[...,None],axis=-1).all()
    f=np.take_along_axis(score,selected,axis=-1)
    return f
def outcome(y,x,f,t,ok,a,c,n,epsilon,amb):
    ix=torch.arange(len(y),device=y.device)
    gather=lambda v:v[ix,:,a].cpu().numpy()
    Y=gather(y);F=gather(f);X=gather(x);T=gather(t)
    v=ok[ix,a].cpu().numpy()
    obj=Y[:,:,:,0]
    p,choice=policy(obj,v,X,X,c,n)
    q,_=policy(obj,v,X,T,c,n)
    cost=lambda prob,truth:(prob*truth).sum(-1).mean(1)
    blind=np.eye(v.shape[1])[choice][:,None]
    B=cost(blind,obj);R=cost(p,obj);Bfine=cost(blind,F[...,0]);Rfine=cost(q,F[...,0])
    gap=np.sqrt((((X[:,1,:c]-X[:,0,:c])/NOISE/n)**2).sum((1,2)))
    if amb:
        # Repeat with the independently implemented interval integral on the selected preparations.
        check,err=expected(gap[:,None],obj[:,:,None],v[:,None])
        gaperr=float(abs(check.ravel()-R).max())
        assert gaperr<1.e-9 and err<1.e-9
    else:gaperr=0.
    trials=random_trace(X,T,epsilon,obj,v,c,n,F[...,0])
    return dict(B=B,R=R,Bfine=Bfine,Rfine=Rfine,RMS=cost(q,F[...,1]),peak=cost(q,F[...,2]),
                reselect=1.-cost(q,blind),accuracy=ndtr(.5*gap),observed=trials.mean((1,2)),
                first=trials[:,:,0].mean(1),gap=np.full(len(v),gaperr),obs=trials)
def evaluate(y,x,f,t,ok,steps,menu,epsilon,full=False):
    value,err=evalrisk(y,x,ok)
    assert torch.isfinite(value.min(1).values).all()
    i,j,h=steps;N=len(y)
    truth=f[i,:,j,h].cpu().numpy();base=truth.mean(1)
    direct=value[:,:,0].argmin(1)
    count=ok.any(-1).sum(-1).cpu().numpy()
    choices=ok.sum((-1,-2)).cpu().numpy()
    records=[];checks=[];emissions=[]
    for a,(c,n) in enumerate(OBS):
        active=value[:,:,a].argmin(1)
        score=lambda b:outcome(y,x,f,t,ok,b,c,n,epsilon,full)
        D=score(direct)
        A=D if a==0 else score(active)
        di=direct.cpu().numpy();ai=active.cpu().numpy()
        mat=value[i,active].cpu().numpy()
        checks.extend([abs(A["R"]-mat[:,a]).max(),abs(A["B"]-mat[:,0]).max(),
                     abs(D["R"]-value[i,direct,a].cpu().numpy()).max(),D["gap"].max(),A["gap"].max()])
        net=D["R"]-A["R"];paid=A["B"]-D["B"];more=(A["B"]-A["R"])-(D["B"]-D["R"])
        assert min(net.min(),paid.min(),(A["B"]-A["R"]).min(),(D["B"]-D["R"]).min())>=-1.e-9
        assert abs(net-(more-paid)).max()<1.e-10
        new=D["obs"]-A["obs"]
        if not c:assert np.array_equal(di,ai)and not new.any()
        if menu not in ("track","effort"):
            # Check the actual individual samples as well as deterministic menu membership.
            assert (A["obs"]<=truth[:,:,0,None]+1.0001e-7).all()
        record=dict(direct=di,selected=ai,prefixes=count,choices=choices,
              previous_fine=base[:,0],blind_D=D["B"],direct_read=D["R"],blind_A=A["B"],active_read=A["R"],
              delta=net,paid=paid,extra=more,delta_fine=D["Rfine"]-A["Rfine"],
              total_fine=base[:,0]-A["Rfine"],read_A_fine=A["Rfine"],information_A=A["Bfine"]-A["Rfine"],
              changed=A["reselect"],acc_A=A["accuracy"],acc_D=D["accuracy"],
              first=D["first"]-A["first"],draw32=D["observed"]-A["observed"],
              advantage=(new>1.e-7).mean((1,2)),disadvantage=(new< -1.e-7).mean((1,2)),
              RMS=base[:,1]-A["RMS"],peak=base[:,2]-A["peak"])
        records.append(record)
        emissions.append(np.column_stack((di,ai)))
    if menu=="own":assert max(q["delta"].max()for q in records)<1.01e-7
    assert max(checks)<1.e-9 and all(np.isfinite(a).all()for q in records for a in q.values())
    return {k:np.stack([q[k]for q in records],1)for k in records[0]},err,float(max(checks))
def batch(data,epsilon,full=False):
    y,x=simulate(data,40);f,t=simulate(data,80)
    n=len(y);old=y[:,:,:4,:7]
    ref=reference(old,torch.ones((n,4,7),device=y.device,dtype=torch.bool))
    budget=old[:,0,:,:,3].amax((1,2))
    valid=permitted(y,f,"both",ref,budget)
    assert valid[ref].all()
    matches=[];labels=[];test=[];viol=[]
    def add(tag,p,k,ok,steps):
        d,r,v=evaluate(y[:,:,:p,:k],x[:,:,:p],f[:,:,:p,:k],t[:,:,:p],ok,steps,tag,epsilon,full)
        matches.append(d);labels.append(tag);test.extend([r,v])
    def check(mask,q):
        bad=0
        for z in (y,f):
            for arm in (0,1):
                bound=z[q[0],arm,q[1],q[2]]
                for j in range(3):
                    bad+=int(((z[:,arm,:,:,j]>bound[:,None,None,j]+1.e-7)&mask).sum().item())
        return bad
    viol.append(check(valid,ref))
    for mode,p,k in MENUS:add(mode,p,k,valid[:,:p,:k].contiguous(),ref)
    for label in ("track","effort"):
        mask=permitted(y,f,label,ref,budget)
        add(label,len(P),len(K),mask,ref)
    # The best blind action with full, extended control authority is the new per-law boundary.
    ref2=reference(y,permitted(y,f,"track",ref,budget))
    valid2=permitted(y,f,"both",ref2,budget)
    assert valid2[ref2].all();viol.append(check(valid2,ref2))
    add("own",len(P),len(K),valid2,ref2)
    z={k:np.stack([q[k]for q in matches],1)for k in matches[0]}
    assert sum(viol)==0
    return z,labels,dict(n=n,calls=len(P)*len(K)*4*n,checks=max(test),errors=sum(viol),
                         memory=torch.cuda.max_memory_allocated()/1.e6)
