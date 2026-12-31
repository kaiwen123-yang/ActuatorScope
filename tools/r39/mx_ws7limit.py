"""Observation translation and classification-regret bounds under the 27-hypothesis predictive law.
These are numerical upper bounds on the nominal Bayes problem, never a bound on the external actuator."""
from mx_ws7net import F,chunks,which,STEP,ROOTS,ROOTS0,DIR,dep,verify,result,Task,Path,os,sys,json,np,torch,export,origin
from mx_ws7value import (TIMES,METHODS,setup,load,forecast,GRID,PRE,cuda,NOISE,packets,stamp,triple)
from mx_wlgrade import GROUP
F0=F+("mx_ws7limit.py","mx_ws7value.py","mx_ws7net.py",DIR/"ws7net/summary/done.json",
      DIR.parents[1]/"work/experiments/r39/ws7_theory.md")
OUT=("many","contested","resolved","bound","bound_before","small","changed","switch","common","total",
    "within","excluded","tv","tv_centered","uncertain","prior_gap")
def classification(p,dist,cost):
    # p [N,I], distances and regret [N,B,I,J]. Zero-mass states are never selected in this law.
    den=dist.clamp_min(1.e-10)
    log=p.clamp_min(1.e-300).log()
    gap=log[:,None,:]-log[:,:,None]
    z=gap[:,None]/den-.5*den
    prob=.5*torch.erfc(-z/np.sqrt(2.))
    prob=torch.where(dist<1.e-10,1.,prob)
    prob=torch.where(p[:,None,None,:]==0.,0.,prob)
    return (p[:,None,:,None]*prob*cost).sum((-1,-2))
def bounds(P,mu,C,mask,chosen):
    # mu [device,B,27,2*number of packets]. Only posterior weights and controller-side models enter the bounds.
    n,t,M=P.shape;out=P.new_zeros((n,t,len(OUT)))
    pi=P/P.sum(-1,keepdim=True)
    valid=mask.any(2)
    U=(pi@C.transpose(1,2).reshape(n,M,-1)).reshape(n,t,7,-1).masked_fill(~mask[:,None],torch.inf).amin(-1)
    table=C.masked_fill(~mask[:,:,None],1.e5)
    Cmin,policy=table.min(-1)
    L=(pi@Cmin.transpose(1,2)).masked_fill(~valid[:,None],torch.inf)
    assert not (L>U+1.e-9).any()
    many=valid.sum(-1)>1
    contest=(L<=U.amin(-1,keepdim=True)+1.e-9).sum(-1)>1
    out[...,0]=many[:,None];out[...,1]=contest
    # For the cases excluded here, a feasible blind controller already beats every other perfect-information cost.
    d0=U.argmin(-1);active=chosen[:,:,2];neutral=chosen[:,:,1]
    out[...,6]=(d0!=active)
    out[...,7]=(active!=neutral)
    out[...,15]=(U.amin(-1)-L.amin(-1)).clamp_min(0.)
    assert torch.equal(chosen[:,:,0],d0)
    assert not ((~contest)&((d0!=active)|(d0!=neutral))).any()
    full=C.gather(-1,policy[:,:,None,:].expand(-1,-1,M,-1))
    diff=(full-Cmin[...,None]).clamp_min(0.)
    r=(C.masked_fill(~mask[:,:,None],-1.e5).amax(-1)-Cmin).clamp_min(0.)
    distance=torch.linalg.vector_norm(mu[:,:,:,None]-mu[:,:,None],dim=-1)
    a,b=torch.where(contest)
    for j in range(0,len(a),192):
        i=a[j:j+192];s=b[j:j+192];q=torch.arange(len(i),device=P.device)
        direct=d0[i,s];z=active[i,s];p=pi[i,s]
        l=L[i,s];u=U[i,s];regret=diff[i]
        HA=torch.minimum(u,l+classification(p,distance[i],regret))+2.e-10
        HN=torch.minimum(u,l+classification(p,distance[i,direct,None],regret))+2.e-10
        first=(l<=HN.amin(-1,keepdim=True)+1.e-10)&valid[i]
        second=(l<=HA.amin(-1,keepdim=True)+1.e-10)&valid[i]
        # Same-output translation is computed for each alternative at this conditional posterior.
        delta=mu[i]-mu[i,direct,None]
        shift=(p[:,None,:,None]*delta).sum(2,keepdim=True)
        centered=delta-shift
        def tv(d):
            return (p[:,None]*r[i]*torch.erf(torch.linalg.vector_norm(d,dim=-1)/np.sqrt(8.))).sum(-1)
        direct_tv=tv(delta)
        center_tv=tv(centered)
        T=torch.minimum(direct_tv,center_tv)+2.e-10
        h=(HA-l).masked_fill(~valid[i],0.).clamp_min(0.)
        w=(HN-l).masked_fill(~valid[i],0.).clamp_min(0.)
        possible=first[:,:,None]&second[:,None,:]&~torch.eye(7,device=P.device,dtype=torch.bool)[None]
        def bound(v):return v.masked_fill(~possible,0.).clamp_min(0.).amax((1,2))
        B=HA[:,:,None]-l[:,None]
        J=torch.minimum(T,h)[:,:,None]+torch.minimum(T,w)[:,None]
        upper=bound(torch.minimum(B,J))
        old=bound(B)
        assert torch.isfinite(upper).all()and torch.all(upper<=old+1.e-9)
        out[i,s,2]=(~possible.any((1,2))).double()
        out[i,s,3]=upper;out[i,s,4]=old
        out[i,s,8]=shift[q,z,0].square().sum(-1)
        out[i,s,9]=(p*delta[q,z].square().sum(-1)).sum(-1)
        out[i,s,10]=(p*centered[q,z].square().sum(-1)).sum(-1)
        out[i,s,11]=((~first[q,neutral[i,s]])|(~second[q,z])).double()
        out[i,s,12]=direct_tv[q,z];out[i,s,13]=center_tv[q,z]
        out[i,s,14]=possible.any((1,2)).double()
    out[...,5]=out[...,3]<=1.e-4
    assert torch.isfinite(out).all()
    power=(out[...,8]+out[...,10]-out[...,9]).abs()/(1.+out[...,9])
    assert power.max()<1.e-9
    return out.cpu().numpy(),float(power.max())
@torch.no_grad()
def panel(r,j,h,net):
    d=origin(r,j,h);f=which(r,h)+".npz";key=which(r,j)
    mask=torch.as_tensor(np.load(verify(DIR/"ws7mask"/key)/f)["mask"],device="cuda").flatten(2)
    Z=np.load(verify(DIR/"ws7value"/key)/f)["plan"].astype(int)[...,0]//49
    v=torch.as_tensor(Z.reshape(len(Z),2,3,3,256).transpose(0,1,2,4,3),device="cuda")
    x=d["params"];u=PRE[d["pre"]];H,C=triple(x,u,GRID,40)
    C=C[...,0].flatten(3).transpose(1,2)
    measured=stamp(*packets(r,h,d)).flatten(1,2)
    rows=[];err=[]
    for a,mode in enumerate(METHODS):
        p=forecast(mode,net if not a else [],cuda(x).float(),cuda(u).float(),measured.float(),H[:,:,0,0,:8].float()).double()
        values=[]
        for b,t in enumerate(TIMES):
            features=H[:,:,:,0,8:2*t].transpose(1,2)/cuda(np.tile(NOISE,t-4))
            z,check=bounds(p,features,C,mask,v[:,a,b])
            if t==5:assert not z[...,9].any()and z[...,3].max()<1.e-8
            values.append(z);err.append(check)
        rows.append(np.stack(values,1))
    y=np.stack(rows,1).reshape(len(x),2,3,32,8,-1)
    return y,max(err)
def run(r,j,out):
    setup(65223);net=load("joint","cuda")
    y,e=zip(*(panel(r,j,h,net)for h in range(j,j+STEP*4,STEP)))
    np.savez(out/"bounds.npz",v=np.concatenate(y))
    result(dict(n=len(y)*STEP,root=r,j=j,closure=max(e),memory=torch.cuda.max_memory_allocated()/1.e6))
def close(out):
    rows=[];logs=[]
    for roots,scope in ((ROOTS0,"previous"),(ROOTS,"new")):
        data=[]
        for r,j in chunks():
            if r not in roots:continue
            p=dep(which(r,j));data.append(np.load(p/"bounds.npz")["v"]);logs.append(json.loads((p/"result.json").read_text()))
        y=np.concatenate(data)
        for b,m in enumerate(METHODS):
            for j,t in enumerate(TIMES):
                for group,k in GROUP.items():
                    val=np.take(y[:,b,j],k,axis=1).reshape(-1,len(OUT));d=dict(zip(OUT,val.sum(0)))
                    assert d["uncertain"]+d["resolved"]==d["contested"]
                    rows.append(dict(scope=scope,method=m,packet=t,group=group,systems=len(y),decisions=len(val),
                       **{v:int(d[v])for v in ("many","contested","resolved","uncertain","changed","switch","small","excluded")},
                       upper_mrad=d["bound"]/len(val),without_tv_mrad=d["bound_before"]/len(val),
                       opportunity_mrad=d["prior_gap"]/len(val),max_mrad=val[:,3].max(),
                       common_energy=d["common"],total_energy=d["total"],within=d["within"],
                       common_fraction=d["common"]/d["total"]if d["total"]else "",
                       tv_before=d["tv"]/max(1,d["changed"]),tv_after=d["tv_centered"]/max(1,d["changed"])))
    export(out/"bounds.csv",rows)
    result(dict(n=sum(v["n"]for v in logs),closure=max(v["closure"]for v in logs),peak_mb=max(v["memory"]for v in logs)))
def plan():
    q={}
    for r,j in chunks():
        v=which(r,j);pins=tuple(DIR/k/v/"done.json"for k in ("ws7value","ws7mask","wwbase"if r in ROOTS0 else"ws7prep"))
        q[v]=Task("mx_ws7limit.py",(r,j),files=F0+pins,gpu=6500)
    q["summary"]=Task("mx_ws7limit.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
