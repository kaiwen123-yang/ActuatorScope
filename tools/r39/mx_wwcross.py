"""Diagnostic crossing only. Never feed sibling-simulation packets to deployable code.
The posterior uses its OWN brake; the stop menu and cost use the executed brake."""
from mx_wwlook import (F,INDEX,ROOTS,COUNT,STEP,METHODS,LABELS as NEW,which,DIR,Task,dep,verify,result,sys,os,Path,
    load,torch,setup,export,json,PRE,NOISE,K,GRID,SLOT,REPEAT,observe,cuda,models,posterior,dense,continuation,bank,np)
from mx_wwissue import LABELS as OLD
from mx_wlgrade import DENSE,GROUP,generated,parent_metrics
ROOT=tuple([4270031,4270032,*ROOTS])
S=F+("mx_wwtest.py","mx_wlgrade.py","mx_wfgrade.py","mx_wwcross.py",
    DIR.parents[1]/"work/experiments/r39/ww_cross.md",DIR/"wwtest/summary/done.json")
def files(r,j):
    a=which(r,j)
    if r in ROOT:return tuple(DIR/g/a/"done.json"for g in
      (("wwbase","wwlook","wwtest")if r in ROOTS else ("wwissue","wwgrade")))+(
       ()if r in ROOTS else tuple(DIR/"wlprice"/which(r,h)/"done.json"for h in range(j,j+STEP*4,STEP)))
    raise ValueError
def records(r,j,h):
    g,b=which(r,j),which(r,h)
    def get(t,f):return np.load(verify(DIR/t/g)/f)
    if r in ROOTS:
        d=dict(get("wwbase",b+".npz"))
        a=get("wwlook",b+".npz")["selected"]
        y=get("wwtest","cost.npz")["score"][h-j:h-j+STEP];keys=NEW
    else:
        v=dict(np.load(verify(DIR/"wlprice"/b)/"plans.npz"))
        d=dict(params=v["params"],pre=v["plans"][:,SLOT],valid=v["valid"][:,SLOT])
        a=get("wwissue",b+".npz")["choices"]
        y=get("wwgrade","scored.npz")["y"][h-j:h-j+STEP];keys=OLD
    direct=lambda k:keys.index(k+"_direct")
    active=lambda k:keys.index(k+("_look"if r in ROOTS else "_look16"))
    ix=[i for k in METHODS for i in (direct(k),active(k))]
    return d,a[:,ix].astype(int),y[:,ix],y[:,0]
@torch.no_grad()
def observation(d,z,r,h,nets):
    x=d["params"];pre=PRE[d["pre"]]
    packet=observe(r,h,x,d["pre"][:,None])[:,0]
    a=continuation(x,np.repeat(pre[:,None],4,axis=1),K[z,0],r,h)
    assert torch.equal(a[...,:8],packet[:,None].expand_as(a[...,:8]))
    f,V,H=models(d,GRID,40);n=len(x);N=32*REPEAT
    t=dict(x=x,first=dense(f),pre=np.broadcast_to(pre[:,None],(n,8,5)).copy())
    scores=[];picked=[]
    for m,k in enumerate(METHODS):
        p=posterior(t,dense(packet),nets if not m else [],k)
        revision=[];brakes=[]
        for i in (0,1):
            j=2*m+i;coef=cuda(K[z[:,j],0]).flatten(1)
            q=((coef+1.5)*2.).round().long();brakes.append(coef)
            pred=H.transpose(1,2)[torch.arange(n,device="cuda")[:,None],q]
            obs=a[:,j].reshape(n,N,22)[...,8:]
            ll=-.5*(((obs[:,:,None]-pred)/cuda(np.tile(NOISE,7)))**2).sum(-1)
            b=(p.clamp_min(1.e-200).log()+ll).softmax(-1)
            revision.append(b);scores.append((b@cuda(GRID[:,:3])).reshape(n,32,8,3))
        for i in (0,1):
            good=torch.as_tensor(d["valid"],device="cuda")[:,None]&(cuda(K[:,0])[None,None]==brakes[i][...,None])
            for j in (0,1):
                chosen=(revision[j]@V).masked_fill(~good,torch.inf).argmin(-1).reshape(n,32,8)
                decision=chosen.cpu().numpy()
                np.testing.assert_array_equal(K[decision,0],K[z[:,2*m+i],0])
                if i==j:np.testing.assert_array_equal(z[:,2*m+i],decision)
                picked.append(decision)
    return np.stack(picked,1).reshape(n,2,2,2,32,8),torch.stack(scores,1).cpu().numpy().reshape(n,2,2,32,8,3)
def score(r,h,d,z,point,y):
    n=len(z);world,_=generated(r,h,n)
    x=d["params"];tape=PRE[d["pre"]][:,None]
    cost=bank(x,tape,world,DENSE)[2].cpu().numpy()[:,0]
    ix=np.arange(n).reshape(n,1,1,1,1,1)
    true=cost[ix,np.arange(32)[None,None,None,None,:,None],z,:3]
    assert true.shape==(n,2,2,2,32,8,3)
    diag=np.stack([true[:,a,b,b]for a in (0,1)for b in (0,1)],1)
    err=abs(diag-y).max();assert err<1.e-9,err
    delta=point-world[:,None,None,:,None,:3]
    return true,delta,err
def work(r,j,out):
    setup(64888);nets=load("joint","cuda")
    vals=[];errors=[];checks=[];changes=[];base=[]
    for h in range(j,j+4*STEP,STEP):
        d,u,y,v0=records(r,j,h)
        z,rev=observation(d,u,r,h,nets)
        t,e,v=score(r,h,d,z,rev,y)
        vals.append(t);errors.append(e);checks.append(v)
        changes.append(z[:,:,:,0]!=z[:,:,:,1]);base.append(v0)
    np.savez(out/"cross.npz",y=np.concatenate(vals),err=np.concatenate(errors),
            changed=np.concatenate(changes),base=np.concatenate(base))
    result(dict(r=r,j=j,n=4*STEP,score_gap=max(checks)))
def units():return [(r,j)for r in ROOT for j in range(0,COUNT,STEP*4)]
def close(out):
    d=[];records=[]
    for r,j in units():
        p=dep(which(r,j));d.append(dict(np.load(p/"cross.npz")))
        records.append(json.loads((p/"result.json").read_text()))
    H,z,a,b=[np.concatenate([v[k]for v in d])for k in ("y","err","changed","base")]
    n=len(H);assert n==4096
    status=[];pairs=[];closure=0.
    for sample,sel in (("427",slice(0,2048)),("431",slice(2048,None)),("all",slice(None))):
        count=len(z[sel]);values=[];contrast=[]
        for group,ix in GROUP.items():
            for j,k in enumerate(METHODS):
                Y=H[sel,j]
                get=lambda i,h:np.take(Y[:,i,h,:,:,0],ix,axis=1)
                DD,DA,AD,AA=[get(i,h)for i in (0,1)for h in (0,1)]
                diff=DD-AA;shift=DD-AD;info=AD-AA
                signal=DD-DA;roll=DA-AA
                closure=max(closure,float(abs(diff-shift-info).max()),float(abs(diff-signal-roll).max()))
                score=parent_metrics(np.concatenate([b[sel,None],Y.reshape(count,4,32,8,3)],1),ix)
                probes=np.take(a[sel,j],ix,axis=2)
                msg=np.take(z[sel,j],ix,axis=2)
                status.append(dict(scope=sample,group=group,model=k,n=count,total=count*8*len(ix),
                    changed_D=probes[:,0].sum(),changed_A=probes[:,1].sum(),
                    **{lab:int(score["joint"][:,i+1].sum())for i,lab in enumerate(("DD","DA","AD","AA"))}))
                for label,metric in (("net",diff),("brake_given_D",shift),("signal_given_A",info),
                       ("signal_given_D",signal),("brake_given_A",roll),("interaction",info-signal)):
                    values.append(metric.mean((1,2)));contrast.append((group,k,label))
                for h,label in enumerate(("inertia","load","mix")):
                    rmse=np.sqrt(np.mean(msg[...,h]**2,(2,3)))
                    values.append(rmse[:,0]-rmse[:,1]);contrast.append((group,k,label))
        M=np.stack(values,1);draws=[];rng=np.random.default_rng(64889)
        for _ in range(32):
            W=np.hstack([rng.multinomial(COUNT,np.full(COUNT,1./COUNT),size=500)for _ in range(count//COUNT)])
            draws.append((W@M)/count)
        for col,((group,k,label),(lo,hi))in enumerate(zip(contrast,np.quantile(np.vstack(draws),[.025,.975],axis=0).T)):
            v=M[:,col]
            pairs.append(dict(scope=sample,group=group,model=k,metric=label,n=count,value=v.mean(),low=lo,high=hi,
                      better=(v>1.e-8).sum(),worse=(v< -1.e-8).sum()))
    export(out/"contrast.csv",pairs);export(out/"actions.csv",status)
    assert closure<1.e-9
    result(dict(n=n,roots=ROOT,checks=n*4*32*8,cells=n*8*32*8,closure=closure,
          score_gap=max(v["score_gap"]for v in records)))
def plan():
    q={which(r,j):Task("mx_wwcross.py",(r,j),files=S+files(r,j),gpu=4500)for r,j in units()}
    q["summary"]=Task("mx_wwcross.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
