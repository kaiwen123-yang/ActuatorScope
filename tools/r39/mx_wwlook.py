"""Counterfactual lookahead on a separate mixture of continuous, uncertain devices.
The true test model only supplies the first four readings and, after braking, the later seven."""
from mx_wwbase import ROOTS,COUNT,STEP,which,pieces
from mx_wwissue import (METHODS,SLOT,INDEX,SRC,PRE,K,NOISE,GRID,bank,observe,posterior,price,respond,continuation,
  torch,np,setup,load,cuda,DIR,verify,result,dep,Task,export,json,os,sys,time,Path,checksum,REPEAT)
from wl_feedback import sensor
F=SRC+("mx_wwbase.py","mx_wwlook.py",DIR/"wwbase/summary/done.json",
     DIR.parents[1]/"work/experiments/r39/ww_repeat.md")
TEST=("direct","look","pooled","strict","bound")
LABELS=("old",)+tuple(k+"_"+a+b for k in METHODS for a in TEST for b in ("_fixed",""))
def settings():
    # Common quadrature, independent of evaluation identifiers and hidden test assignments.
    g=np.random.default_rng(64791)
    def spread(n):return (g.permutation(n)+g.random(n))/n
    V=[]
    for i in range(3):
        s=spread(24)if i else np.arange(24)%2
        w=.09+.06*spread(24)if i==2 else np.full(24,.12)
        t=.0055+.001*spread(24)if i==2 else np.full(24,.006)
        V.append(np.stack((.95+.10*spread(24),.95+.1*spread(24),s,w,t),1))
    noise=g.normal(size=(8,14))
    return np.vstack(V),np.vstack((noise,-noise))*np.tile(NOISE,7)
def models(d,grid,steps):
    x=d["params"];u=PRE[d["pre"]][:,None];n=len(x)
    sig,_,V=bank(x,u,grid,steps)
    cfg=np.broadcast_to(grid,(n,len(grid),5)).copy()
    actions=np.broadcast_to(K[INDEX[:,0],0],(n,1,len(grid),7)).copy()
    h=sensor(x,cfg,u,actions,steps)
    assert (h[...,:8]-sig[:,:,:,None]).abs().max()<1.e-10
    return sig[:,0],V[:,0,:,:,0],h[:,0,:,:,8:]
def dense(a):return a[:,None].expand(len(a),SLOT+1,*a.shape[1:])
def study(d):
    f,v,h=models(d,GRID,40);g,z=settings()
    x,w,b=models(d,g,80)
    pre=PRE[d["pre"]]
    t=dict(x=d["params"],pre=np.broadcast_to(pre[:,None],(len(pre),SLOT+1,5)).copy(),first=dense(f),
           cost=dense(v),seq=dense(h),mask=dense(torch.as_tensor(d["valid"],device="cuda")))
    return t,(x,w,b,cuda(z))
def impact(t,design,p,h,z):
    x,w,b,e=design
    orig=z[...,0];other=z[...,1]
    i,j=torch.where(cuda(K[:,0])[orig]!=cuda(K[:,0])[other])
    ret=torch.zeros((*orig.shape,4),device="cuda",dtype=torch.float64)
    if not i.numel():return ret
    ss=cuda(np.tile(NOISE,7));me=cuda(np.tile(NOISE,4));table=torch.as_tensor(INDEX,device="cuda")
    def forecast_cost(A,B,act):
        # Outer model chooses the trajectory and scores it. The original controller performs the stop decision.
        idx=torch.round((cuda(K[:,0])[act]+1.5)*2).long()
        prior=p[A,B]
        y=(b[A,:,idx][:,:,None]+e).flatten(1,2)
        Y=t["seq"][A,SLOT,:,idx]
        err=((y[:,:,None]-Y[:,None])/ss).square().sum(-1)
        posterior=(prior[:,None].clamp_min(1.e-200).log()-.5*err).softmax(-1)
        allowed=t["mask"][A,SLOT]
        choices=table[idx]
        cost=t["cost"][A,SLOT].gather(2,choices[:,None].expand(-1,27,-1))
        risk=posterior@cost
        z=risk.masked_fill(~allowed.gather(1,choices)[:,None],torch.inf).argmin(-1)
        stop=choices.gather(1,z)
        val=w[A].gather(-1,stop.reshape(len(A),72,len(e)))
        return val.mean(-1)
    for low in range(0,len(i),128):
        a=i[low:low+128];u=j[low:low+128]
        weight=-.5*((x[a]-h[a,u,None])/me).square().sum(-1)
        q0=forecast_cost(a,u,orig[a,u]);q1=forecast_cost(a,u,other[a,u])
        gain=q0-q1
        margin=(weight.softmax(-1)*gain).sum(-1)
        parts=(weight.reshape(len(a),3,24).softmax(-1)*gain.reshape(len(a),3,24)).sum(-1)
        assert torch.all(margin>=parts.amin(-1)-1.e-10)and torch.all(margin<=parts.amax(-1)+1.e-10)
        ret[a,u]=torch.cat((margin[:,None],parts),1)
    return ret
@torch.no_grad()
def lock(d,r,j,net):
    t,design=study(d)
    h=observe(r,j,d["params"],d["pre"][:,None])[:,0];s=h.flatten(1,2)
    choices=[];belief=[];checks=[];errors=[]
    for k in METHODS:
        p=posterior(t,dense(h),net if k=="joint"else [],k)
        z,terms,gap,_,diff=price(t,p)
        v=impact(t,design,p,s,z)
        active=v[...,0]>1.e-6;strict=(v[...,1:]>1.e-6).all(-1)
        assert not (strict&~active).any()
        answers=(z[...,0],z[...,1],torch.where(active,z[...,1],z[...,0]),torch.where(strict,z[...,1],z[...,0]),z[...,3])
        choices.extend(answers);belief.extend([p]*len(answers))
        checks.append(torch.cat((v,terms[:,:,1],diff[...,None].double()),-1));errors.append(gap)
    pre=PRE[d["pre"]][:,None]
    brakes=torch.stack(choices,1).reshape(len(h),-1,32,REPEAT)
    signals=continuation(t["x"],np.repeat(pre,len(choices),1),K[brakes.cpu().numpy(),0],r,j)
    assert torch.equal(signals[...,:8],h[:,None].expand_as(signals[...,:8]))
    old=torch.as_tensor(d["old"]%7,device="cuda")[:,None].expand_as(choices[0])
    issued=[old]
    for u,(prior,a)in enumerate(zip(belief,choices)):
        issued.extend((a,respond(t,prior,a,signals[:,u])))
    selected=torch.stack(issued,1).reshape(len(h),len(LABELS),32,REPEAT).cpu().numpy()
    assert np.array_equal(K[selected[:,1::2],0],K[selected[:,2::2],0])
    assert d["valid"][np.arange(len(h))[:,None,None,None],selected[:,1:]].all()
    return dict(selected=selected.astype("B"),checks=torch.stack(checks,1).cpu().numpy()),dict(
            root=r,start=j,read4=checksum(h),read11=checksum(signals),maxerr=max(errors))
def work(r,j,out):
    start=time.perf_counter();setup(64792);net=load("joint","cuda")
    p=verify(DIR/"wwbase"/which(r,j));records=[]
    for h in range(j,j+4*STEP,STEP):
        d=dict(np.load(p/(which(r,h)+".npz")))
        z,q=lock(d,r,h,net)
        np.savez(out/(which(r,h)+".npz"),**z);records.append(q)
    result(dict(root=r,start=j,items=records,n=4*STEP,seconds=time.perf_counter()-start,
               peak_mb=torch.cuda.max_memory_allocated()/1.e6))
def plan():
    q={which(r,j):Task("mx_wwlook.py",(r,j),files=F+(DIR/"wwbase"/which(r,j)/"done.json",),gpu=7500)for r,j in pieces()}
    q["summary"]=Task("mx_wwlook.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in pieces()]
        result(dict(n=sum(v["n"]for v in rows),methods=len(LABELS),error=max(t["maxerr"]for v in rows for t in v["items"]),
            peak_mb=max(v["peak_mb"]for v in rows)))
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
