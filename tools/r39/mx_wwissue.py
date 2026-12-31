"""A second opportunity to gather useful information. Select braking before observing packets 5..11.
Price the expected stop decision by a normalized Gaussian-mixture quadrature in nominal model space."""
from mx_wlissue import (F,which,blocks,verify,DIR,np,torch,Task,dep,result,export,Path,os,sys,json,
    observe,REPEAT,setup,forecast,load,bank,checksum,cuda,GRID,PRE,K,NOISE,continuation,design_table)
from mx_wlbase import ROOTS,STEP,COUNT
import time
SRC=F+("mx_wlbase.py","mx_wwissue.py",DIR/"wlgrade/summary/done.json",DIR.parents[1]/"work/experiments/r39/ww_protocol.md")
INDEX=np.lexsort((K[:,1],K[:,0])).reshape(7,7)
assert np.array_equal(K[INDEX,0],np.broadcast_to(np.linspace(-1.5,1.5,7)[:,None],(7,7)))
METHODS=("joint","physics")
POLICIES=("direct","look16","look32","perfect_bound")
LABELS=("old",)+tuple(name+"_"+p+q for name in METHODS for p in POLICIES for q in ("_fixed",""))
SLOT=7
def probability(mu,N):
    n,m,d=mu.shape
    rng=np.random.default_rng([64780,N])
    half=cuda(rng.normal(size=(N//2,d)));v=torch.cat((half,-half))
    # Shape n, originating hypothesis, noise node, likelihood under each of 27 hypotheses.
    delta=mu[:,:,None]-mu[:,None]
    power=.5*delta.square().sum(-1)[:,:,None,:]+torch.einsum("nijd,ld->nilj",delta,v)
    share=(-power).softmax(-1).reshape(n,m*N,m)
    kernel=share/share.sum(-2,keepdim=True)
    assert (kernel.sum(-2)-1.).abs().max()<1.e-10
    return kernel
def posterior(table,h,net,k):
    first=table["first"][:,SLOT]
    P=forecast(k,net,cuda(table["x"]).float(),cuda(table["pre"][:,SLOT]).float(),
               h[:,SLOT].flatten(1,2).float(),first.float()).double()
    assert abs(P.sum(-1)-1.).max()<1.e-4
    return P
def price(t,P):
    # All costs in mrad. Compute the expected minimum after observing, not the minimum after averaging.
    n,s,M=P.shape;assert (s,M)==(32*REPEAT,27)
    allowed=t["mask"][:,SLOT]
    V=t["cost"][:,SLOT]
    greedy=(P@V).masked_fill(~allowed[:,None],torch.inf).argmin(-1)
    seq=t["seq"][:,SLOT]/cuda(np.tile(NOISE,7))
    ix=torch.as_tensor(INDEX,device="cuda")
    alternatives=[];stops=[];largest=0.;records=[]
    for b,ids in enumerate(ix):
        ok=allowed[:,ids]
        permitted=ok.any(-1)
        sub=V[:,:,ids]
        cost=sub.masked_fill(~ok[:,None],1.e5)
        ideal=(P@cost.amin(-1,keepdim=True)).squeeze(-1)
        v=(P@sub).masked_fill(~ok[:,None],1.e5)
        blind=v.amin(-1)
        rows=[]
        for nobs in (16,32):
            grid=probability(seq[:,:,b],nobs)
            # Integrate candidates in batches to bound memory. The row sums integrate the prior exactly.
            combined=(grid[:,:,:,None]*sub[:,None]).reshape(n,-1,M*7)
            q=[]
            for low in range(0,n,8):
                sl=slice(low,low+8)
                A=combined[sl].reshape(len(combined[sl]),-1,M,7).transpose(1,2).flatten(2)
                W=(P[sl]@A).reshape(len(A),s,-1,7)
                q.append(W.masked_fill(~ok[sl,None,None],1.e5).amin(-1).sum(-1))
            pred=torch.cat(q)
            deviation=torch.maximum(ideal-pred,pred-blind)
            largest=max(largest,float(deviation.masked_fill(~permitted[:,None],0.).max()))
            rows.append(pred)
        # An infeasible brake is never eligible for any decision.
        alternatives.append(torch.stack((blind,*rows,ideal),-1).masked_fill(~permitted[:,None,None],1.e6))
        stops.append(ids[v.argmin(-1)])
    assert largest<1.e-7,largest
    H=torch.stack(alternatives,-2);Z=torch.stack(stops,-1)
    assert torch.isfinite(H).all()
    orig=torch.round((cuda(K[:,0])[greedy]+1.5)*2).long()
    direct=H.gather(-2,orig[...,None,None].expand(-1,-1,1,4)).squeeze(-2)
    assert abs(direct[...,0]-H[...,0].amin(-1)).max()<1.e-7
    F=H.amin(-2);B=H.argmin(-2)
    B=torch.where(direct-F>1.e-9,B,orig[...,None])
    choice=Z.gather(-1,B)
    choice[...,0]=greedy
    mask=B!=orig[...,None]
    cross=Z[:,:,None,:].expand(-1,-1,4,-1).gather(-1,B[...,None]).squeeze(-1)
    assert (cross[...,1:]==choice[...,1:]).all()
    for h in range(4):
        score=H.gather(-2,B[...,h,None,None].expand(-1,-1,1,4)).squeeze(-2)
        predicted=direct[...,h]-score[...,h]
        penalty=score[...,0]-direct[...,0]
        ideal=direct[...,0]-score[...,3]
        records.append(torch.stack((mask[...,h].double(),predicted,penalty,ideal),-1))
    # For an alternate braking coefficient to win it must beat the direct *blind* value under perfect readout.
    eligible=(H[...,3]<direct[...,0,None]-1.e-9)
    eligible.scatter_(-1,orig[...,None],False)
    possible=eligible.any(-1)
    assert not (mask&~possible[...,None]).any()
    return choice,torch.stack(records,2),largest,possible,B[:,:,1]!=B[:,:,2]
def respond(t,P,plan,h):
    n,s=plan.shape;now=cuda(K[:,0])[plan];brake=((now+1.5)*2).round().long()
    pred=t["seq"][:,SLOT].transpose(1,2)[torch.arange(n,device="cuda")[:,None],brake]
    err=(h.flatten(1,2)[...,8:][:,:,None]-pred)/cuda(np.tile(NOISE,7))
    weight=(P.clamp_min(1.e-200).log()-.5*err.square().sum(-1)).softmax(-1)
    ok=t["mask"][:,SLOT,None]&(cuda(K[:,0])[None,None,:]==now[:,:,None])
    answer=(weight@t["cost"][:,SLOT]).masked_fill(~ok,torch.inf).argmin(-1)
    assert ok.gather(-1,answer[...,None]).all()
    return answer
@torch.no_grad()
def decide(r,j,net):
    d=dict(np.load(verify(DIR/"wlprice"/which(r,j))/"plans.npz"))
    t=design_table(d)
    history=observe(r,j,t["x"],d["plans"])
    locked=[];weights=[];logs=[];possible=[];dif=[];gap=0.
    for k in METHODS:
        P=posterior(t,history,net if k=="joint"else [],k)
        z,terms,e,a,b=price(t,P)
        locked.extend(z.unbind(-1));weights.extend([P]*4)
        logs.append(terms);possible.append(a);dif.append(b);gap=max(gap,e)
    n=len(history)
    issued=torch.stack(locked,1).reshape(n,-1,32,REPEAT)
    pre=np.repeat(t["pre"][:,SLOT:SLOT+1],issued.shape[1],1)
    h=continuation(t["x"],pre,K[issued.cpu().numpy(),0],r,j)
    assert torch.equal(h[...,:8],history[:,SLOT:SLOT+1].expand_as(h[...,:8]))
    answers=[torch.full_like(locked[0],0)]
    answers[0]=t["blind"][:,0,None].expand_as(answers[0])
    for a,(p,z)in enumerate(zip(weights,locked)):
        answers.extend((z,respond(t,p,z,h[:,a])))
    final=torch.stack(answers,1).reshape(n,len(LABELS),32,REPEAT)
    vals=final.cpu().numpy()
    assert np.array_equal(K[vals[:,1::2],0],K[vals[:,2::2],0])
    assert d["valid"][np.arange(n)[:,None,None,None],SLOT,vals[:,1:]].all()
    return dict(choices=vals.astype(np.uint8),estimate=torch.stack(logs,1).cpu().numpy(),
         possible=torch.stack(possible,1).cpu().numpy(),disagreement=torch.stack(dif,1).cpu().numpy()),dict(
         root=r,first=j,n=n,read4=checksum(history[:,SLOT]),read11=checksum(h),error=gap)
def batch(r,j,out,count=4):
    start=time.perf_counter();setup(64781);net=load("joint","cuda")
    records=[]
    for h in range(j,j+STEP*count,STEP):
        q,d=decide(r,h,net)
        np.savez(out/(which(r,h)+".npz"),**q);records.append(d)
    result(dict(root=r,start=j,items=records,steps=STEP*count,seconds=time.perf_counter()-start,
               memory_mb=torch.cuda.max_memory_allocated()/1.e6))
def chunks():return [(r,j)for r in ROOTS for j in range(0,COUNT,STEP*4)]
def plan():
    a={}
    for r,j in chunks():
        f=tuple(DIR/"wlprice"/which(r,b)/"done.json"for b in range(j,j+4*STEP,STEP))
        a[which(r,j)]=Task("mx_wwissue.py",(r,j),files=SRC+f,gpu=14500)
    a["summary"]=Task("mx_wwissue.py",("summary",),tuple(a))
    return a
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        v=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in chunks()]
        result(dict(n=sum(x["steps"]for x in v),choices=len(LABELS),margin=max(w["error"]for x in v for w in x["items"]),
              peak_mb=max(x["memory_mb"]for x in v),seconds=sum(x["seconds"]for x in v)))
    else:batch(int(sys.argv[1]),int(sys.argv[2]),out)
