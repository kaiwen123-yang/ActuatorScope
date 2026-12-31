"""Price the first reversal before its observation can be used. The scorer is isolated in mx_yegrade."""
from mx_yemask import (MF,ROOTS,STEP,COUNT,which,source,grid,GRID,PRE,torch,np,cuda,setup,
                       DIR,verify,dep,Task,result,os,sys,json,time,Path,pieces,export)
from mx_ws7act import checksum,load,F as PREV
from ws7_grid import DENSE,noise,NOISE,bank
from mx_wwissue import probability
from ws7_policy import posterior,forecast,decide,ALL as OLD
PF=tuple(dict.fromkeys(MF+PREV+("ye_price.py","mx_ws7act.py","mx_ws7value.py","ws7_policy.py",
      "mx_yemask.py","mx_yeprep.py",DIR/"yemask/summary/done.json")))
AT=(4,5,6,7)
NAMES=("DD","NN","AA","NA","AN")
BACKENDS=("physics","joint")
CONTROL=("D","N","A")
BMARK=("joint_look_seven","physics_look_seven","joint_look","physics_look","joint_direct_seven","physics_direct_seven")
def moments(n,device="cuda"):return torch.arange(n,device=device)[:,None]
def forecast3(H,obs):
    n=len(H)
    return posterior(torch.ones((n,256,27),device=H.device,dtype=H.dtype)/27.,obs[:,:,:6],H[:,None,:,0,0,:6])
def prepare(P,C,valid):
    n,g,M=P.shape
    # [parent, packet stream, reversal and first brake, remaining brake and stop]
    q=(P@C.flatten(2)).view(n,g,49,49)
    q.masked_fill_(~valid[:,None],torch.inf)
    B,U=q.min(-1)
    best,D=B.min(-1)
    low=P@C.masked_fill(~valid[:,None],torch.inf).amin(-1).nan_to_num(posinf=1.e5)
    assert torch.isfinite(best).all()
    promising=(low<best[...,None]-1.e-9)&(valid.sum(-1)>1)[:,None]
    # Keeping D in the integration improves the expectation estimate when all rivals have been discarded.
    promising.scatter_(-1,D[...,None],True)
    promising &= (valid.sum(-1)>1)[:,None]
    return B,U,D,low,torch.where(promising)
def prices(P,H,C,valid,shape,t,draws):
    B,U,D,low,indices=shape
    i,y,a=indices;A=B.clone();N=B.clone();gap=0.
    mu=H[:,:,:,0,6:2*t].transpose(1,2)/cuda(np.tile(NOISE,t-3))
    if t==4:assert torch.equal(mu,mu[:,:1].expand_as(mu))
    def integrate(ix,iy,target,source):
        ret=[]
        batch=384 if draws<=16 else 96
        for j in range(0,len(ix),batch):
            sl=slice(j,j+batch);ii=ix[sl];h=iy[sl];u=target[sl];v=source[sl]
            kernel=probability(mu[ii,v],draws)
            post=kernel*P[ii,h,None]
            q=post@C[ii,:,u]
            r=q.masked_fill_(~valid[ii,None,u],torch.inf).amin(-1).sum(-1)
            ret.append(r)
        return torch.cat(ret)
    if len(i):
        w=integrate(i,y,a,a)
        A[i,y,a]=w;N[i,y,a]=w
        if t>4:
            q=D[i,y];change=(q//7!=a//7)if t==5 else (q!=a)
            if change.any():
                ii,yy,aa,qq=[u[change]for u in (i,y,a,q)]
                v=integrate(ii,yy,aa,qq)
                N[ii,yy,aa]=v
        gap=max(float(max((q[i,y,a]-B[i,y,a]).max(),(low[i,y,a]-q[i,y,a]).max()))for q in (A,N))
    def take(v,j):return v.gather(2,j[...,None]).squeeze(-1)
    def choose(v):
        x=take(v,D)-v.amin(-1)
        return torch.where(x>1.e-9,v.argmin(-1),D)
    n=choose(N);u=choose(A)
    if t==4:assert torch.equal(n,u)
    gain=torch.stack((take(A,D)-take(A,u),take(A,n)-take(A,u),take(B,u)-take(B,n)),2)
    # N may choose a proposal that was fully known without any possible re-decision.
    assert gap<1.e-6 and float(gain[:,:,:2].min())>=-1.1e-9
    return (D,n,u),gain,max(0.,gap),len(i)
def future(H,e,b,t):
    n=len(H);V=moments(n);ids=torch.arange(32,device=H.device).repeat_interleave(8)[None]
    return H[V,ids,b,0,8:2*t]+e.flatten(1,2)[...,8:2*t]
def late(P4,H,C,valid,lock,live,err,t):
    i=moments(len(H))
    streams=[future(live,err,b,t)for b in lock]
    def resolve(B):
        posts=[posterior(B,s,H[i,:,b,0,8:2*t])if t>4 else B for b,s in zip(lock,streams)]
        q=[]
        for a,j in ((0,0),(1,1),(2,2),(1,2),(2,1)):
            # Off diagonal posterior exchange is deliberately outside the deployed choices.
            x=lock[a]
            fees=(posts[j][:,:,None]@C[i,:,x]).squeeze(2)
            pick=fees.masked_fill_(~valid[i,x],torch.inf).argmin(-1)
            q.append(x*49+pick)
        if t==4:assert torch.equal(q[1],q[2])
        return torch.stack(q,2)
    a=torch.stack([resolve(B)for B in P4],2)
    return a,torch.stack(streams,2)
def extract(d,valid,r,h,nets,draws=16,legacy=True):
    n=len(valid);x=d["params"];p=PRE[d["pre"]]
    H,V=grid(d,GRID,40);C=V[...,0].flatten(3)
    m=torch.as_tensor(valid,device="cuda");worlds,e=noise(r,h,n)
    live=grid(d,worlds,DENSE)[0]
    f=live[:,:,0,0,None,:8]+e[...,:8];obs=f.flatten(1,2)
    P=forecast3(H,obs)
    shape=prepare(P,C,m);B,U,D,low,indices=shape
    P4=[posterior(P,obs[...,6:8],H[:,None,:,0,0,6:8]),
        forecast("joint",nets,cuda(x).float(),cuda(p).float(),obs.float(),H[:,:,0,0,:8].float()).double()]
    # The fourth reading is never seen by prices(). Verify agreement with a single uniform-prior update.
    check=posterior(torch.ones_like(P)/27.,obs,H[:,None,:,0,0,:8])
    assert float(abs(check-P4[0]).max())<1.e-9
    decisions=[];fixed=[];expected=[];records=[];gaps=[]
    for t in AT:
        moves,g,gap,_=prices(P,H,C,m,shape,t,draws)
        programs,streams=late(P4,H,C,m,moves,live,e,t)
        start=torch.stack(moves,-1)
        blind=start*49+U.gather(2,start)
        assert torch.equal(programs[:,:,:,:3]//49,start[:,:,None].expand(-1,-1,2,-1))
        assert torch.equal(programs[:,:,:,3:]//49,start[:,:,None,1:].expand(-1,-1,2,-1))
        decisions.append(programs);fixed.append(blind);expected.append(g);gaps.append(gap);records.append(checksum(streams))
    a=torch.stack(decisions,2);b=torch.stack(fixed,2)
    assert m.flatten(1).gather(1,a.flatten(1)).all()and m.flatten(1).gather(1,b.flatten(1)).all()
    values=dict(issued=a.cpu().numpy().astype("i2"),committed=b.cpu().numpy().astype("i2"),
        gain=torch.stack(expected,2).cpu().numpy())
    if legacy:
        old=valid.reshape(n,7,7,7,7)[np.arange(n),d["pre"]%7]
        ref=decide(d,old,r,h,nets)[0]["program"]
        ref=ref[:,[OLD.index(k)-1 for k in BMARK]].reshape(n,len(BMARK),256).transpose(0,2,1)
        values["locked"]=(ref+343*(d["pre"]%7)[:,None,None]).astype("i2")
    return values,dict(h3=checksum(obs[...,:6]),h4=checksum(obs),suffix=records,error=max(gaps),prices=len(indices[0]))
def mask(r,j,h):
    with np.load(verify(DIR/"yemask"/which(r,j))/(which(r,h)+".npz"))as f:return f["mask"]
def signature(r,j):
    return (DIR/"yeprep"/which(r,j)/"done.json",DIR/"yemask"/which(r,j)/"done.json")
