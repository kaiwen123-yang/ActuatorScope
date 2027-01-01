"""Evaluate the N and A prefix choices at alternative supports. Use only the first three real packets."""
from mx_uaprice import *
from ye_price import NOISE,cuda
from mx_flow import TOP
SUPPORT=96
NODES=64
def hypotheses(seed):
    rng=np.random.default_rng(seed)
    q=rng.uniform(size=(SUPPORT,5));q[:32,2]=np.arange(32)%2
    q[:64,3:]=.5
    return q*np.array([.10,.10,1.,.06,.001])+np.array([.95,.95,0.,.09,.0055])
def price(infer3,H,C,mask,a,obs,planes,values,epsilon):
    # posterior distribution over alternative mechanisms after packet three
    i,j=torch.where(a[:,:,0]!=a[:,:,1]);out=torch.zeros(a.shape[:2],dtype=H.dtype,device=H.device)
    if not len(i):return out
    P=posterior(torch.ones((len(H),1,SUPPORT),device=H.device,dtype=H.dtype)/SUPPORT,
                obs,planes[:,None,:,0,0,:6])
    def loss(ix,seq,u):
        w=P[ix,seq];b=infer3[ix,seq]
        mu=planes[ix,:,u,0,6:10];z=H[ix,:,u,0,6:10]
        dev=cuda(np.tile(NOISE,2))
        v=(mu[:,:,None,:]-z[:,None,:,:])/dev
        ll=-.5*(v*v).sum(-1)[:,:,None,:]-torch.einsum("bijd,ld->bilj",v,epsilon)
        p=(ll+b[:,None,None,:].clamp_min(1.e-200).log()).softmax(-1)
        cost=p.flatten(1,2)@C[ix,:,u]
        pick=cost.masked_fill_(~mask[ix,None,u],torch.inf).argmin(-1).reshape(len(ix),SUPPORT,NODES)
        realized=values[ix,:,u].gather(2,pick).mean(-1)
        return (w*realized).sum(1)
    for k in range(0,len(i),24):
        ix=i[k:k+24];seq=j[k:k+24]
        left,right=a[ix,seq].unbind(-1)
        out[ix,seq]=loss(ix,seq,left)-loss(ix,seq,right)
    return out
def guard(r,j,h,d,m,first):
    streams=[];n=len(m)
    w,e=noise(r,h,n);live=grid(d,w,DENSE)[0][:,:,0,0,:6]
    H,V=grid(d,GRID,40);C=V[...,0].flatten(3);mask=torch.as_tensor(m,device="cuda")
    for seed in (73911,73912):
        W,Z=grid(d,hypotheses(seed),40);values=Z[...,0].flatten(3)
        rng=np.random.default_rng(seed+101);t=rng.normal(size=(NODES//2,4));eps=cuda(np.r_[t,-t])
        delta=[]
        for l,s in enumerate(SCALES):
            bits=(live[:,:,None]/s+e[...,:6]).flatten(1,2);p=forecast3(H/s,bits)
            a=torch.as_tensor(first[l],device="cuda",dtype=torch.long)
            delta.append(price(p,H/s,C,mask,a,bits,W/s,values,eps).cpu().numpy())
        streams.append(delta)
        del W,Z,values
    v=np.stack(streams,-1)
    assert np.isfinite(v).all()and (v[first[...,0]==first[...,1]]==0.).all()
    return v
def group(r,j,out):
    setup(73945);p=verify(DIR/"uaprice"/which(r,j));parts=[];count=0
    for h in range(j,j+4*STEP,STEP):
        with np.load(p/(which(r,h)+".npz"))as f:first=(f["cmd"][:,:,:,[1,2]]//49).copy()
        z=guard(r,j,h,*material(r,j,h),first)
        parts.append(z);count+=int((first[...,0]!=first[...,1]).sum())
    np.savez(out/"gate.npz",delta=np.concatenate(parts,1))
    result(dict(changes=count,n=4*STEP,peak=torch.cuda.max_memory_allocated()/1.e6))
F=AF+("mx_uhvalue.py","mx_uaval.py",TOP/"experiments/r39/uh_active.md",DIR/"uaval/summary/done.json")
def links(r,j):return (*assets(r,j),DIR/"uaprice"/which(r,j)/"done.json")
def plan():
    q={which(r,j):Task("mx_uhvalue.py",(r,j),files=F+links(r,j),gpu=12000)for r,j in pieces()}
    q["summary"]=Task("mx_uhvalue.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in pieces()]
        result(dict(n=sum(q["n"]for q in a),changed=sum(q["changes"]for q in a),nodes=NODES,mechanisms=SUPPORT,peak=max(q["peak"]for q in a)))
    else:group(*map(int,sys.argv[1:]),out)
