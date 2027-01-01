"""Grid-only upper bound on the value of switching away from the locked information-neutral prefix."""
from mx_vaissue import *
from ye_price import NOISE,cuda
from mx_wlgrade import GROUP
from mx_flow import TOP
def bound_for(d,mask,r,h,ids):
    n=len(mask);H,Z=grid(d,GRID,40);C=Z[...,0].flatten(3)
    valid=torch.as_tensor(mask,device=H.device)
    w,e=noise(r,h,n);live=grid(d,w,DENSE)[0]
    f=(live[:,:,0,0,None,:6]+e[...,:6]).flatten(1,2)
    P=forecast3(H,f)
    assert C.dtype==P.dtype==torch.float64 and bool(torch.isfinite(C).all())
    best,act=C.masked_fill(~valid[:,None],torch.inf).min(-1)
    allow=valid.any(-1)
    lower=(P@best.masked_fill(~allow[:,None],0.)).masked_fill(~allow[:,None],torch.inf)
    rows=[];gap=0.
    for t,no,ac in ((5,2,3),(7,5,6)):
        pre=torch.as_tensor(ids[:,:,no]//49,device=H.device,dtype=torch.long)
        changed=(ids[:,:,no]//49)!=(ids[:,:,ac]//49)
        assert allow.gather(1,pre).all()
        own=lower.gather(2,pre[:,:,None]).squeeze(2)
        other=lower.clone().scatter_(2,pre[:,:,None],torch.inf).amin(-1)
        mu=H[:,:,:,0,6:2*t].transpose(1,2)/cuda(np.tile(NOISE,t-3))
        out=[]
        for j in range(0,n,4):
            ix=torch.arange(j,min(n,j+4),device=H.device).repeat_interleave(256)
            a=pre[ix,torch.arange(len(ix),device=H.device)%256]
            p=P[j:j+4].flatten(0,1);g=mu[ix,a];z=C[ix,:,a]
            pick=act[ix,:,a]
            v=z.gather(-1,pick[:,None,:].expand(-1,27,-1))
            reg=(v-v.diagonal(dim1=1,dim2=2)[:,:,None]).clamp_min(0.)
            static=(p[:,None,:]@z).squeeze(1).masked_fill(~valid[ix,a],torch.inf).amin(-1)
            norm=(g[:,:,None]-g[:,None,:]).square().sum(-1).sqrt()
            lp=p.clamp_min(1.e-300).log();odds=lp[:,None,:]-lp[:,:,None]
            prob=.5*torch.erfc((.5*norm.square()-odds)/(np.sqrt(2.)*norm.clamp_min(1.e-15)))
            prob=torch.where(norm==0.,(odds>=0).double(),prob)
            risk=(p[:,:,None]*prob*reg).sum((1,2))
            out.append(torch.stack((static,risk),-1))
        direct,residual=torch.cat(out).reshape(n,256,2).unbind(-1)
        loss=direct-own;gap=max(gap,float((-loss).max()))
        assert gap<1.e-7
        cost=torch.minimum(loss.clamp_min(0.),residual)
        potential=(own+cost-other).clamp_min(0.)
        assert (torch.isfinite(potential)&(potential>=0.)).all()
        rows.append(np.stack((loss.cpu().numpy(),cost.cpu().numpy(),potential.cpu().numpy(),changed),-1))
    return np.stack(rows,2),gap
def plan():
    f=AF+("mx_vmbound.py","mx_vagrade.py","mx_vaissue.py",TOP/"experiments/r39/vm_bound.md",DIR/"vagrade/summary/done.json")
    q={which(r,j):Task("mx_vmbound.py",(r,j),files=f+refs(r,j)+(DIR/"vaissue"/which(r,j)/"done.json",),gpu=6900)for r,j in pieces()}
    q["summary"]=Task("mx_vmbound.py",("summary",),tuple(q));return q
def run(r,j,out):
    setup(70928);a=[];g=[]
    for h in range(j,j+4*STEP,STEP):
        p=verify(DIR/"vaissue"/which(r,j))
        ids=np.load(p/(which(r,h)+".npz"))["ids"]
        y,e=bound_for(*material(r,j,h),r,h,ids);a.append(y);g.append(e)
    np.savez(out/"metrics.npz",y=np.concatenate(a));result(dict(n=len(a)*STEP,gap=max(g)))
def grade(out):
    parts=[dep(which(r,j))for r,j in pieces()]
    q=np.concatenate([np.load(p/"metrics.npz")["y"]for p in parts]).reshape(-1,32,8,2,4)
    rows=[]
    for label in ("primary","interior","endpoints","shift","extra"):
        for name,I in (("all",slice(None)),(str(ROOTS[0]),slice(0,COUNT)),(str(ROOTS[1]),slice(COUNT,None))):
            for j,t in enumerate((5,7)):
                z=q[I][:,GROUP[label],:,j];v=z[...,2];change=z[...,3]>0
                rows.append(dict(group=label,panel=name,packet=t,parents=len(v),total=v.size,
                        changed=int(change.sum()),possible=int((v>1.e-9).sum()),possible_parents=int((v>1.e-9).any((1,2)).sum()),
                        capped=int(((v<=1.e-9)&change).sum()),static_gap_mrad=z[...,0].mean(),
                        posterior_gap_mrad=z[...,1].mean(),upper_mrad=v.mean(),max_mrad=v.max()))
    export(out/"bounds.csv",rows)
    result(dict(n=len(q),prefixes=len(q)*256,gap=max(json.loads((p/"result.json").read_text())["gap"]for p in parts)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:run(*map(int,sys.argv[1:]),out)
