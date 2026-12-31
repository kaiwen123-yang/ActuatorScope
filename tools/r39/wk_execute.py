"""Score already accepted finite controls. Potential interpolations are screened before execution."""
from mx_wkfit import KINDS,SEEDS,load,key,design,tensors,torch,F,DIR,verify,np
from zf_retract import verify_trials,feasible
from mx_wkdesign import coeff
from zs_basis import matrix
S=F+("mx_wkfit.py","wk_execute.py","zf_retract.py",DIR/"wkfit/summary/done.json",
     *tuple(DIR/"wkfit"/key(k,j)/"done.json"for k in KINDS for j in SEEDS),
     DIR.parents[1]/"work/experiments/r39/wk_search.md")
def setup(k,models):
    return tensors(design(k,models[0][1]),"cpu")
def evalscores(i,z,models):
    proposals=[];scores=[]
    for m,spec in models:
        v=m(*i,z);proposals.append((v[0]*m.unit,v[1].sigmoid(),v[2].sigmoid()))
        scores.append(m.utility(v))
    return torch.stack(scores).mean(0),tuple(torch.stack(x).mean(0)for x in zip(*proposals))
def guess(d,z,models):
    with torch.no_grad():
        x=setup(d,models)
        q=torch.as_tensor(z,dtype=torch.float32)
        y,a=evalscores(x,q,models)
        return y.cpu().numpy(),tuple(v.cpu().numpy()for v in a)
def weights(d,z,models):
    c=torch.as_tensor(z,dtype=torch.float32)
    args=setup(d,models)
    with torch.no_grad():
        q=evalscores(args,c,models)[0]
        k=q.argmax(-1)
        best=torch.nn.functional.one_hot(k,c.shape[-2]).float()
        x=torch.stack((q*0.,7.*(q-q.mean(-1,keepdim=True)),best*3.5),-2)
    a=torch.zeros_like(x);v=torch.zeros_like(x)
    old=[];prior=[];guide=[]
    for j in range(13):
        x=x.detach().requires_grad_(True)
        p=x.softmax(-1);w=p@c
        value=evalscores(args,w,models)[0]
        if j in (0,4,8,12):
            old.append(p.detach());prior.append(value.detach())
        if j==12:break
        g=torch.autograd.grad(value.sum(),x)[0]
        guide.append(float(abs(g).max()))
        a=.88*a+.12*g;v=.97*v+.03*g*g
        x=x+.30*(a/(1.-.88**(j+1)))/((v/(1.-.97**(j+1))).sqrt()+1.e-7)
    t=torch.cat(old,-2).numpy();s=torch.cat(prior,-1).numpy()
    assert abs(t.sum(-1)-1.).max()<1.e-5 and t.min()>=0.
    assert np.isfinite(s).all()and np.isfinite(guide).all()
    t=t.astype(float);t/=t.sum(-1,keepdims=True)
    return t,s,q.numpy()
def screen(ctx,v):
    return (abs(v).max((1,2))>1.e-10)&feasible(verify_trials(ctx,v).max(1))
def choose(ctx,d,a,models):
    valid=abs(a).max((1,2))>1.e-10
    if not valid.any():
        return [a[0]]*3,dict(nonzero=0,improve=0.,coefs=0,valid=0,source=-1)
    U=a[valid]
    z=coeff(U);x={k:v[None]for k,v in d.items()}
    w,v,q=weights(x,z[None],models)
    proposals=(w[0]@U.reshape(len(U),-1)).reshape(-1,39,6)
    assert abs(proposals).max()<=abs(U).max()+1.e-10
    flags=screen(ctx,proposals)
    top=q[0].argmax();base=U[top]
    best=int(np.where(flags,v[0],-np.inf).argmax())
    take=bool(flags[best]and v[0,best]>q[0,top]+1.e-7)
    final=proposals[best]if take else base
    mean=proposals[0]if flags[0]else base
    return [base,mean,final],dict(nonzero=int(take),improve=max(0.,float(v[0,best]-q[0,top]))if take else 0.,
           coefs=int((w[0,best]>.01).sum())if take else 1,valid=int(flags.sum()),source=int(np.flatnonzero(valid)[top]))
