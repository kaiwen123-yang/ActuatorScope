"""Whiten common physical coefficients for a set of B+C estimates with different pose weights.
No outcome labels are used here. At one history only all members see the same packet prefix."""
from wj_learn import batch,transforms,B_inputs as design,encode,start
from wj_project import solve
from mx_wjfit import S,KINDS,SEEDS,key,load,tensors,torch,np,DIR,verify
from zx_joint import map_to_tape
from zs_basis import matrix
F=S+("mx_wjfit.py","wj_inverse.py","zx_joint.py","zs_basis.py",DIR/"wjfit/summary/done.json",
      DIR.parents[1]/"work/experiments/r39/wj_trial.md",
    *tuple(DIR/"wjfit"/key(k,j)/"done.json"for k in KINDS for j in SEEDS),
    *tuple(start(k,j)/"done.json"for k in KINDS for j in SEEDS))
def levels(a):return abs(a).max(-1)
def normalize(v):return v/np.maximum(1.e-12,levels(v)[...,None])
def common(A,d,R):
    # Shapes [history,seed,constraint,48], [history,seed,48], [history,seed,60,48].
    n,m=A.shape[:2]
    assert A.shape[-1]==48 and R.shape==(n,m,60,48)and not R[:,:,:12,:].any()
    q=R[:,:,12:];first=q[:,0:1]
    M=np.linalg.solve(q,np.broadcast_to(first,q.shape))
    L=np.linalg.cholesky((M.swapaxes(-1,-2)@M).mean(1))
    P=np.linalg.inv(L.swapaxes(-1,-2))
    V=M@P[:,None]
    err=abs((V.swapaxes(-1,-2)@V).mean(1)-np.eye(48)).max()
    same=abs(q@V-first@P[:,None]).max()
    assert max(err,same)<1.e-8
    cone=(A@V).reshape(n,-1,48)
    desire=(V.swapaxes(-1,-2)@d[...,None]).mean(1)[...,0]
    y,lam,adj,e=solve(cone,desire)
    actions=(V@y[:,None,:,None])[...,0]
    p=R@actions[...,None]
    parity=abs(p-p[:,:1]).max()
    norm=abs(actions).max((1,2))
    out=p[:,0,:,0]/np.maximum(1.e-12,norm[:,None])
    assert parity<1.e-8 and np.isfinite(out).all()
    # Confirm the margin directly in each original coordinate system.
    lhs=(A@actions[...,None])[...,0]
    mask=(np.linalg.norm(A,axis=-1)>1.e-10)&(e[:,None,None,4]==0.)
    residual=np.max(np.where(mask,lhs+.16,0.),axis=(1,2))
    assert residual.max()<1.e-5
    return out,e,dict(error=float(max(err,same,parity)),primal=float(residual.max()))
def prepare(x,K,s):
    return (*design(encode(x),s,K),x["response"],transforms(x))
@torch.no_grad()
def strategy(v,models,device="cpu",wave=False):
    args=tensors(v,device)
    curves=[];solutions=[]
    for net,s in models:
        data,out=net(*args)
        g=tuple(x.detach().cpu().numpy().astype(float)for x in out)
        solutions.append(g)
        curves.append({field:data[t].cpu().numpy()for t,field in enumerate(("z","W","G"))if t==2 or wave})
    v,E,A,d,R=map(lambda q:np.stack(q,1),zip(*solutions))
    coeff,e,verify0=common(A,d,R)
    plans=(R@normalize(v)[...,None])[...,0]
    assert not coeff[:,:12].any()
    forecast={k:np.mean([w[k]for w in curves],0)for k in curves[0]}
    status=dict(same=verify0["error"],primal=verify0["primal"],invalid=int((e[:,4]!=0.).sum()),
           members=int((E[...,4]!=0.).sum()),condition=float(np.linalg.cond(R[:,:,12:]).max()))
    return dict(joint=coeff,members=plans,mean=plans.mean(1),**forecast),status
def policy(x,K,models):
    q={k:v[None,None]for k,v in x.items()}
    t=prepare(q,K[None,None],models[0][1])
    d,check=strategy(t,models)
    y=[d["joint"][0],d["mean"][0],*d["members"][0]]
    return list(map(map_to_tape,y)),check
