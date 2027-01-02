"""Use the learned finite movement *before* trajectory projection, with a causal packet correction."""
from tc_core import bank,T,amplitude
from td_data import construct
from td_twin import target,tensor,Twin,torch,np
from yh_policy import direct,risks,coordinates,hard,action,mapping
from yc_solve import backtrack,normalize
EPS=2.e-6
TYPES=("paired","single","direct","nofee")
KIND=(*TYPES,"small","matched_old","matched_new","read_old","read_new","pure_new","reference")
def observed(x):
    return construct({k:v[None]for k,v in x.items()if k in ("hist","X","K","joint_M","joint_J","joint_G","joint_z","past","DG")})
def coefficients(x,banks,step=EPS,dev="cpu"):
    origin=x["alpha"][0]
    inputs=target(tensor(observed(x),dev))
    moves=.55*origin+step*np.concatenate([np.eye(48),-np.eye(48)])
    z=torch.as_tensor(moves[None],device=dev,dtype=torch.float32)
    gradients={}
    with torch.no_grad():
        for k,v in banks.items():
            y=np.stack([n(*inputs,z)["fee"][0].cpu().numpy()for n in v]).astype(float)
            jac=(y[:,:48]-y[:,48:])/(2.*step)
            assert np.isfinite(jac).all() and jac.shape==(len(v),48,30)
            gradients[k]=jac.transpose(0,2,1)
    return gradients
def revise(x,kernel,rho=.5):
    # No removal of the original physics and stress rows or the independent historical peak checks.
    q=dict(x)
    q["joint_G"]=(1.-rho)*x["joint_G"]+rho*kernel.mean(0)
    q["joint_votes"]=(1.-rho)*x["joint_votes"]+rho*kernel
    return q
def wire(x,alphas,nets):
    act=np.stack(alphas)
    inputs=target(tensor(observed(x),"cpu"))
    with torch.no_grad():
        z=torch.tensor(act[None],dtype=torch.float32)
        mean=torch.stack([n(*inputs,z)["effect"]for n in nets]).mean(0)[0].numpy().astype(float)
    planned=(act@T.T).reshape(-1,39,6)
    d=mean[...,43:49]-planned
    future=mean[...,49:]-np.einsum("tij,nj->nti",x["raw"].astype(float),d.reshape(len(act),-1))
    assert abs(future[:,:6]).max()<1.e-8
    future[:,:6]=0.
    return future
def decide(x,g,cases,grads,nets):
    original=x["alpha"][0]
    plans={};meta=[]
    for name in (*TYPES,"pure_new"):
        k="paired"if name=="pure_new"else name
        inputs=revise(x,grads[k],1. if name=="pure_new"else .5)
        d,m=direct(inputs,g,"coarse")
        v,proof=backtrack(cases,x["past"],d)
        fallback=amplitude(v)<1.e-12
        if fallback:v=original.copy()
        meta.append(np.r_[m,proof,int(fallback)]);plans[name]=v
    new=plans["paired"]
    pair,cap=normalize(cases,x["past"],[original,new])
    plans.update(small=.36*new,matched_old=pair[0],matched_new=pair[1],read_old=original,read_new=new,reference=original)
    a=np.stack([plans[k]for k in KIND])
    H=np.einsum("tca,na->ntc",x["joint_M"].astype(float),a)
    H[[KIND.index("read_old"),KIND.index("read_new")]]=wire(x,[original,new],nets)
    assert np.isfinite(H).all()and not H[:,:6].any()
    assert abs(a@T.T).max()<.00080001 and abs(amplitude(pair[0])-amplitude(pair[1]))<1.e-10
    return dict(alpha=a,H=H,proof=np.stack(meta),matched=cap)
