"""Local physical evidence for joint generation. Base device properties and transition/reset parameters
are conditioned on a categorical regime; no future control enters the estimator."""
from common import *
import b2_plant as b,b2_model as previous,b2_fork as f,b2_valuebase as vb,b3_basis as basis,b3_geometry as geom
from concurrent.futures import ProcessPoolExecutor
import sys
DIR=b.HOME/"joint_fields"
DIR.mkdir(exist_ok=True)
ACTIVE=previous.active().astype(float)
GAP=previous.GAP.astype(float)
PREC=np.array([3.]*6+[7.]*5+[5.]*4+[3.])
NAMES=b.LATENT
class Layout:
    epsilon=.018
    grid=np.r_[np.zeros((1,16)),np.eye(16)*epsilon,-np.eye(16)*epsilon]
def information(d,z,raw,h,sd,end):
    # The simulated signals are identically zero beyond the current cut.
    std=np.sqrt(sd**2+b.QUANT**2/12.)
    n=len(z)
    valid=np.arange(60)[None]<end[:,None]//10
    err=np.where(valid[:,:,None],h-raw[:,0],0.)/std[:,None]
    r=err.reshape(n,120)
    J=((raw[:,1:17]-raw[:,17:33])/(2*Layout.epsilon)/std[:,None,None]).reshape(n,16,120)
    weight=5./(4.+r*r)
    weighted=J*weight[:,None]
    hessian=weighted@J.transpose(0,2,1)+np.eye(16)*PREC
    rhs=(weighted@(r[:,None]+z[:,None]@J).transpose(0,2,1))[:,:,0]
    # Local score for the fixed-zero restrictions. Gaussian linearization at the shared fitted world.
    mat=hessian[:,None]*ACTIVE[None,:,:,None]*ACTIVE[None,:,None,:]+np.eye(16)*(1.-ACTIVE)[:,None]
    right=rhs[:,None]*ACTIVE
    covariance=np.linalg.inv(mat)
    m=(covariance@right[...,None])[...,0]
    scale=np.sqrt(np.diagonal(covariance,axis1=-2,axis2=-1))
    sgn,log=np.linalg.slogdet(mat)
    check((sgn>0).all(),"normal matrix")
    evidence=.5*((m*right).sum(2)-log+(np.log(PREC)*ACTIVE).sum(1))
    evidence-=evidence.max(1,keepdims=True)
    # Unconstrained conditional response directions and signed evidence in five time blocks.
    cov=np.linalg.inv(hessian)
    width=np.sqrt(np.diagonal(cov,axis1=1,axis2=2))
    basis_=cov/width[:,:,None]
    corr=basis_/width[:,None]
    effect=basis_@J
    score=effect*(weight*r)[:,None]
    tau=np.arange(60)[None,:]
    cut=end[:,None]//10
    seg=np.stack([np.broadcast_to(y,valid.shape)&valid for y in
         (tau<12,(tau>=12)&(tau<24),(tau>=24)&(tau<36),(tau>=36)&(tau<cut-2),(tau>=36)&(tau>=cut-2))],2)
    np.testing.assert_array_equal(seg.sum(-1),valid.astype(int))
    aggregate=lambda x:(x.reshape(n,16,60,2).transpose(0,1,3,2).reshape(n,32,60)@seg.astype(float)).reshape(n,16,10)
    read=np.stack([np.arcsinh(aggregate(score)),np.log1p(aggregate(effect**2))],-1)
    # Keep unconditioned correlations as observations, separate from action supervision.
    return dict(mean=m.astype("f"),std=scale.astype("f"),evidence=evidence.astype("f"),
             corr=corr.astype("f2"),local=read.astype("f2"),width=width.astype("f"))
def inputs(d,z,ref,moves,step,end,sd,h):
    cloud=z[:,None]+Layout.grid[None]
    obs,metric,extra=basis.simulate(d,cloud,ref,moves,step,end,33,2)
    features=information(d,z,obs,h,sd,end)
    # Effect derivatives and reference values are training-only, indexed at five common actions.
    q=metric[:,:,:,vb.IDX]
    q=(q-q[:,:,:1])/vb.UNIT
    jac=(q[:,1:17]-q[:,17:])/(2.*Layout.epsilon)
    features.update(jac=jac.astype('f2'),common=q[:,0])
    return features
def sig(tag,i):return np.array([*src(),sha(f.path(tag,i)),sha(basis.path(tag,i))])
def src():return [*basis.src(),sha(Path(previous.__file__)),sha(Path(__file__))]
def name(tag,i):return DIR/f"{tag}_{i:05d}.npz"
def block(job):
    tag,i=job;dest=name(tag,i)
    if dest.exists():
        with np.load(dest) as q:np.testing.assert_array_equal(q["sig"],sig(tag,i))
        return
    values=basis.blank(tag,i)
    n=len(values[0])
    rows=[]
    for k in range(0,n,128):rows.append(inputs(*[x[k:k+128]for x in values[:8]]))
    out={a:np.concatenate([q[a] for q in rows])for a in rows[0]}
    if i==0:
        alt=[v[:24].copy()for v in values[:8]]
        end=alt[5]
        alt[3][np.arange(12)[None]>=(end[:,None]-360)//20]=.07
        alt[7][np.arange(60)[None]>=end[:,None]//10]=np.nan
        alt[2][np.arange(60)[None]>=end[:,None]//10]=-.13
        check_alt=inputs(*alt)
        for key in out:
            if key not in ("jac","common"):np.testing.assert_allclose(check_alt[key],out[key][:24],rtol=2.e-6,atol=1.e-6)
        check(abs(out['common'][:24]-check_alt['common']).max()>1.e-6,"distinct future interventions")
    check(all(np.isfinite(v).all() for v in out.values()),"finite")
    with np.load(basis.path(tag,i))as q:
        np.testing.assert_array_equal(q["sig"],basis.stamp(tag,i))
        np.testing.assert_array_equal(out["common"].astype('f2'),q["effect"][:,:,60].reshape(-1,5,9))
    out["common"]=out["common"].astype("f")
    save(dest,sig=sig(tag,i),**{k:q.reshape(-1,12,*q.shape[1:])for k,q in out.items()})
def main(tags):
    verify();basis.engine()
    check(all(k in ("dev","cal","pair")for k in tags),"development")
    jobs=[(t,i)for t in tags for i in range(0,b.SPLITS["fit" if t=="pair" else t][1],32)]
    tic=time.monotonic()
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",15)))as pool:
        for i,_ in enumerate(pool.map(block,jobs)):
            if i%8==0:print("physical posteriors",i,len(jobs),round(time.monotonic()-tic,1),flush=True)
    print("done",len(jobs),round(time.monotonic()-tic,2))
if __name__=="__main__":main(sys.argv[1:])
