"""AS-010MF. Why is the friction change attenuated? Reuse the old AS-010JD development panel only."""
import jax
import jax.numpy as j
import numpy as np
import joint_dynamics as d
import causal_kernel as ck
import joint_id
from score_latents import read_truth, contrasts


def one(h, theta, prior, damping, oracle):
    # Oracle rows fix only inertia and current-loop gain. No oracle is a competitor.
    fixed = j.zeros(11).at[8].set((theta[0]-.77)/.27).at[10].set((theta[2]-210)/65)
    z0 = j.where(oracle, fixed, j.zeros(11))
    keep = j.ones(11).at[8].set(1.-oracle).at[10].set(1.-oracle)
    lam = j.full((11,),.5).at[9].set(prior)
    damp = j.full((11,),.75).at[9].set(damping)
    def body(z, _):
        r = d.residual(z,h)
        jac = jax.jacfwd(d.residual)(z,h)*keep[None]
        jt = jac.T * jax.lax.rsqrt(1.+(r/3)**2)
        step = j.linalg.solve(jt@jac+j.diag(lam+damp),jt@r+lam*(z-z0))
        new = d.clamp(z-1.8*j.tanh(step/1.8))
        return new,new
    seq=jax.lax.scan(body,z0,None,length=12)[1]
    def diag(z):
        r=d.residual(z,h)
        return j.concatenate([d.decode(z,h)[1],j.array([j.mean(j.sqrt(1+(r/3)**2)-1.)])])
    return jax.vmap(diag)(seq[j.array([1,5,11])])


def main():
    h=joint_id.data(False)[0]
    truth, index=read_truth()
    t=truth[:,5:].astype("f")
    n=len(t)
    ix,lo,hi,_=list(contrasts())[1]
    assert ix==1
    run=jax.jit(jax.vmap(one,in_axes=(0,0,None,None,None)))
    b=np.random.default_rng(92026).integers(48,size=(2000,48))
    out=[]
    for oracle in (0,1):
        for prior,damping in ((.5,.75),(.01,.75),(.5,.015),(.01,.015)):
            x=np.concatenate([np.asarray(run(h[k:k+256],np.tile(t,(2,1))[k:k+256],
                j.float32(prior),j.float32(damping),j.float32(oracle))) for k in range(0,2*n,256)])
            assert x.shape==(2*n,3,4) and np.isfinite(x).all()
            for view,arr in zip(("nominal","stress"),x.reshape(2,n,3,4)):
                for i,steps in enumerate((2,6,12)):
                    q=arr[:,i].astype(float)
                    mu=q[:,1]
                    delta=(mu[index[:,hi]]-mu[index[:,lo]]).mean((1,2))
                    err=np.abs(mu-t[:,1])[index].mean((1,2))
                    low,high=np.quantile(delta[b].mean(1),[.025,.975])
                    out.append(dict(view=view,steps=steps,oracle_ratio_hz=oracle,prior=prior,damping=damping,
                        parents=48,mean_change=delta.mean(),recovery=delta.mean()/.25,delta_lo=low,delta_hi=high,
                        mu_mae=err.mean(),mu1=mu[t[:,1]==1].mean(),mu125=mu[t[:,1]>1].mean(),
                        p95_abs=np.quantile(abs(mu-t[:,1]),.95),mean_history_cost=q[:,3].mean(),
                        mean_ratio_abs=abs(q[:,0]-t[:,0]).mean(),hz_mae=abs(q[:,2]-t[:,2]).mean()))
            print(oracle,prior,damping,out[-6]["recovery"],out[-4]["recovery"],flush=True)
    ref=[a for a in ck.read_rows("latent_summary.csv") if a["view"]=="nominal"
         and a["model"]=="gray" and a["field"]=="friction"][0]
    assert abs(float(ref["mae"])-out[0]["mu_mae"]) < 1e-4
    ck.write_rows("friction_audit.csv",out)


if __name__=="__main__":
    main()
