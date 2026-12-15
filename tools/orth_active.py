"""Choose one 240 ms calibration experiment from a common 68 ms prefix.
The selector has no access to the candidate outcomes or task labels.
"""
import hashlib
import jax
import jax.numpy as j
import numpy as np
from scipy.io import loadmat
import causal_kernel as ck
import joint_dynamics as d
import mm_physics as dyn
from orth_train import BASE


def signals(z,u):
    # The calibration starts at a known, simulated zero equilibrium.
    ratio,mu,hz=.77+.27*z[0],1.+.20*z[1],210.+65.*z[2]
    M=d.transition(ratio,hz)
    b=j.r_[z[3:],j.zeros(1)]
    applied=j.r_[0.,u[:-1]]
    def step(x,r):
        return dyn.step(x,r,M,mu,b),x[j.array([0,5])]
    return jax.lax.scan(step,j.zeros(9),applied)[1]/j.array([.00045,.055])


def residual(z,h):
    src=j.arange(len(h))-j.rint(h[:,3]*1000).astype(int)
    obs=h[:,j.array([1,5])]/j.array([.00045,.055])
    keep=(src>=0)&(h[:,4]==0)
    return j.where(keep[:,None],signals(z,h[:,0])[j.maximum(0,src)]-obs,0.).ravel()


def fit(h):
    def body(z,_):
        r=residual(z,h)
        J=jax.jacfwd(residual)(z,h)
        JT=J.T*jax.lax.rsqrt(1.+(r/3.)**2)
        H=JT@J
        g=JT@r+.05*z
        inc=j.linalg.solve(H+.35*j.eye(6),g)
        z=j.clip(z-2*j.tanh(.5*inc),j.array([-1.48,-2.3,-2.2,-1.5,-1.5,-1.5]),
                 j.array([2.8,3.,2.8,1.5,1.5,1.5]))
        return z,None
    return jax.lax.scan(body,j.zeros(6),None,length=4)[0]


def information(z,u):
    J=jax.jacfwd(signals)(z,u).reshape(-1,6)
    G=J.T@J+.05*j.eye(6)
    # Residualized friction information after allowing five other variables.
    return j.log(1./j.linalg.inv(G)[1,1])


def select(prefix,plans):
    assert prefix.shape==(68,6)
    z=fit(prefix)
    return jax.vmap(information,in_axes=(None,0))(z,plans)


def calibrate(selected):
    z=fit(selected)
    r=residual(z,selected)
    J=jax.jacfwd(residual)(z,selected)
    G=(J.T*jax.lax.rsqrt(1.+(r/3.)**2))@J+.05*j.eye(6)
    # Bounded pseudo-precision. Poor fits are downweighted, not a coverage claim.
    cost=j.mean(j.sqrt(1.+r*r)-1.)
    strength=j.minimum(1./j.diag(j.linalg.inv(G))[:3],j.array([12.,16.,12.]))/(1.+cost)
    return j.concatenate([z[:3],strength]),cost


def read(split):
    raw=loadmat(BASE/f"{split}_probes.mat")
    n=192 if split=="train" else 384
    rows=[a for a in ck.read_rows("probe_manifest.csv") if a["split"]==split]
    assert len(rows)==n
    for i,row in enumerate(rows):
        assert int(row["local_column"])==i+1 and ck.digest(raw["plan"])==row["plan_sha256"]
        for col in ("past","stress"):
            assert ck.digest(raw[col][:,:,i,:])==row[col+"_sha256"]
    h=np.stack([raw[col][:,:6].transpose(2,3,0,1) for col in ("past","stress")])
    assert h.shape==(2,n,4,240,6)
    assert np.all(h[:,:,:,:68]==h[:,:,:1,:68])
    assert np.all(h[...,0]==raw["plan"].T)
    return h,raw["plan"].T


def main():
    score=jax.jit(jax.vmap(select,in_axes=(0,None)))
    observe=jax.jit(jax.vmap(calibrate))
    def calculate(h,p):
        prefix=h[:,:,0,:68].copy().reshape(-1,68,6)
        result=np.concatenate([np.asarray(score(x,p)) for x in np.split(prefix,len(prefix)//96)])
        assert np.isfinite(result).all()
        return result.reshape(2,-1,4)
    training,p=read("train")
    training_info=calculate(training,p)
    fixed=int(training_info.mean((0,1)).argmax())
    test,p2=read("confirm")
    assert np.array_equal(p,p2)
    utility=calculate(test,p)
    altered=test.copy()
    altered[:,:,:,68:]=np.nan
    np.testing.assert_array_equal(calculate(altered,p),utility)
    # The random baseline assigns one of four commands independently of the plant.
    rng=np.random.default_rng(854102)
    random=np.tile(rng.permutation(np.tile(np.arange(4),12)).repeat(8),(2,1))
    policies={"active":utility.argmax(2),"fixed":np.full((2,384),fixed),"random":random}
    out={}
    logs=[]
    for method,ids in policies.items():
        obs=test[np.arange(2)[:,None],np.arange(384)[None],ids].copy()
        a,b=zip(*(jax.device_get(observe(x)) for x in np.split(obs.reshape(-1,240,6),8)))
        z,cost=np.concatenate(a).reshape(2,384,6),np.concatenate(b).reshape(2,384)
        assert np.isfinite(z).all() and np.isfinite(cost).all()
        out[method],out[method+"_ids"]=z,ids.astype(np.int32)
        for i,view in enumerate(ck.VIEWS):
            chosen=utility[i,np.arange(384),ids[i]]
            print(method,view,np.bincount(ids[i],minlength=4),chosen.mean(),float(cost[i].mean()))
            for k in range(4):
                logs.append(dict(policy=method,view=view,probe=k,count=int(np.sum(ids[i]==k)),
                                 groups=384,training_mean_log_info=training_info[:,:,k].mean(),
                                 mean_log_info=utility[i,:,k].mean(),mean_selected_log_info=chosen.mean(),
                                 mean_history_cost=cost[i].mean(),mean_mu=float((1+.2*z[i,:,1]).mean()),
                                 mean_mu_precision=z[i,:,4].mean(),
                                 choice_sha=hashlib.sha256(ids[i].astype("<i4").tobytes()).hexdigest(),
                                 estimate_sha=ck.digest(z[i])))
    file=BASE/"selected_probes.npz"
    if file.exists():
        with np.load(file) as saved:
            for key,a in out.items():
                np.testing.assert_array_equal(saved[key],a)
    else:
        np.savez(file,**out)
    ck.write_rows("probe_selection.csv",logs)


if __name__=="__main__":
    main()
