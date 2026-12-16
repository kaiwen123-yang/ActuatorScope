"""AS-P07G. CPU float64 checks using only proportional training inputs and labels."""
from flax import serialization
import jax
import jax.numpy as j
import numpy as np
import p07_net as tr
import p07_freeze as fr

def main():
    assert jax.default_backend()=="cpu" and jax.config.jax_enable_x64
    rng = np.random.default_rng(70701)
    h, ref, truth = tr.data()
    ix = np.r_[np.arange(0,768,24),np.arange(768,1536,24)]
    cal = tr.calibrations("train","value")[0][ix].astype(float)
    h = h[ix].astype(float)
    ref = ref[ix%768].astype(float)
    y = truth[ix%768].astype(float)
    prep = tr.mm.prepare(h)
    results = []
    def record(name, a, limit):
        a = np.abs(np.asarray(a))
        assert np.isfinite(a).all() and a.max()<limit, (name,a.max())
        results.append(dict(check=name,values=a.size,maximum=a.max(),limit=limit))
        print(name,a.size,a.max(),flush=True)

    def diff(name,f,x,step,count):
        def evaluate(d):
            _, ad = jax.jvp(f,(x,),(d,))
            fd = (f(x+step*d)-f(x-step*d))/(2*step)
            return abs(fd-ad)/(1.+abs(ad))
        d = rng.normal(size=(count,*x.shape))
        return record(name,jax.jit(jax.vmap(evaluate))(j.asarray(d)),2e-6)

    x = j.asarray(y+.003*rng.normal(size=y.shape))
    loss = lambda pred: tr.risk(pred,j.asarray(y),j.asarray(ref))
    diff("relative_cost_gradient",loss,x,1.e-6,24)
    pred = np.sqrt(np.mean((x-ref[:,None])**2,axis=-1)*1e6+1e-6)
    real = np.sqrt(np.mean((y-ref[:,None])**2,axis=-1)*1e6+1e-6)
    def independent(a):
        e = (a[:,:,None]-a[:,None,:])-(real[:,:,None]-real[:,None,:])
        p = np.exp(-(a-a.min(1,keepdims=True))/.5)
        p = p/p.sum(1,keepdims=True)
        return (np.sqrt(1.+e.mean(-1)**2)-1.).mean()+.5*(p*(real-real.min(1,keepdims=True))).sum(1).mean()
    record("pairwise_formula",independent(np.asarray(pred))-float(loss(x)),1.e-10)
    record("common_cost_shift",independent(np.asarray(pred)+rng.normal(size=(64,1)))-float(loss(x)),1.e-10)

    init, infer = tr.network("query")
    template = init(jax.random.key(0),h[:1])
    w = serialization.from_bytes(template,tr.read_model("full",5101)[0])
    z,_,diag = jax.jit(infer)(w,h,prep,cal,j.asarray(2))
    record("soft_bound",j.maximum(0,diag[:,0]-.60),1.e-9)
    record("negative_factor",j.minimum(0,diag[:,0]),1.e-9)
    _,r,A,conf,_,_ = map(j.asarray,prep)
    prec = j.asarray(rng.uniform(.4,2.,size=r.shape))
    calc = jax.vmap(tr.shrink,in_axes=(0,0,0,0,None))
    Q,alpha,_ = calc(r,A,prec,conf,2)
    H,_,_ = calc(r,A,prec,conf,1)
    I,_,_ = calc(r,A,prec,conf,0)
    record("identity_off",I-j.eye(4),1e-10)
    record("hard_idempotent",H@H-H,1e-9)
    record("soft_interpolation",Q-I-alpha[:,None,None]*(H-I),1e-9)
    record("soft_eigenvalues",np.linalg.eigvalsh(Q)-np.column_stack((1.-alpha,np.ones((64,3)))),1.e-8)
    direction = j.asarray(rng.normal(size=Q.shape))
    diff("weighted_projection_gradient",lambda a:j.mean(calc(r,A,a,conf,2)[0]*direction),prec,1e-5,12)

    # Directional derivative through the actual physical feedback rollout.
    R = j.asarray(ref[:4])
    signals = j.asarray(h[:4])
    target = j.asarray(y[:4])
    def objective(b):
        params = z[:4].at[:,11:].set(b)
        future = jax.vmap(lambda u,v,w:tr.prop.feedback(u,v,w,j.asarray(tr.prop.GAINS))[0])(params,signals,R)
        return tr.risk(future,target,R)
    diff("feedback_gradient",objective,z[:4,11:],1e-6,8)
    # Reference changes outside the causal cone cannot alter a response.
    def one(u,v,t):
        return fr.loop(u,v,t)[0]
    run = jax.jit(jax.vmap(one))
    base = run(z,h,ref)
    a = ref.copy()
    a[:,np.arange(200)%17!=0] += .03
    record("unsampled",run(z,h,a)-base,1e-10)
    a = ref.copy()
    a[:,85:] -= .03
    record("pending_and_history",(run(z,h,a)-base)[...,:86],1e-10)
    assert np.max(abs(run(z,h,a)-base))>.001
    tr.ck.write_rows("p07_checks.csv",results)

if __name__=="__main__":
    main()
