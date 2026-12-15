"""Post-hoc check on prior AS-010JD independent friction flips, not the new confirmation."""
import hashlib
import jax
import jax.numpy as j
import numpy as np
from flax import serialization

import causal_kernel as ck
import joint_id
import mm_physics as dyn
import mm_train as tr
from mm_freeze import batches
from score_latents import read_truth,contrasts


def main():
    h=joint_id.data(False)[0]
    truth,index=read_truth()
    _,lo,hi,_=list(contrasts())[1]
    pre=tr.prepare(h)
    estimates={}
    analytic=jax.jit(jax.vmap(dyn.analytic))
    (solutions,)=batches(lambda x:(analytic(x),),h)
    for i,name in enumerate(("gray2","gray6","wide2","wide6")):
        estimates[name]=solutions[None,:,i]
    # Additional diagnostic: same second normal equation, switch available
    # torque directions without retraining. No truth parameter enters the solve.
    def constrained(z,r,J,active):
        return dyn.solve(z,r,J,j.zeros(15),j.ones(96),j.full(15,.5),j.full(15,.75),active)
    solve=jax.jit(jax.vmap(constrained,in_axes=(0,0,0,None)))
    for name,mask in (("shaft_only",[1,1,1,0]),("drag_only",[0,0,0,1])):
        active=j.asarray([1.]*11+mask)
        (x,)=batches(lambda z,r,J:(solve(z,r,J,active),),*pre[:3])
        estimates[name]=x[None]
    init,trunk=tr.network("query")
    template=init(jax.random.key(0),h[:1])
    # Only the state and parameter vector is needed; XLA can discard the branch decoder.
    fn=jax.jit(lambda w,h,p,mode:trunk(w,h,p,j.zeros((len(h),1,200)),mode)[3])
    for name in ("full","constant","nores","noinfo","noadapt"):
        seq=[]
        for seed in tr.SEEDS:
            path=tr.WEIGHTS/f"{name}_{seed}"
            raw=path.with_suffix(".msgpack").read_bytes()
            with np.load(path.with_suffix(".npz")) as m:
                assert hashlib.sha256(raw).hexdigest()==str(m["sha"])
            w=serialization.from_bytes(template,raw)
            (values,)=batches(lambda x,*args:(fn(w,x,args,j.asarray(tr.code(name))),),h,*pre)
            seq.append(values)
        estimates[name]=np.stack(seq)
    rows=[]
    boots=np.random.default_rng(841810).integers(48,size=(2000,48))
    for side,v in enumerate(("nominal","stress")):
        for m,z in estimates.items():
            fitted=z.reshape(len(z),2,2304,15)[:,side].astype(float)
            mu=1+.20*fitted[:,:,9]
            c=fitted[:,:,14]
            assert np.isfinite(mu).all() and np.isfinite(c).all()
            diff=mu[:,index[:,hi]]-mu[:,index[:,lo]]
            by_parent=diff.mean((0,2,3))
            a,b=np.quantile(by_parent[boots].mean(1),[.025,.975])
            rows.append(dict(model=m,view=v,parents=48,seeds=len(z),mu_low=mu[:,index[:,lo]].mean(),
                             mu_high=mu[:,index[:,hi]].mean(),mean_delta=by_parent.mean(),
                             low=a,high=b,ratio_recovered=by_parent.mean()/.25,mae=abs(mu-truth[None,:,6]).mean(),
                             direction_correct=(diff>2.5e-7).mean(),delta_c4=(c[:,index[:,hi]]-c[:,index[:,lo]]).mean()))
            print(v,m,rows[-1]["ratio_recovered"],rows[-1]["mae"],flush=True)
    assert abs(rows[0]["ratio_recovered"]-.26838)<1e-3
    ck.write_rows("mm_recovery.csv",rows)


if __name__=="__main__":
    main()
