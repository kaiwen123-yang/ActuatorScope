"""Cross-reference transfer after training on the hard candidate library.
No pulse. Nine-packet feedforward. Held-out task modifies timing, direction and feedback together.
"""
from dx_active import *
from dx_ratemetrics import simulate_estimate,metrics,VARS
SHIFTF=ACTIVEFILES+("dx_shift.py","dx_bench.py","dx_ratemetrics.py","mx_dxhardtape.py",
                      "mx_dxhardfit.py",DIR/"dxhardfit/summary/done.json")
LAWS=("memory","rate","play","reversal")
DOMAIN=("standard","changed")
HSEEDS=(40401,40402,40403)
HARCH=("route","telemetry","paired","privileged")
POLICIES=("linear","hard","hard_more")+tuple(f"{t}_{s}"for t in HARCH for s in HSEEDS)
def move_spec(seed,i,domain):
    if domain=="standard":return blueprint(seed,i)
    assert domain=="changed"
    rng=np.random.default_rng([seed,i,173])
    pattern,_=blueprint(seed,i)
    sign=rng.choice([-1.,1.],6)
    if abs(np.sum(sign))==6:sign[1]*=-1
    return sign*pattern,int(rng.choice([350,550]))

def shared_motion(seed,i,domain):
    q,_,_=draw(seed,i);geo=Geometry(q)
    ref=make_ref(q,*move_spec(seed,i,domain))
    u=history_commands(q,geo,0)
    return geo,ref,u,templates(q,u),tip_ref(geo,ref),noise(seed,i)

def shift_context(seed,i,family,domain,shared=None):
    if shared is None:shared=shared_motion(seed,i,domain)
    c=prefix9(seed,i,family,0,shared)
    # Same random actions with the alternative feedback laws.
    d=c[0]
    d["changes"]=law_set(seed,i)[0][[2,3,4,5,6,7]]
    d["gain"]=np.full(6,.18 if domain=="standard"else .27)
    return c

def true_responses(ctx):
    d,o,s,past,e,eta=ctx
    return np.stack([labels(issue(d,o,s,e,eta,a,v)[0])for a,v in zip(d["changes"],d["gain"])])

def repeat_last(d,geo,co,pack0,rounds=3,hard=True):
    z=np.stack([b["z"]for b in pack0])
    best=pack0
    for i in range(rounds):
        prior=predictions(geo,co,d["u"][:P],z,hard)
        pack0=assimilation(d["obs"][1:],prior)
        z=np.stack([b["z"]for b in pack0])
        best=[p if p["value"]<=v["value"]else v for p,v in zip(pack0,best)]
    costs=[a["value"]for a in best]
    j=int(np.argmin(costs))
    return best[j]["z"],j

def hard_options(d,co,geo,weights):
    records=filter_bank(d,co,geo,True)
    x=encode(d,records)
    coef=[x["z"][0]];modes=[0]
    for z,m in (decide(x,"hard"),repeat_last(d,geo,co,records[-1])):
        coef.append(z);modes.append(m)
    for k in POLICIES[3:]:
        z,m=decide(x,k,weights[k])
        coef.append(z);modes.append(m)
    return dict(z=np.stack(coef),mode=np.asarray(modes))

def export_hard(out):
    from mx_dxhardfit import net_weights,trainlib
    rows=[]
    for v in ("train0","tune0"):
        with np.load(verify(DIR/"dxhardtape"/v)/"input.npz")as f:a=dict(f)
        rows.extend(at(a,i)for i in range(len(a["z"])))
    x=trainlib.tens(pack(rows),"cpu")
    errors=[]
    for k in HARCH:
        for seed in HSEEDS:
            m,W=net_weights(k,seed)
            with trainlib.torch.no_grad():z,l,_=m(x)
            a,b=zip(*[coefficients(q,W)for q in rows])
            e=float(max(abs(z.numpy()-a).max(),abs(l.numpy()-b).max()))
            assert e<5.e-5 and np.array_equal(l.numpy().argmax(1),np.stack(b).argmax(1))
            errors.append(e)
            save(out/f"{k}_{seed}.npz",**W)
    result(dict(n=len(rows),max_error=max(errors),methods=POLICIES))

def load_hard(folder):
    return {k:dict(np.load(folder/f"{k}.npz"))for k in POLICIES[3:]}
