"""Identify the effect of extra observations with identical first actions and identical repair controls."""
import time
from types import SimpleNamespace
from mx_yadirect import bound
from tq_control import (estimator,identify,geometry,init,recovery,context,passage,material,pack,plant,RULES,
    ALL,START,RADIUS,np,later,optimize)
from tn_arm import replay
LABELS=("once","stale","again","warm","twice")
NAMES=("hold",*(k+"_"+l for k in RULES for l in LABELS))
def prior(d,nets,rule):
    return None if rule=="classic"else estimator(d,nets["coupled"if rule=="neural"else "direct"])
def infer(d,co,est,mode,z=None,loops=4):
    # Starting from the previous fit changes the regularization center, not a claim of Bayesian independence.
    op=identify if z is None else bound(identify,initial=lambda *_:z.copy())
    return op(d,co,mode,est,loops,0. if est is None else .38)
def estimate(d,co,est,old=None):
    return [infer(d,co,est,m,None if old is None else old[j][1]["z"],4 if old is None else 1)
        for j,m in enumerate((0,2))]
def front(d,a):
    # No measured packet, estimated state, or unknown mechanism beyond the original cut is visible here.
    return SimpleNamespace(cmd=d.cmd+a,goal=d.goal,q=d.q,span=d.span)
def protect(v,d):
    assert not v[:START].any()
    assert abs(v).max()<=.001050001
    assert abs(np.diff(d.cmd+v,axis=0)).max()<.02500001 and abs(d.cmd+v-d.q).max()<.12000001
def branch(r,i,h,rep,den,nets,plan):
    tr,pr,kp=material(r,i,"brake",h,"dev")
    d,co=context(r,i,h,den,rep=rep)
    np.testing.assert_array_equal(plan["prefix"],d.obs)
    np.testing.assert_array_equal(plan["cmd"],d.cmd)
    updates=[];checks=[];wall=[];gap=0.;step=[]
    for j,k in enumerate(RULES):
        a=plan["delta"][ALL.index(k+"_once")]
        old=prior(d,nets,k)
        base=estimate(d,co,old)
        np.testing.assert_allclose([x[1]["score"]for x in base],plan["fit"][j,0,:,0],atol=1.e-9,rtol=1.e-10)
        # Under all modes, the second optimizer only sees signed actions and the relevant inferred models.
        sight=front(d,a)
        updates_k=[];counts=[];meta=[];spent=[]
        for label in ("stale","again","warm"):
            start=time.perf_counter()
            if label=="stale":bank=base
            elif label=="again":bank=estimate(d,co,old,base)
            else:
                fb=passage(tr,pr,kp,r,i,den,rep,d.cmd+a)
                gap=max(gap,float(abs(fb["obs"]-plan["feedback"][j]).max()))
                u=later(d,fb,a)
                start=time.perf_counter()
                bank=estimate(u,co,prior(u,nets,k),base)
            t1=time.perf_counter()
            v,log=recovery(sight,d.cmd,co,[x[0]for x in bank])
            spent.append([t1-start,time.perf_counter()-t1])
            protect(v,sight)
            updates_k.append(a+v);meta.append(log);counts.append([x[1]["steps"] for x in bank])
        updates.extend(updates_k);checks.append(meta);wall.append(spent);step.append(counts)
    z=np.stack(updates)
    assert gap<1.e-12 and abs(z).max()<RADIUS+1.e-9
    return dict(delta=z,proof=np.array(checks),wall=np.array(wall),gap=np.array(gap),steps=np.array(step))
def execute(r,i,h,rep,den,plan,actual,act):
    seed=plan["cmd"]
    z=np.concatenate([np.zeros((1,*seed.shape)),act["delta"]])
    y,n,g=replay(r,i,h,den,dict(cmd=seed,prefix=plan["prefix"],delta=z),rep=rep)
    assert np.array_equal(y[0],actual[0])
    p=[y[0]]
    for j,k in enumerate(RULES):
        a=plan["delta"][ALL.index(k+"_once")]
        for v in z[1+3*j:4+3*j]:np.testing.assert_array_equal(v[:START],a[:START])
        p.extend([actual[ALL.index(k+"_once")],*y[1+3*j:4+3*j],actual[ALL.index(k+"_twice")]])
    assert len(p)==len(NAMES)
    return np.stack(p),n,g
