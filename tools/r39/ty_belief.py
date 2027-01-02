"""One packet history, mutable physical hypotheses, no future packets or labels in the query interface."""
from mx_tufit import models,seed,torch,np
from tu_belief import summary
from tn_kin import (material,system,noise,schedule_open,forecast_native,model_vector,identify,estimator,plant,prepare)
from tn_arm import context
from tt_repair import infer
from mx_tlfit import model as classic_network
from types import SimpleNamespace
MODES=("state","plain","uncross","latent")
RULES=("nominal","physical1","physical4","pseudo4","plain1","state0","partial1","state1","state4","renew","uncross1","latent1")
def init(modes=MODES):
    seed(94001)
    return {**{k:models(k)for k in modes},"tl":classic_network("coupled")}
def bound_z(z):
    z=np.asarray(z,float)
    limit=np.ones(67);limit[0]=1.51;limit[1:7]=2.8
    return np.clip(z,-limit,limit)
@torch.no_grad()
def posterior(d,nets):
    x,p,g=[torch.as_tensor(z[None],dtype=torch.float32) for z in (d.x,d.pri,d.geometry)]
    role=torch.zeros(1,dtype=torch.long)
    v=[m(x,p,g,role) for m in nets]
    loc,sd=summary(v)
    z,m=[torch.stack([q[i] for q in v]).mean(0)[0].numpy().astype(float)for i in (0,4)]
    return SimpleNamespace(mean=bound_z(loc[0,-1].numpy()),sd=sd[0,-1].numpy().astype(float),z=z,inner=m)
def snapshot(d,co,p):
    y=forecast_native(p,co[:d.cut],schedule_open(d.cmd[:d.cut]),d.cut,refresh=3)
    np.testing.assert_allclose(y["U"],d.cmd[:d.cut],rtol=0.,atol=1.e-11)
    return y["snap"]
def renew(d,p,origin,w,alpha=.65):
    # Preserve the command already on the wire. Blend a consistent proposal in the forecast coordinates.
    x,u=origin
    q=d.obs[-1,:6];v=w.z[-1,:6];tau=w.z[-1,6:12]
    slip=w.inner[-1,6:12]
    hat=np.r_[q+(tau-p[12:18]*slip)/p[6:12],v+slip,q,v,w.inner[-1,30:36],
              q+w.inner[-1,42:48],np.clip(w.inner[-1,24:30],-1.,1.)]
    assert hat.shape==(42,)
    return x+alpha*(hat-x),u.copy()
def hypotheses(d,co,nets):
    # A single shaped family for every fit. Matched branches differ in estimator and iteration budget.
    results={};vectors={};cache={}
    p0=estimator(d,nets["tl"])
    for k in MODES:cache[k]=posterior(d,nets[k])
    def push(label,z,p=None):
        if p is None:p=model_vector(d.geo,z,2)
        results[label]=(p,snapshot(d,co,p))
        vectors[label]=z.copy()
    z=np.zeros(67);z[0]=np.clip((d.mass-.39)/.21,-1.44,1.4)
    push("nominal",z)
    for name,est,steps in (("physical1",None,1),("physical4",None,4),("pseudo4",p0,4)):
        p,m=identify(d,co,2,est,steps,0. if est is None else .38)
        push(name,m["z"],p)
    for name,origin,count in (("plain1","plain",1),("state0","state",0),("partial1","state",1),
                        ("state1","state",1),("state4","state",4),("uncross1","uncross",1),("latent1","latent",1)):
        z=cache[origin].mean.copy()
        if name=="partial1":z[7:]=0.
        if count:
            p,m=infer(d,co,None,2,z,count)
            push(name,m["z"],p)
        else:push(name,z)
    p,s=results["state4"]
    results["renew"]=(p,renew(d,p,s,cache["state"]))
    vectors["renew"]=vectors["state4"].copy()
    assert set(results)==set(RULES)
    return results,np.stack([vectors[k] for k in RULES])
def current(d,co,p,x):
    # Optional diagnostics. They never condition future truth on an unreceived packet.
    return np.r_[x[:30],x[30:42]]
