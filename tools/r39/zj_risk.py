"""Use B's *predicted* electrical and shaft risk to choose the axis to unload.
No history from a second mechanism, case identifier or simulator outcome enters this decision."""
from zh_bank import observable,generate,system,setup,precommit,gate_model,sw_sample,weigh,load_control,episode,wrap
from mx_zhfit import load,design,torch,tensors
from mx_zhcheck import CF
from zf_retract import repair,inspect,verify_trials,feasible
from zx_joint import proposal,checked
from mx_zxtrial import old,nominal
from zu_search import solve
import numpy as np
NF=CF+("zj_risk.py","mx_zxtrial.py","mx_zetrial.py","zf_retract.py")
OPTIONS=("hold","nr","wide","source","fraction","short","first","fifth","margin","auto","certified","best","paired")
@torch.no_grad()
def posterior(d,models):
    data={k:v[None,None]for k,v in d.items()}
    y=tensors(design(data,models[0][1]),"cpu")
    predictions=[t(*y)for t,s in models]
    risk=np.mean([q[2][0,0].sigmoid().numpy()for q in predictions],0)[:,6:]
    status=np.mean([q[3][0,0].sigmoid().numpy()for q in predictions],0)
    relative=np.mean([q[4][0,0].numpy()for q in predictions],0)
    u=status[:,2]+.45*status[:,4]+.08*status[:,1]-2.*status[:,3]
    score=u+.18*np.tanh(relative-relative[:1])
    return risk,status,score
def smaller(ctx,z,f):
    if not z.any():return z
    candidate=f*z
    if feasible(verify_trials(ctx,candidate[None]).max(1))[0]:return candidate
    return z
def unload(ctx,z,initial,targets):
    if not z.any():return z
    v=z
    for j in range(2):
        q,info=repair(ctx,v,initial if not j else inspect(ctx,v),targets,.60)
        if info["predicted"]<=1.e-10:break
        v=q
    return v
def generate_all(s,m,w,r,i,n,prior,b,c,models,gate):
    flag,_,_=precommit(s,m,w,r,i,gate);tap=2*int(flag[-1])
    a,d,prefix=nominal(s,m,w,r,i);nr=old(a,prefix,m)[0]
    env=system(s,m,w,r,i,tap,n,prior,b,c)
    ctx,A,g,intent,obs=env
    wide=solve(ctx,{"G":A[0]},mode="wide")["z"]
    source=checked(ctx,proposal(ctx,g,intent,"strict"),g)
    z=smaller(ctx,source,.65);short=smaller(ctx,source,.36)
    inputs=observable(env,np.stack([np.zeros_like(z),z]))
    risk,status,rank=posterior(inputs,models)
    # Pick a motor variable by the larger of the two estimated risks. No independence assumption.
    dangers=np.maximum(risk[1,:12],risk[1,12:])
    idx=int(np.argmax(dangers))
    margins=inputs["channel"][1,6:18,:4].max(-1)/np.maximum(.001,inputs["anchor"][6:18])
    weakest=int(np.argmax(margins))
    selected=6+idx
    candidates=[z];solutions={}
    if z.any():initial=inspect(ctx,z)
    else:initial=None
    for target in ((6,12),(10,),(6+weakest,),(selected,)):
        if target not in solutions:solutions[target]=unload(ctx,z,initial,target)
        candidates.append(solutions[target])
    active=np.stack([np.zeros_like(z),*candidates])
    x=observable(env,active)
    R,P,V=posterior(x,models)
    parity=max(abs(R[1]-risk[1]).max(),abs(P[1]-status[1]).max(),abs(V[1]-rank[1]))
    assert parity<1.e-5
    valid=x["ok"].copy()
    if z.any():assert valid[1:].all()
    # Primary veto: reallocation only on a reduction in the predicted worst channel and increase in
    # completion probability, with no increase in predicted severe burden.
    accept=bool(z.any()and R[-1].max()<R[1].max()and P[-1,2]>P[1,2]and P[-1,3]<=P[1,3])
    score=V-.5*R.max(-1)
    pick=int(np.argmax(np.where(valid,score,-np.inf)))if valid.any()else 0
    plain=int(np.argmax(np.where(valid,V,-np.inf)))if valid.any()else 0
    commands=np.stack([np.zeros_like(z),nr,wide,source,z,short,*candidates[1:],
            active[-1]if accept else z,active[pick],active[plain]])
    assert len(commands)==len(OPTIONS)and np.isfinite(commands).all()
    taps=np.full(len(commands),tap,dtype=int);taps[:2]=0
    return dict(z=commands,tap=taps,origin=d["cmd"],prior=obs["cmd"],p=R[1],energy=dangers,axis=idx,
                weakest=weakest,chosen=pick,plain=plain,veto_pass=int(accept),gap=float(parity))
