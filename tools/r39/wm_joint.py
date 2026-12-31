"""Select early intervention with two competing state estimates, then buy information only when useful.
The public controller uses only arrived history and its own virtual closed loops."""
from wg_decision import (PRE,prepare,separation,single,load,np,model,scenarios,bundle,plan,
    replay_horizon,NOISE,masked,load_field)
from wg_paths import aim,approve,screen,shrink,play,prefix,sw_sample,unit,packseq
from mx_wgtrial import actor
from mx_wmfilter import revise
from mx_flow import verify,DIR
from zh_bank import setup
from zj_risk import verify_trials,feasible
from zx_joint import proposal
from zk_solve import belief
FILES=tuple(dict.fromkeys(PRE+("wm_joint.py","mx_wgtrial.py","mx_wmpilot.py","mx_wmfilter.py",
    DIR/"wmfilter/train/done.json",DIR/"wmpilot/summary/done.json",DIR/"wgrepeat/summary/done.json")))
def coefficient():
    return np.load(verify(DIR/"wmfilter/train")/"coefficients.npz")["coef"]
def bank(a,d,nu):
    return [bundle(w)for w in scenarios(model(a,d,nu))]
def distinguish(a,d,scenarios0,z):
    slopes=[];states=[]
    for j in (0,3,4):
        w=scenarios0[j]
        u=aim(a,d,[w],span="late")
        slopes.append(unit(u.ravel()))
        t=replay_horizon(w["w"],z,trace=True)
        states.append((t["history"][300:500:50,12:18]/NOISE[6:]).ravel())
    pairs=[(0,1),(0,2),(1,2)]
    W=np.asarray([((slopes[i]-slopes[j])**2).sum()for i,j in pairs])
    if W.sum()<1.e-10:return 0.
    return sum(w*np.log1p(np.mean((states[i]-states[j])**2))for w,(i,j)in zip(W/W.sum(),pairs))
def decisions(a,d,raw,corrected):
    old,old_gain,_=plan(a,d,raw)
    target,g0,_=plan(a,d,corrected)
    derivative,b0,_=separation(a,d,corrected)
    option,g1,_=plan(a,d,corrected,reward=derivative,weight=.90)
    # Require feasibility in both estimated states. Filtering cannot issue a previously rejected action.
    def certify(z,g):
        if not z.any()or g<=0.:return 0.
        return min(g,approve(a,d,raw,z))
    tg=certify(target,g0);ig=certify(option,g1)
    before=distinguish(a,d,corrected,target)
    after=distinguish(a,d,corrected,option)
    # Merely forecasting larger separation is insufficient.
    trigger=bool(ig>.01 and ig>=tg and after>max(before,b0)+1.e-7)
    task=target if tg>.01 else old*0.
    early=option if trigger else task
    return dict(old7=old if old_gain>.01 else old*0.,
         estimated=target if g0>.01 else old*0.,task=task,primary=early,
         force_information=option if ig>.01 else old*0.,
         lower=target if tg>.003 else old*0.,
         pulse=option if ig>.003 else old*0.),dict(
             gain=np.array([old_gain,g0,tg,g1,ig]),separation=np.array([b0,before,after]),probe=int(trigger))
def bounded(ctx,z,first):
    for f in (1.,.65,.36,.10):
        u=z*f
        if abs(first[10:]+u).max()>.005001:continue
        if f==1. or feasible(verify_trials(ctx,u[None]).max(1))[0]:return u
    return z*0.
def second(agent,d,first,n,reader,B,C,field):
    ctx,_,z,risk,gap=actor(agent,d,n,reader,B,C,field)
    return bounded(ctx,risk,first),bounded(ctx,z,first),gap
def models():
    base=setup()
    return (*base,load("joint"),load_field("joint"),coefficient())
def first_choice(a,d,nets,coeff):
    mu,_=single(d,nets)
    revised=revise(d,mu,coeff)
    return decisions(a,d,bank(a,d,mu),bank(a,d,revised))
PREPARATIONS=("hold","old7","estimated","task","primary","force_information","lower","pulse")
OPTIONS=("hold","late_risk","late_short","late_source","late_masked","early_alone","original_switch",
       "calibrated_switch","task_switch","primary_switch","reach","primary","primary_masked",
       "task","task_masked","information","lower","pulse","source","abstain")
def make(r,i,s,m,w,n,reader,B,C,early,field,coeff):
    a,d=prefix(s,r,i,m,w);options,report=first_choice(a,d,early,coeff)
    blank=np.zeros((49,6));zero=np.zeros((39,6))
    table={"hold":blank,**options};assert tuple(table)==PREPARATIONS
    cache={}
    def get(label,shadow=False):
        u=table[label];key=(u.tobytes(),shadow)
        if key not in cache:
            arm,obs=masked(s,m,w,r,i,u)if shadow else play(s,m,w,r,i,u,prepare=True)
            ctx,H,z,risk,gap=actor(arm,obs,n,reader,B,C,field)
            if label=="hold"and not shadow:
                from zj_risk import smaller
                little=smaller(ctx,z,.36)
            else:little=zero
            actual=bounded(ctx,risk,u)
            cache[key]=(actual,bounded(ctx,z,u),little,obs["cmd"],gap)
        return cache[key]
    risk,original,short,cmd,_=get("hold")
    policy=[];source=[];prefixes=[]
    def add(label,late):
        u=table[label]
        if late=="risk":z=get(label)[0]
        elif late=="source":z=get(label)[1]
        elif late=="blind":z=get(label,True)[0]
        elif late=="short":z=short
        elif late=="switch":z=zero if u.any()else risk
        elif late=="hold":z=zero
        else:raise KeyError(late)
        policy.append((u,z));source.append(PREPARATIONS.index(label));prefixes.append(get(label)[3])
    for late in ("hold","risk","short","source","blind"):add("hold",late)
    add("primary","hold")
    for k in ("old7","estimated","task","primary"):add(k,"switch")
    add("estimated","risk");add("primary","risk");add("primary","blind")
    add("task","risk");add("task","blind");add("force_information","risk")
    add("lower","risk");add("pulse","risk");add("primary","source")
    # Keep the first decision, use a late plan only if its conservative selection was reached.
    if table["primary"].any():add("primary","risk")
    else:add("hold","short")
    u,z=map(np.stack,zip(*policy));p=np.stack(prefixes)
    assert len(u)==len(OPTIONS)and not u[:,:3].any()and not z[:,:5].any()and abs(u[:,10:]+z).max()<=.005001
    assert np.isfinite(u).all()and np.isfinite(z).all()
    return dict(u=u,z=z,cmd=p,source=source,disagreement=max(v[-1]for v in cache.values()),**report)
