"""Selection-only interface. All candidate signatures are hypothetical, including energy and peaks."""
from mx_nrcause import *
from mx_nrtrial import TEST,N,TR_FILES,job
from lh_select import read_models,decisions
SELECT_FILES=tuple(dict.fromkeys(CAUSE_FILES+TR_FILES+("mx_nrtrial.py","mx_nrcause.py","nr_select.py",
                     DIR/"nrcause/summary/done.json")))
POLICIES=("stay","old","old_more","physical","common","direct","parts","cause","confident",
          "primary","blind","reject","fixed_free","fixed_smooth","fixed_joint")
PRIMARY="primary"
def weights(j,small=False):
    s=SEEDS[j]
    out=dict(parts=load_net("parts",s),cause=load_cause("cause",s))
    if not small:out.update(direct=load_net("direct",s),old=read_models(j))
    return out
def assess_weight(d,w,key,x):
    if key=="cause":
        a=causal_infer(d,*w[key],x);p=a["rise"]
    else:
        a=infer(d,*w[key],x);p=a["prob"][...,2]
    # Forecast row-level increases and the risk that any of the coupled requirements fails.
    h=a["hit"];comp=a["quant"]
    source=np.concatenate((comp[...,0]+comp[...,1],comp[...,2]+comp[...,3]),-1)
    scale=np.concatenate((d["values"][:,:1,6:18]**2,d["values"][:,:1,18:30]),-1)
    extra=np.maximum(0.,np.tanh(1000.*source/np.maximum(scale,1.e-4))).mean(-1)
    score=p.mean(-1)+.12*p.max(-1)+.10*extra
    score-=.035*np.log(h[...,1].clip(.001,1.))+.030*np.log(h[...,4].clip(.001,1.))
    return score,p,h
def pick(cost,ok):
    return np.where(ok.any(1),np.argmin(np.where(ok,cost,np.inf),1),0)
def route(d,w,small=False):
    gain=d["gain"]
    valid=gain>0.
    x=inputs(d,"parts")
    a,p,q=assess_weight(d,w,"parts",x)
    b,g,t=assess_weight(d,w,"cause",x)
    score=.5*(a+b)
    joint=np.zeros_like(valid);joint[:,5:7]=True
    # If the change in forecast risk is small, retain an option that passed every gain hypothesis
    # under nominal noise and the selected gain's noise pair.
    conservative=score-.055*joint
    chosen=pick(conservative,valid)
    if small:return chosen
    raw=pick(score,valid)
    direct=pick(assess_weight(d,w,"direct",x)[0],valid)
    options=pick(score,valid&joint)
    options=np.where(options==0,pick(-gain,valid),options)
    prev=decisions(d,w["old"],True)
    limited=dict(d,gain=gain.copy());limited["gain"][:,5:]=0.
    old=decisions(limited,w["old"],True)
    confident=pick(score,valid&((.5*(p+g)).max(-1)<.50))
    ref=np.zeros(len(chosen),int)
    return dict(stay=ref,old=old,old_more=prev,physical=pick(-gain,valid),common=options,
          direct=direct,parts=pick(a,valid),cause=pick(b,valid),confident=raw,primary=chosen,
          reject=confident,fixed_free=np.where(valid[:,3],3,0),fixed_smooth=np.where(valid[:,4],4,0),
          fixed_joint=np.where(valid[:,6],6,0),score=score,prob=.5*(p+g),hit=.5*(q+t))
