"""Use the frozen virtual candidate menu, a calibrated motor-increase model and continuous effects.
No observations from a branch rollout are available to the decision maker.
"""
from lh_risk import *
from kv_bank import aggregate
RULES=("stay","original","expanded","signed","row","quality","joint","robust","short","reject","no_context")
PRIMARY="robust"
CHOICE_FILES=RISK_FILES+("mx_lhrisk.py","lh_select.py",DIR/"lhrisk/summary/done.json")
def read_models(j):
    s=SEEDS[j]
    return load_model("lhpolicy","signed",s),load_rise("aware",s),load_rise("base",s)
def choose_one(cost,mask):
    return np.where(mask.any(1),np.where(mask,cost,np.inf).argmin(1),0)
def decisions(d,models,compact=False):
    net,model,ablated=models
    evidence=signals(d)
    prob,quality=risk(evidence,*model)
    inp=packet(d)
    z,g=score_model(inp,*net)
    # Full tray at 950 ms, routing and history correction after observing k=24.
    valid=d["gain"]>0.
    take=lambda cost:choose_one(cost,valid)
    up=prob[...,2].astype(float)
    avg=up.mean(-1);tail=up.max(-1)
    loss=avg+.20*tail
    signed=g[...,4:28].astype(float)/net[1]["y"][4:28]
    growth=np.tanh(2.*signed)
    burden=np.maximum(growth,0.).mean(-1)+.12*growth.max(-1)
    risk_joint=-np.log(quality[...,4].clip(1.e-5,1.))
    task_loss=-np.log(quality[...,1].clip(1.e-5,1.))
    # Predetermined ranking: task and strict-eligibility logits matter less than multi-axis risk.
    score=loss+.20*burden+.035*risk_joint+.035*task_loss
    ids=take(score)
    if compact:return ids
    low=(g[...,0]+g[...,1])*.5
    old=valid.copy();old[:,4:]=False
    p0,_=risk(evidence,*ablated)
    rows=dict(stay=np.zeros(len(ids),int),original=choose_one(-d["gain"],old),
              expanded=take(-d["gain"]),signed=take(burden+.05*np.tanh(low/.002)),row=take(loss),
              quality=take(task_loss),joint=take(risk_joint),robust=ids,
              short=choose_one(score,old),reject=choose_one(score,valid&(tail<.50)),
              no_context=take(p0[...,2].mean(-1)+.20*p0[...,2].max(-1)))
    assert tuple(rows)==RULES
    return np.column_stack(list(rows.values())),up,quality,g
