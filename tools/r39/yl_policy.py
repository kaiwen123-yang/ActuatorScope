"""Cross the incremental learned channel maps with the scenario-dependent change of coordinates."""
from yh_policy import (np,T,direct,risks,coordinates,hard,action,envs,normalize,backtrack,recheck,mapping)
GATE=("coarse","no_model","no_metric","both_off")
VARIANTS=(*GATE,"robust","conservative","joint","physics","combined","anchor_off","slope_off","peak_off","equal")
MATCH=("match_model","match_physics","small","old_meter","blind","zero")
POL=VARIANTS+MATCH
def replace(x,anchor=False,slope=False,peaks=False):
    # Remove only contributions of the new module. Do not change historical data, set size or task constraints.
    a=x.copy()
    if anchor:
        a["D"]=x["D"].copy()
        a["D"][:3]=x["DG"]
    if slope:
        a["joint_G"]=x["DG"].mean(0)
        a["joint_votes"]=x["DG"]
    if peaks:
        for m in ("event","joint"):
            a[m+"_J"]=x["K"][:,30:43]
            a[m+"_z"]=x["X"]
    return a
def fields(x,geo,k):
    if k in ("joint","physics","robust","conservative","coarse"):return direct(x,geo,k)
    if k in ("no_model","both_off","anchor_off","slope_off","peak_off"):
        none=k in ("no_model","both_off")
        x=replace(x,none or k=="anchor_off",none or k=="slope_off",none or k=="peak_off")
    if k in ("no_metric","both_off"):return direct(x,geo,"unguarded")
    if k not in ("equal","combined"):return direct(x,geo,"coarse")
    g=x["joint_G"].astype(float)
    L,ratio=mapping(geo,x,np.pad(g,((0,0),(12,0))),kind="equal"if k=="equal"else "state",width=1.)
    R=L[12:,12:]
    Q=risks(x,R,"coarse")
    R,gap,cond=coordinates(R,Q,3.)
    A,d=hard(x,g,R,"coarse");Q=risks(x,R,"coarse")
    w,c=action(A,d,Q,180. if k=="combined"else 48.)
    valid=bool(w.any()and (A@w).max()<-1.e-10)
    y=R@w if valid else w*0.
    return y/max(abs(T@y).max(),1.e-12),np.array([valid,c["valid"],-(A@w).max(),ratio[2:].mean(),gap,cond,c.get("primal",0.),c.get("tight",0.)])
def direction(v,x,geo):
    states=envs(v,x);past=x["past"]
    choices={};notes=[]
    for k in VARIANTS:
        a,z=fields(x,geo,k)
        b,g=backtrack(states,past,a)
        choices[k]=b;notes.append(np.r_[z,g])
    pair,_=normalize(states,past,[choices["coarse"],choices["no_model"]])
    choices.update(zip(MATCH[:2],pair))
    small=choices["coarse"]*.36
    if small.any()and not recheck(states,past,(T@small).reshape(39,6))[0]:small=choices["coarse"]
    choices.update(small=small,old_meter=choices["coarse"],blind=choices["coarse"],zero=np.zeros(48))
    z=np.stack([choices[k]for k in POL]);size=abs(z@T.T).max(-1)
    assert size.max()<.000800001 and abs(size[-6]-size[-5])<1.e-10
    return dict(alpha=z,notes=np.stack(notes))
def policy(rows,plans):
    actions={}
    for j,k in enumerate(POL):
        coeff=plans[:,j];physical=k in ("no_model","both_off","physics","match_physics","old_meter")
        sensor=rows["K"][:,:,49:]if physical else rows["joint_M"]
        z=(coeff@T.T).reshape(3,39,6);H=np.einsum("hlxa,ha->hlx",sensor.astype(float),coeff)
        actions[k]=(z,H,"blind"if k=="blind"else "full")
    return rows["cmd"],rows["raw"].astype(float),actions
