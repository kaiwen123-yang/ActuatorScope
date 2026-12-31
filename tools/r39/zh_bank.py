"""Generate already screened moves, then evaluate *the same* moves on two mechanism branches.
Only the six-axis predictions for one legal prefix enter a deployed readout."""
import numpy as np
from mx_zxtrial import (load_B,load_C,models,ensemble,load_control,weigh,sw_sample,plant,episode,wrap,precommit,
                      gate_model,collect,checked,Bforecast,Cforecast,cdata,proposal,packseq,DIR,verify)
from mx_zetrial import EF
from ze_expand import anchored,factors,propose as expanded
from zu_search import solve
from zq_value import feature_batch,targets
from zp_move import forecast,pool,pose_basis,scale_for,feasible
from mx_ztfit import predict
from zv_fast import build
from zs_basis import keys
HB=EF+("zh_bank.py",)
ACTIONS=("hold","wide","reduced","expand","full","balance","shrink","plain","fused","short")
def setup():
    return load_control(["fuse"]),weigh(),ensemble("joint"),models("tangent"),load_B("coupled"),load_C("joint")
def system(s,m,w,r,i,tap,n,prior,b,c):
    a,d=collect(s,m,w,r,i,tap)
    ctx,H=anchored(a,d,n,prior)
    x=ctx[-1]
    G=Bforecast(x,b);intent=Cforecast(cdata(x),c)
    return ctx,H,G,intent,d
def generate(sys):
    ctx,H,b,c,_=sys
    ray=proposal(ctx,b,c,"strict")
    reduced=checked(ctx,ray,b)
    wide=solve(ctx,{"G":H[0]},mode="wide")["z"]
    full=expanded(ctx,H,b,c)
    vals=[np.zeros_like(wide),wide,reduced,checked(ctx,full,b)]
    for kw in (dict(ratio=1.),dict(config="equal")):
        vals.append(checked(ctx,expanded(ctx,H,b,c,**kw),b))
    vals.extend([checked(ctx,full,b,"shrink"),checked(ctx,proposal(ctx,b,c,"prior"),b)])
    # Convex interpolation is not assumed feasible; screen the actual finite movement.
    v=.5*(wide+reduced)
    from zf_retract import verify_trials
    use=v if feasible(verify_trials(ctx,v[None]).max(1)).item()else np.zeros_like(v)
    small=.65*reduced
    use2=small if feasible(verify_trials(ctx,small[None]).max(1)).item()else np.zeros_like(v)
    vals.extend((use,use2))
    z=np.stack(vals)
    assert z.shape==(len(ACTIONS),39,6)and not z[:,:5].any()and np.max(abs(z))<=.0037501
    return z
def observable(sys,moves):
    ctx,H,b,c,d=sys;packet,worlds,W,lift,net,x=ctx
    v,p,past,geo,*_=packet
    q=forecast(worlds,lift,moves,past,*pool(worlds,moves))
    scale=scale_for(worlds[0]);scale=scale.max()*(scale/scale.max())**.45
    N,_,_=pose_basis(geo,x["q"],scale)
    angle=np.einsum("tij,ntj->nti",N,moves/scale)*scale
    pack=dict(**q,history=x["h"],info=x["aux"],angles=angle,past=past)
    f={k:a[0]for k,a in feature_batch(pack).items()}
    assert abs(f["channels"][0]).max()<1.e-7
    f["channels"][0]=0.
    U,V,P,Q=factors();flat=moves.reshape(len(moves),234);h=flat@V.T
    # Add a learned correction only on the measured span. Preserve the actual nonlinear physical replay.
    update=h@(b["G"]-H[0]@U).T
    pred=f["central"]+update
    scatter=np.sqrt((h*h)@(b["spread"]**2).T)
    sigma=np.linalg.norm(h,axis=1)[:,None]*(b["sd"]*b["units"])
    frac=np.linalg.norm(flat@Q,axis=1)/np.maximum(1.e-9,np.linalg.norm(flat,axis=1))
    ch=np.concatenate((f["channels"],np.stack([pred,scatter,sigma],-1)),axis=-1)
    ok=feasible(q["delta"].max(1))&(f["scale"]>.0001001)
    assert not ok[0]
    return dict(h=f["h"],context=f["context"],orbit=f["orbit"],signals=f["traj"],channel=ch,
         ref=pred,anchor=f["anchor"],amp=f["scale"],outside=frac,ok=ok,cmd=d["cmd"])
