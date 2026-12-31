"""Integrated A/B/C policy. Actions are proposed without access to the physical outcome labels."""
import numpy as np
from mx_flow import DIR,verify
from zr_gate import decide,GF
from zr_mask import before
from zv_fast import packet,compute,build
from zv_engine import EF
from mx_ztfit import predict as predict_B,load as load_B,SEEDS as Bseeds,name as Bname
from mx_zwfit import load as load_C,proposed,SEEDS as Cseeds,key as Cname,FF
from zw_data import features
from zu_search import program,unit,eval_step
from zu_core import mapping,core,norm,active
from zs_basis import matrix,PEAK
from zp_move import DRY,sim,flags,wave
from zl_path import score
BMOD=("coupled","winner","recurrent","nocross","noresponse","timing")
CMOD=("joint","forecast","recurrent","nocross","direct","equal")
FILES=GF+EF+FF+("zr_mask.py","zx_joint.py",DIR/"zrgate/lock/done.json",
     *tuple(DIR/"ztfit"/Bname(k,j)/"done.json"for k in BMOD for j in Bseeds),
     *tuple(DIR/"zwfit"/Cname(k,j)/"done.json"for k in CMOD for j in Cseeds))
def setup_gate():return dict(np.load(verify(DIR/"zrgate/lock")/"rank.npz"))
def request(d,gate):
    h,p=before(d)
    choice,forecast=decide(gate,h[None].astype("f"),p[None])
    return choice[0],forecast[0]
def Bforecast(x,model):
    a=predict_B(build(x),model)
    vals={k:v[0,0].astype(float)for k,v in a.items()if k in ("G","sd","prob","spread")}
    vals["units"]=model[0][1]["g0"]
    return vals
def cdata(x,equal=False):
    return features({k:v[None,None]for k,v in x.items()if k in ("aux","q","scale","response","ref","corrected","h","past","base")},not equal)
def Cforecast(data,model):
    y=proposed(data,model)
    # In the variant without policy loss, the learned preference offset has no direct target.
    # Omit that offset rather than using its arbitrary initialization to define the baseline.
    if model[0][0].kind=="forecast":
        from kv_learn import tensors,torch
        from zw_data import design as normalized
        with torch.no_grad():
            inp=tensors(normalized(data,model[0][1]),"cpu")
            out=[]
            for m,_ in model:
                _,g,t=m(*inp)
                out.append(m.solve(g[0],m.importance+torch.nn.functional.logsigmoid(t[0]))[0].numpy())
        v=np.mean(out,0).astype(float);v=v/max(np.linalg.norm(v),.03)
    else:v=y["v"][0,0]
    L=data["L"][0,0]
    return dict(v=v,coeff=L@v,L=L)
def blend(ctx,B,C,policy="strict",slope=.82):
    x=ctx[-1];R=C["L"]
    q=x["response"]@R;g=B["G"]@R
    valid=active(g,B["prob"])
    direct=unit(C["v"])
    goal=(1.-slope)*(.15*unit(g[0])+.85*unit(g[1]))-slope*direct
    rows=[]
    if policy!="intent":
        for w in q:
            use=active(w)
            rows.append(unit(w[use]))
    if policy!="prior":
        rows.append(unit(g[valid]))
    # High row uncertainty calls for a wider normalized margin, not a looser external limit.
    s=uncertainty(B)
    if policy!="prior"and policy!="plain":
        rows[-1]=rows[-1]/(1.+.75*s[valid,None])
    A=np.vstack(rows)
    v=core(A,np.zeros(len(A)),goal,.8)
    if not v.any()or (A@v).max()>=-1.e-10:return np.zeros(60)
    return R@v
def uncertainty(B):
    size=norm(B["G"])/np.sqrt(60.)
    noise=B["sd"]*B["units"]+norm(B["spread"])/np.sqrt(60.)
    return noise/np.maximum(noise+size,1.e-10)
def radius(B):
    # A dimensionless inverse confidence from force plus the twelve average effort channels.
    trust=np.median(1.-uncertainty(B)[np.r_[0,1,6:18]])
    return float(np.clip(.36*trust**2,.045,.30))
def map_to_tape(c):
    U=(matrix()@c).reshape(39,6)
    return U/max(1.,abs(U).max()/.00125)
def proposal(ctx,B,C,rule):
    p,b,W,lift,net,x=ctx
    if rule in ("strict","plain","intent","prior"):c=blend(ctx,B,C,rule)
    elif rule=="direct":c=C["coeff"]
    else:raise ValueError(rule)
    u=map_to_tape(c)
    assert not u[:5].any()
    return u
def checked(ctx,u,B,style="max",evaluator=eval_step):
    p,b,W,lift,net,x=ctx
    if not u.any():return u*0.
    if style=="max":return evaluator(b,lift,p[2],u)[0]
    if style=="adapt":
        # Re-screening is essential even under a smaller step.
        a=radius(B);return evaluator(b,lift,p[2],u,(a,.5*a,.25*a))[0]
    if style=="shrink":
        full=evaluator(b,lift,p[2],u)[0]
        if not full.any():return full
        return evaluator(b,lift,p[2],full,(.36,.15))[0]
    if style=="tenth":return evaluator(b,lift,p[2],u,(.10,.03))[0]
    raise ValueError(style)
def local_test(ctx,B,u,scale=None):
    # Diagnostic only. Neural signed derivative + physical 5% envelope in place of strict internal veto.
    # The independent external simulator still uses every unmodified hard criterion.
    p,b,W,lift,net,x=ctx
    if not u.any():return u*0.
    scale=radius(B)if scale is None else scale
    z=u*scale
    coef=np.linalg.lstsq(matrix(),z.ravel(),rcond=1.e-10)[0]
    margin=B["G"]@coef
    if np.max(margin[:2])>=-DRY or np.max(margin[2:])>DRY:return u*0.
    for w in b:
        q=sim(w["v"],z)
        delta=flags(q["y"],w["y"],p[2])
        if delta[5]>DRY or delta[-1]>DRY:return u*0.
        if (delta[:5]>.05*np.maximum(w["y"][:5],.001)+DRY).any():return u*0.
        if (delta[6:30]>.05*np.maximum(w["y"][6:30],.001)+DRY).any():return u*0.
    return z
def physical_step(ctx,u):
    # Same post-update plant, action grid, and three scenarios, without the neural intervention row.
    from zk_solve import screen
    return screen(ctx[1],u,ctx[0][2])[0]
def plans(ctx,B,C,diag=True):
    p,b,W,lift,net,x=ctx
    bb=B["coupled"];cc=C["joint"]
    actions={"hold":np.zeros((39,6))}
    for k,mode,kind in (("physics","physical","equal"),("legacy","legacy","equal"),
                   ("zt","pair","state"),("peaks","peaks","state")):
        u,*_=program(x,p[3],bb["G"],bb["prob"],mode=mode,kind=kind)
        actions[k]=checked(ctx,u,bb)
        if k=="physics":actions["physical_only"]=physical_step(ctx,u)
    for k,method,z in (("joint","coupled","joint"),("winner","winner","joint"),
                       ("gru","recurrent","recurrent"),("no_cross","nocross","nocross"),
                       ("no_response","noresponse","joint"),("no_decision","coupled","forecast"),
                       ("timing","timing","joint"),("fixed","coupled","equal")):
        a=B[method];c=C[z];move=proposal(ctx,a,c,"strict")
        actions[k]=checked(ctx,move,a)
        if k=="joint":
            for style in ("shrink","adapt","tenth"):actions[style]=checked(ctx,move,a,style)
            if diag:actions["local"]=local_test(ctx,a,move)
    for style in ("prior","plain"):
        actions[style]=checked(ctx,proposal(ctx,bb,cc,style),bb)
    if diag:
        u=proposal(ctx,bb,cc,"intent")
        actions["intent"]=local_test(ctx,bb,u)
        actions["intent10"]=local_test(ctx,bb,u,.10)
        actions["direct"]=local_test(ctx,bb,proposal(ctx,bb,cc,"direct"))
    return actions
