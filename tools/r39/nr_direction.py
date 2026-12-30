"""Direct B-to-C transfer. Tighten individual rows from causal predicted energy and peak risk."""
from nr_select import *
from lh_freedom import motion_scales,qualifies
from kv_bank import SEED_C
FOLLOW=(4050031,4050032)
CONTROL=("stay","wide","free","smooth","joint","all9","all9_free","reweighted","guided","amplitude")
RULES_C=CONTROL+("physical","rank","shield")
ARM_FILES=SELECT_FILES+("nr_direction.py","mx_nrjoint.py","mx_nrresult.py",DIR/"nrresult/summary/done.json")
def tighten(info,prefix,demands,smooth=3.):
    # min normalized margin in each row increases in proportion to demand.
    scale=motion_scales(dict(y=info[0]["output"]))[:6]
    t=np.arange(40)
    H=np.maximum(0.,1.-abs(t[:,None]-t[None,:])/smooth)
    H/=H.sum(1,keepdims=True);H[0]=0.
    matrices=[]
    target=np.ones(30);target[6:]=demands
    for q in info:
        a=np.einsum("ntj,tk->nkj",q["G"].reshape(30,40,6),H)*scale
        a=a.reshape(30,240);lens=np.linalg.norm(a,axis=1)
        keep=lens>1.e-10;keep[PEAK[q["output"][PEAK]+DRY<prefix[1]]]=False
        matrices.append(a[keep]/(lens*target)[keep,None])
    A=np.ascontiguousarray(np.vstack(matrices))
    x=np.zeros(240);meta=np.zeros(4);rhs=np.zeros(len(A));cost=np.zeros(240)
    fn=all_steps()
    status=fn(len(A),A.ctypes.data,rhs.ctypes.data,cost.ctypes.data,.16,0.,256,x.ctypes.data,meta.ctypes.data)
    motion=np.zeros((44,6))
    if not status and np.max(A@x)<0.:
        u=H@x.reshape(40,6)
        motion[4:]=u*scale/max(1.,float(abs(u).max()))
    assert not motion[:5].any()
    return motion
def offer(info,prefix,form,bias=0.):
    return evaluate_ray(info,prefix,solve_grid(info,prefix,form,bias))
def synth(packet,info,h,at,moves,gain):
    d=synthesize(packet,info,h,at,np.stack(moves),np.array(gain))
    return {k:np.asarray([v])for k,v in d.items()}
def advice(s,m,w,root,i,j):
    models=weights(j,True)
    packet,_,h,at,cmd=origin(s,m,w,root,i)
    info=derivatives(worlds(packet,m));pref=packet[1]
    local=info[h*3:h*3+3];common=[info[k]for k in (0,3,6)]+local[1:]
    a,b=offer(common,pref,"smooth")
    q=synth(packet,info,h,at,[np.zeros_like(a),a],[0.,b])
    x=inputs(q,"parts")
    p=infer(q,*models["parts"],x)
    r=causal_infer(q,*models["cause"],x)
    prob=.5*(p["prob"][0,1,:,2]+r["rise"][0,1])
    component=.5*(p["quant"][0,1]+r["quant"][0,1])
    inc=np.r_[component[:,0]+component[:,1],component[:,2]+component[:,3]]
    norm=np.r_[q["values"][0,0,6:18]**2,q["values"][0,0,18:30]]
    weight=1.+1.8*prob+.5*np.tanh(np.maximum(inc,0.)/(.002*norm+1.e-7))
    weight/=weight.mean()
    values=[(np.zeros_like(a),0.),offer(local,pref,"old",.75),offer(local,pref,"free"),
          offer(local,pref,"smooth"),(a,b),offer(info,pref,"smooth"),offer(info,pref,"free")]
    # Keep the same physical screening for uniform vs neural margins.
    for group in (common,info):
        values.append(evaluate_ray(group,pref,tighten(group,pref,weight)))
    # Deliberately prefer the largest admissible step under all scenarios.
    ray=solve_grid(info,pref,"smooth")
    last=(np.zeros_like(ray),0.)
    for alpha in (1.,.5,.25,.125,.0625,.03125,.015625,.0078125):
        score=np.inf
        for z in info:
            pred=extend(replay_horizon(z["estimate"],alpha*ray)["y"],pref)
            base=extend(z["output"],pref)
            if not qualifies(pred,base):break
            score=min(score,float(base[1]-pred[1]))
        else:last=alpha*ray,score;break
    values.append(last)
    moves,gains=zip(*values);d=synth(packet,info,h,at,moves,gains)
    x=inputs(d,"parts")
    e=assess_weight(d,models,"parts",x)[0]
    f=assess_weight(d,models,"cause",x)[0]
    score=.5*(e+f)
    ok=d["gain"]>0.
    physical=pick(-d["gain"],ok)[0];rank=pick(score,ok)[0]
    # Follow a common direction by default, deviate only if the learned risk margin is large.
    prefer=score.copy();prefer[:,4]-=.1
    shield=pick(prefer,ok)[0]
    return dict(moves=np.stack(moves),cmd=cmd,picks=np.array([physical,rank,shield]),
                weight=weight,risk=prob,gain=np.array(gains),score=score[0])
