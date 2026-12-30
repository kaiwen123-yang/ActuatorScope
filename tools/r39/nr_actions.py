"""Command geometry and virtual evidence. Only pending actions and hypothetical rollouts enter these routines."""
from nr_energy import *
from lh_freedom import all_steps,PEAK,extend,DRY,replay_horizon,motion_scales,qualifies
from kv_feedback import combine
from kv_learn import intervals
from kv_live import candidates,HYPOTHESES
from lh_risk import signals,load_rise,risk
from lh_select import decisions,read_models
from dx_hnoise import linearise
from kv_learn import setup
import time
FILES=SRC_NR+("nr_actions.py","lh_dense.py","lh_risk.py","lh_select.py","mx_lhrisk.py",
    DIR/"lhrisk/summary/done.json",DIR/"lhpolicy/summary/done.json")
NAMES=("stay","margin","wide","free","smooth","joint_free","joint_smooth","late","neighbor","half","raw","opposite")
K_DEPLOY=10
SEEDS=(45101,45102,45103)
DATA={"train":(4050011,288),"cal":(4050012,72),"dev":(4050013,72)}
def worlds(packet,m):
    return [v for g in HYPOTHESES for v in candidates(packet[0],m[1]["fuse"],m[3],g)]
def derivatives(ws):
    eye=np.ascontiguousarray(np.eye(44)[:,4:])
    out=[]
    for model in ws:
        q=[linearise(dict(model,basis=np.ascontiguousarray(eye[:,i:i+8])))for i in range(0,40,8)]
        out.append(dict(q[0],G=np.concatenate([d["G"]for d in q],-1),
                       extra=np.concatenate([d["segments"][:,:,1:]for d in q],-1)))
    return out
def peak_faces(info,prefix):
    # Active constraints and the strongest alternative peak at least 30 ms away.
    items=[]
    for a in info:
        g=a["G"].copy()
        size=a["segments"][:,:,0]
        for j in range(13):
            p=size[:,j];t=p.argmax()
            keep=np.flatnonzero(abs(np.arange(len(p))-t)>=3)
            k=keep[np.argmax(p[keep])]
            if p[k]>max(prefix[1][j],.97*p[t],1.e-7):
                g=np.vstack((g,a["extra"][k,j]))
        items.append(dict(a,G=g))
    scale=motion_scales(dict(y=info[0]["output"]))[:6]
    rows=[]
    for q in items:
        v=q["G"].reshape(-1,40,6)*scale;v[:,0]=0.
        v=v.reshape(len(v),-1);length=np.linalg.norm(v,axis=1)
        mask=length>1.e-10;mask[PEAK[q["output"][PEAK]+DRY<prefix[1]]]=False
        rows.append(v[mask]/length[mask,None])
    A=np.ascontiguousarray(np.vstack(rows))
    x=np.zeros(240);out=np.zeros(4);rhs=np.zeros(len(A));cost=np.zeros(240)
    rc=all_steps()(len(A),A.ctypes.data,rhs.ctypes.data,cost.ctypes.data,.16,0.,320,x.ctypes.data,out.ctypes.data)
    ray=np.zeros((44,6))
    if not rc and np.max(A@x)<0.:
        ray[4:]=x.reshape(40,6)*scale/max(1.,abs(x).max())
        ray[:5]=0.
    return ray
def menu(packet,info,h,training=True):
    pref=packet[1]
    local=info[3*h:3*h+3]
    common=[info[k]for k in (0,3,6)]+[local[1],local[2]]
    rays=[solve_grid(local,pref,"old"),solve_grid(local,pref,"old",.75),
        solve_grid(local,pref,"free"),solve_grid(local,pref,"smooth"),
        solve_grid(common,pref,"free"),solve_grid(common,pref,"smooth"),
        solve_grid(local,pref,"tail"),peak_faces(local,pref)]
    moves=[np.zeros((44,6))];gain=[0.]
    for j,ray in enumerate(rays):
        search=common if j in (4,5)else local
        move,improve=evaluate_ray(search,pref,ray)
        moves.append(move);gain.append(improve)
    half=.5*moves[3]
    v=np.inf
    for a in local:
        pred=extend(replay_horizon(a["estimate"],half)["y"],pref);old=extend(a["output"],pref)
        if not qualifies(pred,old):v=0.;break
        v=min(v,float(old[1]-pred[1]))
    moves.append(half if v>0. else np.zeros_like(half));gain.append(v)
    if training:
        moves.extend([rays[2],-rays[2]]);gain.extend([0.,0.])
    x=np.stack(moves)
    assert not x[:,:5].any()and np.isfinite(x).all()
    return x,np.asarray(gain)
def trace(w,edit):
    z=replay_horizon(w,edit,trace=True)
    a=z["history"];g=w["inputs"][4]
    f=np.column_stack((a[:,0]-g[:,3],(a[:,3:5]-g[:,:2])*1000.,a[:,12:24]))
    return a[:,12:24],intervals(combine(f,np.column_stack((a[:,0],abs(a[:,12:24]))),a[:,6:12])),z["y"]
def signature(x0,x,pre,coarse=False):
    # Compute paired statistics at every virtual sample; include the same estimated pre-cut peak.
    p0=abs(x0);p=abs(x)
    p0[0]=np.maximum(p0[0],pre);p[0]=np.maximum(p[0],pre)
    d=decompose(x0,x,p0,p)
    dx=x-x0
    out=[d[:,:10]]
    # Histograms expose temporal localization of squared-response contributions.
    f=lambda a:a.reshape(11,200,12)
    blocks=np.stack([2.*f(x0*dx).sum(1)/3200.,(f(dx)**2).sum(1)/3200.,
                 f(p0).max(1)-p0.max(0),f(p).max(1)-f(p0).max(1),
                 f(dx).max(1),f(dx).min(1)],-1)
    return np.column_stack([*out,blocks.transpose(1,0,2).reshape(12,-1)])
def synthesize(packet,info,h,latest,moves,gain):
    base=packet[1];primary=info[h*3:h*3+3]
    predictions=[];levels=[];terms=[]
    for j,item in enumerate(primary):
        w=item["estimate"]
        cache={};parts=[]
        for i,v in enumerate(moves):
            key=v.tobytes()
            if key not in cache:cache[key]=trace(w,v)
            wave,q,z=cache[key]
            if not i:reference=wave
            parts.append(signature(reference,wave,base[1][1:]))
            if not j:predictions.append(q);levels.append(extend(z,base))
        terms.append(parts)
    return dict(moves=moves,gain=gain,trace=np.stack(predictions),values=np.stack(levels),
          obs=latest[0],hidden=latest[1],hyp=h,prior=base[0],past=base[1],features=np.stack(terms,1))
def design(s,m,w,seed,i,training=True,blind=False):
    packet,_,h,at,issued=origin(s,m,w,seed,i)
    if blind:h=0
    info=derivatives(worlds(packet,m))
    moves,gain=menu(packet,info,h,training)
    return dict(**synthesize(packet,info,h,at,moves,gain),cmd=issued)
