"""Protect actual RMS and peak comparisons against several unobserved future error realizations.
Nominal and edited trials use the same noise in each estimated world.
"""
from dx_conserve import *
from mx_dxhcontrol import H_CONTROLS
HN_FILES=PLAN_FILES+("mx_dxhcontrol.py","mx_dxhfixed.py","dx_hnoise.py",
      DIR/"dxhfixed/summary/done.json",DIR/"dxphasecal/weights/done.json")
SUN=("none","known_one","known9","inferred_one","inferred3","inferred9","inferred17","whiten9",
     "whiten17","smaller9","multiple","local9","static9")
def draw_scenarios(n,seed=4019117,count=8):
    noise=np.random.default_rng(seed).normal(size=(count,n,12))*NOISE
    return [np.zeros((n,12)),*[sign*w for w in noise for sign in (1.,-1.)]]

def with_noise(m,noise):
    p,mat,ctrl,*rest=m["inputs"]
    assert noise.shape==(m["n"],12)
    return dict(m,inputs=(p,mat,np.r_[ctrl[:15],noise.ravel()],*rest))

def linearise(m):
    a=replay_horizon(m,tangent=True,trace=False)
    return dict(estimate=m,output=a["y"],G=a["g"],segments=a["peak"])

def slope_terms(w,col):
    g=w["G"]*col
    # Task RMS, pressure peak and release, joint RMS and joint maxima. Inactive zero rows do not constrain.
    norm=np.linalg.norm(g,axis=1)
    ok=norm>1.e-12;require=ok.copy()
    if not ok[:4].all():raise ArithmeticError("uninformative task")
    A=g[require]/norm[require,None]
    rms=g[np.r_[0:4,6:18]]
    z=rms/np.maximum(1.e-12,np.linalg.norm(rms,axis=1)[:,None])
    peaks=w["segments"];limit=w["output"][np.r_[4,18:30]]
    free=np.maximum(0.,limit-peaks[...,0])
    slope=peaks[...,1:]*col
    magnitude=np.linalg.norm(slope,axis=-1)
    # The winning sample is included among the metric derivatives above.
    sel=(magnitude>1.e-12)&(free>1.e-12)&(np.sum(abs(slope),axis=2)>=free)
    return A,slope[sel]/magnitude[sel,None],free[sel]/magnitude[sel],z

def candidate_plan(windows,trust=.00125,whiten=0.,bias=.75):
    w=windows[0];m=w["estimate"]
    col=motion_scales(dict(y=w["output"]),trust)
    blocks=[slope_terms(row,col)for row in windows]
    A,C,b,signals=zip(*blocks)
    A,C,b=map(np.concatenate,(A,C,b))
    transform=np.eye(48)
    if whiten and len(windows)>1:
        x=np.stack(signals)
        r=(x-x.mean(0)).reshape(-1,48)
        vals,Q=np.linalg.eigh((r.T@r)/len(windows))
        transform=(Q*(1.+whiten*np.maximum(0.,vals))**-.5)@Q.T
        A=A@transform;C=C@transform
        a=np.linalg.norm(A,axis=1);c=np.linalg.norm(C,axis=1)
        A/=a[:,None];C/=c[:,None];b/=c
    direction=active_h(A,C,b,bias)
    z=transform@direction
    z/=max(1.,abs(z).max())
    return m["basis"]@(z*col).reshape(8,6),len(A)+len(C)

def screen_plan(windows,trust=.00125,whiten=0.,bias=.75):
    t0=time.perf_counter()
    action,rows=candidate_plan(windows,trust,whiten,bias)
    chosen=np.zeros_like(action);calls=0;minimum=0.;amp=0.
    if abs(action).max()>1.e-10:
        for alpha in SCALES_H:
            trial=alpha*action
            gain=[]
            for record in windows:
                y=replay_horizon(record["estimate"],trial)["y"]
                calls+=1
                if not qualifies(y,record["output"]):break
                gain.append((record["output"][:2]-y[:2]).min())
            else:
                chosen=trial;minimum=float(min(gain));amp=alpha
                break
    return chosen,np.r_[len(windows),rows,calls,amp,minimum,abs(chosen).max(),1.e3*(time.perf_counter()-t0)]

def package_models(packet,oracle=None):
    scenarios=draw_scenarios(LC-packet["start"])
    models={}
    for kind,n in (("attention",17),("static",9),("local",9),("known",9)):
        if kind=="known"and oracle is None:continue
        m=informed_model(packet,kind)if kind!="known"else oracle
        models[kind]=[linearise(with_noise(m,w))for w in scenarios[:n]]
    return models

def choose_models(models,name):
    if name=="multiple":
        return sum((models[k][:3]for k in ("attention","local","static")),[]),{}
    kind="known"if name.startswith("known")else "local"if name=="local9"else"static"if name=="static9"else"attention"
    n=1 if name.endswith("one")else (3 if name.endswith("3")else (17 if name.endswith("17")else 9))
    return models[kind][:n],dict(trust=.00025 if name=="smaller9"else .00125,whiten=40. if name.startswith("whiten")else 0.)
