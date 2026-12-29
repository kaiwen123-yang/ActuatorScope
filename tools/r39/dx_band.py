"""Falsification tests for complementary feedback; no downstream waveform labels at deployment."""
from mx_dxphasecal import *
BAND_FILES=PC_FILES+("mx_dxphasecal.py","dx_band.py",DIR/"dxphasecal/summary/done.json")
BAND_NAMES=("static","local","dynamic","correct05","correct20","correct50","reverse",
            "low_neural","low_local","fixed20","fixed80","fast_static","slow_gru","slow_linear",
            "current_truth","slow_truth")
SECRET=("current_truth","slow_truth")
BL_SIGNALS=("feedback_bias","abs_bias","phase_error","force_ripple","pressure_estimate","tracking",
        "early_track","late_track","excess_change","angle_peak")
def conf_band(tr,z,j,method,models,param):
    core={"slow_gru":"plain","slow_linear":"ridge_split"}.get(method,
             "local"if method in ("local","low_local","slow_truth")else
             "static"if method in ("static","current_truth")else "dynamic")
    return PhaseLaw(permitted(tr),z,j,core,param,models)

def signal_band(mode,static,local,neural,target,truth,old):
    if mode=="static":return static,old
    if mode=="local":return local,old
    if mode=="dynamic":return neural,old
    if mode=="current_truth":return truth,old
    if mode=="fixed20":return .80*local+.20*neural,old
    if mode=="fixed80":return .20*local+.80*neural,old
    slow=neural;fast=local;alpha=.20
    if mode=="reverse":slow=local;fast=neural
    elif mode=="low_neural":fast=target
    elif mode=="low_local":slow=local;fast=target
    elif mode=="fast_static":fast=static
    elif mode=="slow_truth":slow=truth
    elif mode=="correct05":alpha=.05
    elif mode=="correct50":alpha=.50
    elif mode not in ("correct20","slow_gru","slow_linear"):raise ValueError(mode)
    state=(1.-alpha)*old+alpha*(slow-fast)
    return fast+state,state

def extra_scores(raw,ref):
    tape,f,clip,_,cmd=raw
    r=ref["request"][:,3]
    e=tape[:,50]-r
    s=slice(20,46)
    z=e[::50][s];obs=f[s]-r[::50][s]
    q=obs-z
    return np.r_[q.mean(),abs(q.mean()),rms(np.diff(q)),rms(np.diff(z)),rms(q),rms(z),
         rms(e[0:1000]),rms(e[2300:]),rms(np.diff(cmd,axis=0)),tape[:,53].max()]

def evaluate_band(tr,z,j,c,method,models,sub,params=BASE_GAINS,trace=False):
    controller=conf_band(tr,z,j,method,models,params)
    ref=tr["ref"]
    body=LoadDependent(tr,c,sub)
    clips=[];commands=[];filtered=[];all0=[]
    previous=0.
    try:
        for k in range(LC):
            pi=controller.pi
            current=pi.committed.copy()
            y=body.sensed(k)
            f,p=static_force(controller.geom,pi.pair,pi.mass,y)
            local=neural=0.
            if controller.observer is not None:
                v=controller.observer.read(k,y,pi.last,pi.integral)
                local=float(v["aux"][23])
                if method not in ("local","low_local","slow_truth"):
                    neural=float(controller.net.forward(make_observation(v,ref,y))[0][0])
            truth=None
            if method in SECRET:
                # Ground-truth contact is made available only to the two named diagnostics.
                truth=force_label(tr["geo"],body.o.x,c["env"][50*k])
            measurement,previous=signal_band(method,f,local,neural,ref["request"][50*k,3],truth,previous)
            clipped=controller.advance(k,measurement,p,0.)
            if not np.array_equal(current,pi.last):raise ValueError("live action")
            actual=body.advance(k,current)
            if truth is not None:assert abs(actual[0,50]-truth)<1.e-8
            clips.append(clipped);all0.append(actual);commands.append(current);filtered.append(measurement)
    finally:body.reset_parameters()
    wire=np.stack(commands)
    assert abs(np.diff(wire,axis=0)).max()<.02500001
    record=(np.vstack(all0),np.array(filtered),np.r_[False,clips[:-1]],np.zeros(LC),wire)
    scores=np.r_[evaluate_contact(ref,record),extra_scores(record,ref)]
    if trace:return scores,record
    return scores
