"""A single causal rollout. Kinematics, feedback and replans all use this episode's own history."""
import time,numpy as np
from zk_io import controller,init_world,report,load_control,weigh,sw_sample,plant,envelope_fit,probe
from vb_signal import sense,amend,prepose
from mx_vbfit import infer,models
from vd_plan import search,world_set,CAP
def bank():
    return load_control(["fuse"]),weigh(),{k:models(k)for k in ("paired","gru","single")}
def update(a,features,history,k,weights,mode,seed,pose,rounds):
    x=np.stack(features)
    assert len(x)==k+1
    if mode=="physical":
        mu=np.zeros(91);sd=mu.copy()
    else:
        mean,spread,_=infer(x[None],weights[mode]);mu=mean[0,-1];sd=spread[0,-1]
    z=x[:,53:66];prior=np.r_[abs(z[:,0]).max(),abs(x[:,35:41]).max(0),abs(z[:,7:]).max(0)]
    if mode=="physical":
        fb=envelope_fit(a.ref["nominal"],a.ref["nominal"]-x[:,5]*.001,x[:,6],x[:,53],"observer_pair")["model"]
    else:fb=None
    scenes=world_set(a,k,mu,sd,fb,mode)
    return search(a.geom,scenes,seed,prior,pose,rounds)
def execute(s,r,i,b,h,rep,den,times=(24,32),mode="paired",pose=True,rounds=2,pulse=0,
             fixed=False,reuse=None,return_cache=False):
    m,weights,nets=b;w=weights[h][0]
    a=controller(s,m,w,geometry=False);env=init_world(s,r,i,den,rep)
    obs=[];issued=[];flags=[];sigs=[];logs=[];cache={};decisions=[];timing=[]
    tape=np.zeros((64,6))
    try:
        for k in range(64):
            stamp=time.perf_counter();y=env.sensed(k)
            if k==0:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==4 and fixed:tape=prepose(a.geom,y[:6])
            if k==19 and pulse:probe(a,pulse)
            u,_,signal,hit=a.step(k,y);obs.append(sense(a,k,y,u))
            if k in times:
                prev=tape.copy()
                if reuse is not None and k in reuse:
                    x,z,t,count=reuse[k];np.testing.assert_array_equal(x,np.stack(obs))
                    tape[k+1:]=z[k+1:]
                else:
                    z,t,count=update(a,obs,issued,k,nets,mode,tape[k+1:],pose,rounds)
                    tape[k+1:]=z
                assert np.array_equal(tape[:k+6],prev[:k+6])and abs(tape).max()<=CAP+1.e-9
                decisions.append(np.r_[k,count,(time.perf_counter()-stamp)*1.e3,abs(tape-prev).max(),t.ravel()])
                if return_cache:cache[k]=(np.stack(obs),tape.copy(),t,count)
            if k<63 and tape[k+1].any():hit=amend(a,u,tape[k+1])or hit
            issued.append(u);sigs.append(signal);flags.append(hit)
            logs.append(env.advance(k,u))
            timing.append(1000.*(time.perf_counter()-stamp))
    finally:env.reset_parameters()
    score,tr=report(a,logs,sigs,flags,issued)
    # Angle and mechanical advantage are scorer-side readouts, never used in the planner.
    xy=np.vstack(logs)[::50,12:18]
    J=np.stack([a.geom.terms(q)[3]for q in xy])
    item=dict(y=score,u=np.array(issued),z=tape,q=xy,J=J,force=np.vstack(logs)[:,50],features=np.stack(obs),detail=np.array(decisions),time=np.array(timing))
    if return_cache:item["cache"]=cache
    return item
