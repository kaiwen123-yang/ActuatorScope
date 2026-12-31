"""Predict three legal packet continuations at k=19 and defer gain selection to k=24.
The pre-worker receives only copied calibrated observers and observed prefix packets."""
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from zv_fast import packet
from zz_clock import state,controller,initialize,episode,wrap,Resident,probe,parallel_screen
from zg_live import TIME_FILES,split,spline,Geometry,full,indicators,matrix,PEAK,delayed,attach
from zr_mask import ResponseArm,OBS,predicted_contact,environments
from zp_move import sim,worlds,wave,learned
from zk_io import report,init_world
from zu_search import eval_step
from mx_zxtrial import request,sw_sample,load_control,weigh,ensemble,models,gate_model,load_B,load_C
from zx_joint import Bforecast,Cforecast,cdata
from mx_zgwait import GF
from zn_graph import FastLift
from zl_tangent import Lift
SF=TIME_FILES+("zi_preview.py",)
HYP=(0.,-.18,.18)
def clone(s,m,w):
    # No hidden configuration, contact surface, disturbance program or future measurement is given to a copy.
    t,coef,j,sign=s
    initial=dict(d=dict(q=t["d"]["q"].copy()),geo=Geometry(t["geo"].q0.copy()),tape=t["tape"].copy())
    return controller((initial,coef.copy(),j,sign),m,w)
def simulate(agent,history,issued,shift):
    obs=list(history);cmd=list(issued)
    assert len(obs)==len(cmd)==20 and agent.ctrl.pi.step==20
    mat=state(agent,obs,cmd)["mat"]
    arm=ResponseArm(agent.ref["q"],agent.coef,agent.j,True)
    arm.restore(agent.obs.filter.obs.device.o.state());arm.fn=predicted_contact();arm.sub=2
    for k in range(20,25):
        # Use the middle onset of the hypothesized change window, before advancing interval 21.
        if k==22:arm.args[0][30:36]*=1.+shift
        arm.step(cmd[-1],environments(mat,50));z=arm.x[OBS].copy()
        u=agent.step(k,z)[0];cmd.append(u.copy());obs.append(z)
    return state(agent,obs,cmd)
def finalize(pt,work,engine,models,device):
    v,d,past,q0,qr,delta=pt
    g=Geometry(q0);p=(v,d,past,g,qr,delta)
    raw=[u.result()for u in work]
    b0=dict(v=v,y=raw[0][0],G=np.hstack([z[1]for z in raw]),trace=raw[0][2])
    W=np.ascontiguousarray(np.concatenate([z[3]for z in raw],axis=-1)[:,:,:234])
    pk=raw[0][4][:,:,0];J=np.concatenate([t[4][:,:,1:]for t in raw],axis=-1)[:,:,:234]
    if device:lift,net,_=attach(v,d,b0,W,engine)
    else:lift,net,_=learned(v,d,b0,W,models[0])
    # Each hypothesis contributes a nominal preview only. Three physical scenarios return after the actual readout.
    b=[b0]*3;x=indicators(p,b,W,lift,net)
    x["integrated"]=x["ref"].copy();x["integrated"][:,30:43]=pk
    x["W"]=(W.reshape(-1,234)@matrix()).reshape(39,49,60);x["W"][:,30:43]=J@matrix()
    A=np.stack([full(x["h"],past,z["y"],z["G"])[1]for z in b+[net]])
    if device:est=engine.forecast(x);decision=engine.solve(x);decision["coeff"]=decision["L"]@decision["v"]
    else:est=Bforecast(x,models[1]);decision=Cforecast(cdata(x),models[2])
    return (p,b,W,lift,net,x),A,est,decision
def proposals(agents,obs,cmd,engine,nets,pool,device=False,lags=(0,1)):
    S=spline();inputs=[]
    # Separate shadow states can propagate concurrently. The CUDA graph buffers are serialized below.
    streams=[pool.submit(simulate,a,obs,cmd,g)for a,g in zip(agents,HYP)]
    for agent,predicted in zip(agents,streams):
        d=predicted.result()
        pt=packet(agent,d,engine,device)
        pending=[pool.submit(split,pt[0],np.ascontiguousarray(S[:,j:j+8]),True)for j in range(0,40,8)]
        inputs.append((pt,pending))
    waves=[]
    for pt,w in inputs:
        ctx,A,B,C=finalize(pt,w,engine,nets,device)
        # Delay is fixed before seeing any actual post-cut observations.
        waves.append([delayed(ctx,A,B,C,L,evaluator=lambda b,l,p,u:(u,))for L in lags])
    v=np.array(waves)
    for j,L in enumerate(lags):assert not v[:,j,:L].any()
    assert np.isfinite(v).all()
    return v
def post_forecast(pt,reader,device,pool=None):
    v,d,past,*_=pt
    W=worlds(v)
    def part(j):
        z=sim(W[j],log=j==0)
        return dict(v=W[j],y=z["y"],trace=wave(z["h"],W[j]["args"][4])if not j else None)
    b=[part(i)for i in range(3)]if pool is None else list(pool.map(part,range(3)))
    lift=FastLift(d,b[0],reader)if device else Lift(d,b[0]["trace"],reader)
    return b,lift,past
def identify(mu):return int(np.argmin(abs(np.array(HYP)-mu[-1])))
def first(s,m,w,r,i,gate):
    a=controller(s,m,w);env=init_world(s,r,i,2)
    clones=[clone(s,m,w)for _ in HYP]
    obs=[];cmd=[];tap=0
    try:
        for k in range(20):
            y=env.sensed(k);obs.append(y.copy())
            for h in [a,*clones]:
                if not k:h.start_step(y,s[0]["d"]["m0"],s[3])
                if k==19:probe(h,tap)
                v=h.step(k,y)[0]
                if h is a:cmd.append(v.copy())
                else:np.testing.assert_array_equal(v,cmd[-1])
            if k==18:tap=2*int(request(state(a,obs,cmd),gate)[0][-1])
            if k<19:env.advance(k,cmd[-1])
    finally:env.reset_parameters()
    return clones,obs,cmd,tap
