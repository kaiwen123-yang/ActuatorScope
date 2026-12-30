"""Build competing directions from causal estimated dynamics and an estimated pre-cut history."""
from kv_feedback import *
from jx_control import linearise,FD_RATIOS,stack_mn,qualifies
from dx_contactctl import joint_contact,DRY
from dx_directional import FD_IDX,FD_EPS
from jx_episode import run_stream
from time import perf_counter

WIN_FILES=KV_SRC+("kv_window.py",)
PEAK=np.r_[4,18:30]
RMS=np.r_[0,2,6:18]
def prefix_est(agent):
    # 20 reported positions, estimates of current axial torque and measured currents.
    d=np.array(agent.sensor.raw);joint=d[:,6:].reshape(20,6,10)
    pos=agent.past_xy if hasattr(agent,"past_xy")else None
    assert pos is not None and len(pos)==20
    goal=agent.ref["request"][:1000:50]
    xy=np.linalg.norm(np.stack(pos)-goal[:,:2],axis=1)*1000.
    y=np.column_stack((d[:,0]-goal[:,3],xy,joint[...,0],joint[...,3]))
    return np.mean(y*y,0),np.max(np.column_stack((d[:,0],abs(y[:,2:]))),0)

def extend(x,prefix):
    if prefix is None:return x
    square,peak=prefix
    y=x.copy()
    y[RMS]=np.sqrt((x[RMS]**2*2200+square*1000)/3200)
    y[PEAK]=np.maximum(y[PEAK],peak)
    return y

def collect_prefix(sample,models,seed,i,pulse=False):
    agent=build_agent(sample,models,pulse);agent.past_xy=[]
    env=init_world(sample,seed,i,2)
    pre=[]
    try:
        for k in range(20):
            y=env.sensed(k)
            if k==0:agent.start_step(y,sample[0]["d"]["m0"],sample[3])
            agent.past_xy.append(agent.geom.terms(y[:6])[4][:2].copy())
            pre.append(agent.step(k,y)[0])
            if k<19:env.advance(k,pre[-1])
    finally:env.reset_parameters()
    cut=agent.predict()
    return dict(origin=cut,prefix=prefix_est(agent),obs=np.stack(agent.sensor.raw),
                hidden=np.stack(agent.sensor.memory),cmd=np.stack(pre))
def alternatives(info,col,prefix=None,near=False):
    sets=[]
    for z in info:
        g=z["G"].copy();raw=z["output"];y=extend(raw,prefix)
        if prefix is not None:
            scale=(2200./3200)*raw[RMS]/y[RMS].clip(1.e-10)
            g[RMS]*=scale[:,None]
            g[PEAK[y[PEAK]>raw[PEAK]+DRY]]=0.
        if near:
            # A second peak must be separated by at least 30 ms.
            pc=z["segments"]
            extra=[]
            for j in range(13):
                p=pc[:,j,0];high=int(p.argmax())
                idx=np.flatnonzero(abs(np.arange(len(p))-high)>=3)
                k=idx[np.argmax(p[idx])]
                if p[k]>=.98*y[PEAK[j]] and p[k]>DRY:extra.append(pc[k,j,1:])
            if extra:g=np.vstack([g,*extra])
        sets.append(g)
    return stack_mn(sets,col)
def choose(info,vec,prefix=None):
    motion=reserved_basis(5)@vec.reshape(8,6)
    winner=np.zeros_like(motion);best=0.;size=0.
    if abs(motion).max()>1.e-10:
        for s in FD_RATIOS:
            delta=s*motion
            low=np.inf
            for z in info:
                v=extend(replay_horizon(z["estimate"],delta)["y"],prefix)
                base=extend(z["output"],prefix)
                if not qualifies(v,base):break
                low=min(low,base[1]-v[1])
            else:
                if low>best:best=low;winner=delta;size=s
    return winner,np.array([abs(motion).max(),size,best])
def model_info(cut,kernel,rate,h):
    q=candidates(cut,kernel,rate,HYPOTHESES[h])
    info=[linearise(v)for v in q]
    col=motion_scales({"y":info[0]["output"]})
    return info,col
