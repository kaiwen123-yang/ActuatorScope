"""Measured-history controller adapter for the array-valued physical grid.
The frozen CPU export in dx_surfacepath used SurfaceFilter only.
"""
from dx_surfacepath import *

def contact_input(tr,z,j,force_weights,params,sub=2):
    r=tr["ref"];g=tr["geo"];sim=tr["sim"]
    sim.restore(tr["initial"]);sim.sub=sub
    base=Delayed(permitted(tr),z,j,"static",None,BASE_GAINS)
    estimate=SplitObserver(permitted(tr),z,j)
    net=CachedReadout("gate_features",force_weights)
    readers={k:SurfaceFilter(k,params[k])for k in TP_SENSORS}
    height=[];rate=[];force=[];labels={}
    actions=[];limits=[];history=[]
    cost=[]
    for k in range(20):
        y=sim.x[OBS]+tr["noise"][k]
        data=estimate.read(k,y,base.last,base.integral)
        packet=make_observation(data,r,y)
        state,_,_=net.forward(packet)
        vec,h,v,f=surface_features(packet,state)
        height.append(h);rate.append(v);force.append(f)
        tic=time.perf_counter()
        for model in readers.values():model.add(vec)
        if k in (14,19):
            t=envelope_fit(0.,np.asarray(height),np.asarray(rate),np.array(force),"observer_pair")
            frame=np.r_[t["model"],t["spread"],t["mode"]]
            u={tag:model.surface(frame)for tag,model in readers.items()}
            for key,b in u.items():assert np.isfinite(b).all()and b[1]>0. and b[2]>0. and b[3]>=0.,key
            if k==14:labels.update(mean_700=t["model"],curve_700=u["grid_curve"])
            else:labels.update(nominal=np.r_[0.,900.,10.,0.],mean_950=t["model"],mode_950=t["mode"],
                    packet_950=u["packet_label"],packet_response=u["packet_curve"],
                    observed_parameters=u["observer_label"],grid_parameters=u["grid_label"],curve_950=u["grid_curve"])
        cost.append(1000.*(time.perf_counter()-tic))
        issued,flag,_=base.act(k,y)
        history.append(sim.step(issued,tr["real"][50*k:50*k+50]))
        actions.append(issued.copy());limits.append(flag)
    for key,v in labels.items():v[0]+=r["nominal"]
    d=dict(start=20,ref=r,mass=base.mass,preview=base.preview,I=base.integral,last=base.last.copy(),
           next=base.committed.copy(),co=expansion_by_stamp(r,20),geometry=g,sensor=estimate,coef=z,mode=j)
    truth=dict(actual=sim.state(),prefix=np.vstack(history),commands=np.stack(actions),clip=limits)
    return d,truth,labels,cost
