"""Controlled surface representation comparison: alter inferred contact law, not the observation history.
A dormant action starts after the common 0.95-s cut. Earlier surface estimates can be substituted alone.
"""
from dx_hnoise import *
from dx_phase import make_observation,permitted
TP_SENSORS=("packet_label","packet_curve","observer_label","grid_label","grid_curve")
TP_SET=("no_edit","nominal","mean_700","mean_950","mode_950","packet_950",
        "packet_response","observed_parameters","grid_parameters","curve_700","curve_950","combined")
class SurfaceFilter:
    def __init__(self,model,coeff):
        self.kind=model;self.w=coeff;self.h=np.zeros(64,dtype="f")
    def layer(self,k,x):return self.w[k+".weight"]@x+self.w[k+".bias"]
    def add(self,vec):
        x=swish(self.layer("enc.0",vec.astype("f")*self.w["mask"]))
        wx=self.w["rep.weight_ih_l0"]@x+self.w["rep.bias_ih_l0"]
        wh=self.w["rep.weight_hh_l0"]@self.h+self.w["rep.bias_hh_l0"]
        r=sigmoid(wx[:64]+wh[:64]);g=sigmoid(wx[64:128]+wh[64:128])
        self.h=g*self.h+(1.-g)*np.tanh(wx[128:]+r*wh[128:])

    def surface(self,summary):
        v=summary.astype("f")
        c=self.w["center"];s=self.w["scale"]
        if self.kind.startswith("grid"):
            mu=((v[:4]-c)/s).clip(-.98,.98)
            features=np.r_[mu,v[4:8]/s,(v[8:]-c)/s]
            shift=np.arctanh(mu)
        else:features=np.zeros(12,dtype="f");shift=np.zeros(4,dtype="f")
        raw=self.layer("head.2",swish(self.layer("head.0",np.r_[self.h,features])))
        return (c+s*np.tanh(raw+shift)).astype(float)

def surface_features(d,state):
    x=d["x"];w=float((x[54:60]*.30)@state[2:8])
    height=.005+.010*x[50]
    vector=np.r_[x[:NREAD],.25*d["tare"],state[:2]/2.,w/.040,height/.004,
                 d["static"]/2.,d["prior"][:2]/2.,d["aux"][22:24]/2.,
                 d["split"][[0,7,14]],x[NREAD+6:NREAD+8]]
    assert vector.shape==(87,)
    return vector.clip(-10.,10.),height,w,float(state[0])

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
            t=envelope_fit(0.,height,rate,np.array(force),"observer_pair")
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

def estimate_law(packet,material):
    o=packet["sensor"].filter.obs.device
    state=o.state();old=o.fn
    try:
        o.fn=predicted_contact()
        o.step(packet["last"],environments(material,50))
        x=snapshot(o)
    finally:
        o.restore(state);o.fn=old
    p=model_vector(packet["geometry"],packet["coef"],packet["mode"],True)
    return forecast_horizon(packet,p,x,np.r_[material,0.,0.,0.])

def estimated_action(packet,labels,key,cache,scenarios):
    if key=="no_edit":return np.zeros((44,6)),np.zeros(7)
    if key=="combined":lookups=(("mean_950",3),("mode_950",3),("curve_950",3))
    else:lookups=((key,9),)
    sources=[]
    for name,count in lookups:
        if name not in cache:
            m=estimate_law(packet,labels[name])
            cache[name]=[linearise(with_noise(m,noise))for noise in scenarios]
        sources.extend(cache[name][:count])
    return screen_plan(sources)
