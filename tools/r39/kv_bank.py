"""Frozen current and trajectory corrections. Bank construction accepts prefix estimates only."""
from kv_window import *
from mx_kvpeak import read_peak,FILES as PEAK_FILES
from kv_predict import infer_r,load_r,intervals,setup,torch
from mx_kvest import read_state,features,tensors
from jx_control import compute_bank
from dx_conserve import active_h
from dx_future import reserved_basis
from dx_multinoise import cone_mn
from concurrent.futures import ThreadPoolExecutor

K_FILES=tuple(dict.fromkeys(WIN_FILES+PEAK_FILES+("mx_kvest.py","mx_kvpeak.py","mx_kvroll.py","kv_bank.py",
           DIR/"kvpeak/summary/done.json",DIR/"kvest/summary/done.json",DIR/"kvbound/summary/done.json")))
SEED_C=4030031
N_C=72
SLOT=43201
METHODS=("first","physical","early","late","strict")
def bundles():
    setup(SLOT)
    return read_state("hybrid",SLOT),load_r("hybrid",SLOT),read_peak("late_time",SLOT)

class Revised(Recorded):
    def __init__(self,wires,packet):
        super().__init__("fuse",wires)
        self.state,self.spec=packet
        self.bias2=0.;self.estimate=[]
    @torch.no_grad()
    def step(self,d):
        super().step(d)
        x,_=features(dict(obs=self.raw[-1][None],hidden=self.memory[-1][None]),self.spec)
        z=self.state(*tensors(x,"cpu")).numpy()[0]
        self.estimate.append(z)
        l=float(d["aux"][23]);self.bias2=.8*self.bias2+.2*(float(z[0])-l)
        return float(z[0]),l+max(0.,self.bias2)

def controller(sample,models,weights,updated=True,pulse=False,geometry=True):
    tr,z,j,_=sample
    agent=CausalArm(tr["d"]["q"],tr["geo"],tr["tape"],z,j,"fuse",models[0],pulse,geometry)
    agent.sensor=Revised(models[0],weights[0])if updated else Recorded("fuse",models[0])
    agent.past_xy=[]
    return agent
def seal(agent):
    # Virtual dynamical model and copied summaries only. No environment, noise seed, family or real tape.
    prefix=prefix_est(agent)
    if isinstance(agent.sensor,Revised):
        goal=agent.ref["request"][:1000:50,3];z=np.stack(agent.sensor.estimate)
        prefix[0][0]=np.mean((z[:,0]-goal)**2);prefix[0][8:14]=np.mean(z[:,7:]**2,0)
        prefix[1][0]=z[:,0].max();prefix[1][7:13]=abs(z[:,7:]).max(0)
    return agent.predict(),prefix,reading(agent)
def reading(agent):
    return np.array(agent.sensor.raw[-1],dtype="f"),np.array(agent.sensor.memory[-1],dtype="f")
def directions(info,col,prefix):
    full=alternatives(info,col,prefix)
    near=alternatives(info,col,prefix,True)
    rows=np.concatenate([cone_mn(z["G"],col)for z in info])
    reserve=active_h(rows,np.zeros((0,48)),np.empty(0),0.)
    if (rows@reserve).max()>=0.:reserve=np.zeros(48)
    return [reserved_basis(5)@v.reshape(8,6)for v in (full,near,reserve*col)]

def bank(packet,kernel,rate,pool=None,ratios=FD_RATIOS):
    # Each scenario has its own simulated feedback stream.
    cut,prefix,early=packet
    mapper=map if pool is None else pool.map
    worlds=[m for gain in HYPOTHESES for m in candidates(cut,kernel,rate,gain)]
    infos=list(mapper(linearise,worlds))
    d=[]
    for h in range(3):
        q=infos[3*h:3*h+3];col=motion_scales(dict(y=q[0]["output"]))
        d.append(directions(q,col,prefix))
    base=[extend(z["output"],prefix)for z in infos]
    def scan(el):
        h,j,alpha=el
        if abs(d[h][j]).max()<=1.e-10:return 0.
        score=np.inf
        for t in range(3*h,3*h+3):
            y=extend(replay_horizon(worlds[t],alpha*d[h][j])["y"],prefix)
            if not qualifies(y,base[t]):return 0.
            score=min(score,float(base[t][1]-y[1]))
        return score
    gains=np.array(list(mapper(scan,[(h,j,r)for r in ratios for h in range(3)for j in range(3)]))).reshape(-1,3,3)
    acts=np.zeros((3,4,44,6))
    for h in range(3):
        for j in range(3):
            k=gains[:,h,j].argmax()
            if gains[k,h,j]>0.:acts[h,1+j]=ratios[k]*d[h][j]
    assert not acts[:,:,:5].any()
    def predict(idx):
        h,j,t=idx
        m=worlds[3*h+t];move=acts[h,j]
        # One nominal path per action for the learned correction. The two stress paths were screened above.
        return intervals(virtual(m,move)[0])
    matrix=np.stack(list(mapper(predict,[(h,j,0)for h in range(3)for j in range(4)]))).reshape(3,4,44,49)
    return acts,gains.max(0),matrix,early,prefix,perf_counter()

def aggregate(v,prefix):
    # Model output over three suffixes is compared to its own no-edit forecast.
    u=v.astype(float);sq=u[...,15:30]**2
    f=np.sqrt((sq[...,0].sum(-1)+20.*prefix[0][0])/64.)
    s=np.sqrt(sq[...,:26,0].mean(-1))
    xy=np.sqrt((sq[...,1:3].sum((-1,-2))+20.*prefix[0][1])/64.)
    slide=np.sqrt(sq[...,:26,1:3].sum(-1).mean(-1))
    rms=np.sqrt((sq[...,3:].sum(-2)+20.*prefix[0][2:])/64.)
    pk=np.maximum(u[...,30:43].max(-2),prefix[1])
    return np.concatenate([np.stack([f,s,xy,slide],-1),pk[...,:1],rms,pk[...,1:]],-1)

def outcome(bank0,h,at,model):
    acts,gain,mat,early,prefix,_=bank0
    data=dict(trace=mat[h][None,None].astype("f"),a=at[0][None,None],h=at[1][None,None],g=np.array([[h]]))
    z=infer_r(data,*model)[0,0]
    # Before k=25 all candidates have exactly the same future prefix.
    assert abs(z[:,:5]-z[:1,:5]).max()<1.e-4
    return aggregate(z,prefix)
def select(bank0,h,latest,weights,method):
    acts,gain,mat,early,prefix,_=bank0
    ids=np.flatnonzero(gain[h]>0.)+1
    if method=="first":return int(gain[h,0]>0.)
    if not len(ids):return 0
    if method=="physical":return int(1+np.argmax(gain[h]))
    at,model=(early,weights[1])if method=="early"else(latest,weights[2])
    v=outcome(bank0,h,at,model)
    delta=v-v[0]
    if method=="strict":
        valid=(delta[ids,:2]<-DRY).all(1)&(delta[ids,2:]<=DRY).all(1)
        ids=ids[valid]
        if not len(ids):return 0
    # Relative peak and RMS change, with 0.01 in the corresponding native unit as a floor.
    risk=(delta[:,5:]/np.maximum(v[0,5:],.01)).max(1)
    priority=(delta[:,0]+delta[:,1])*.5+.015*np.maximum(risk,0.)+.12*np.maximum(delta[:,4],0.)
    return int(ids[np.argmin(priority[ids])])
