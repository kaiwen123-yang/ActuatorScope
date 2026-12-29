"""Separate better training coverage from better temporal identification.
Only the changed branch of an existing parent is replaced, never the labels of an unchanged physical trajectory.
"""
from mx_dxduet import *
WAVEFILES=D_SIGNED+("mx_dxduet.py","dx_temporal.py",
             DIR/"dxduet/summary/done.json",DIR/"dxduoscore/summary/done.json")
W_TRAIN=("plateau","smooth")
W_TEST=("steady","plateau","chirp","shifted","feedback","feedback_sensor")
W_IDX=4018901
W_CHECK=4018902
W_TOTAL=192
W_GROUP=4
W_BLOCK=16

def pick_ids():
    seed,n,b=DATA_D["train"]
    assert b==16 and n==4096
    rng=np.random.default_rng(W_IDX)
    choices=[]
    for first in range(0,n,b):
        # Two memory and two rate parents per data block, independent of response or event.
        choices.extend(sorted(first+parity+2*int(i)for parity in (0,1)for i in rng.choice(b//2,2,replace=False)))
    return np.array(choices,dtype=int)

def smooth_ramp(t):
    s=np.clip(t,0.,1.)
    return s*s*(3.-2.*s)

def cubic_profile(random,t,start,duration,lead):
    h=np.maximum(0.,t-start+1.)/duration
    n=h.astype(int);u=smooth_ramp(h-n)
    support=np.r_[0.,lead,random.uniform(-1.,1.,n.max()+2)]
    return (1.-u)*support[n]+u*support[n+1]

def curve(tr,seed,i,mode):
    assert mode in W_TRAIN+W_TEST
    gen=np.random.default_rng([seed,i,188])
    c=perturbation(tr,seed,i,"steady","test")
    t=np.arange(LC)
    onset=int(gen.integers(8,28));duration=int(gen.integers(4,12))
    c["start"]=onset;c["duration"]=duration;c["dynamic"]=False
    a=gen.uniform(.15,.38);b=gen.uniform(.035,.085)
    load=gen.uniform(.83,1.17,6);sign=gen.choice([-1.,1.])
    coupling=gen.choice([-1.,1.],size=6)*gen.uniform(.55,1.,size=6)
    calibrated=bool(gen.integers(0,2))
    progress=smooth_ramp((t-onset+1.)/duration)
    if mode=="steady":return c
    if mode in ("feedback","feedback_sensor"):
        c.update(dynamic=True,actual=(mode=="feedback"),level=a*sign*load,
                 ratio=b*coupling,profile=progress)
        return c
    if mode=="plateau":
        shape=progress*sign;convert=progress
    elif mode=="smooth":
        shape=cubic_profile(gen,t,onset,duration,sign)
        convert=cubic_profile(gen,t,onset,duration,1.)
    else:
        # Analytic phase law and cross-channel phase shifts are excluded from training.
        z=np.maximum(t-onset-duration+1.,0.)
        freq=gen.uniform(.08,.19)
        angle=z*freq+gen.uniform(.0015,.0040)*z*z
        shape=progress*sign*np.cos(angle)
        if mode=="chirp":convert=progress*np.cos(angle)
        else:convert=progress*np.cos(1.25*angle+1.15)
    c["kp"]+=a*load*shape[:,None]
    if calibrated:c["kt"]+=b*coupling*convert[:,None]
    else:c["meter"]+=b*coupling*convert[:,None]
    return c

class LoadDependent(World):
    """Use the state before the interval. Never use a reference before its driver delay."""
    def advance(self,k,u):
        c=self.c
        if c.get("dynamic",False):
            x=self.o.x
            t=c["profile"][k]
            motion=np.tanh(x[6:12]*12.)
            drive=np.tanh((x[32:38]-x[:6])*140.)
            # A hidden local gain depending on rotor speed and already shaped reference.
            c["kp"][k]=1.+c["level"]*t*(.55*motion+.45*drive)
            scale=np.tanh((x[24:30]-self.o.geo.g0/plant.KT)*3.)
            if c["actual"]:c["kt"][k]=1.+c["ratio"]*t*scale
        return super().advance(k,u)
    def sensed(self,k):
        c=self.c
        if c.get("dynamic",False)and not c["actual"]:
            # Measurement ratio uses the actual instantaneous state, not a hidden future.
            scale=np.tanh((self.o.x[24:30]-self.o.geo.g0/plant.KT)*3.)
            c["meter"][k]=1.+c["ratio"]*c["profile"][k]*scale
        return super().sensed(k)

def dynamic_session(tr,z,j,c,settings,forks=True,sub=2):
    if not c["dynamic"]:return emit_course(tr,z,j,c,settings,forks,sub)
    obs=permitted(tr)
    model=SplitObserver(obs,z,j);ctrl=Delayed(obs,z,j,"static",None,settings)
    world=LoadDependent(tr,c,sub)
    inputs=[];labels=[];issued=[];plan=[]
    try:
        for k in range(LEN_D):
            y=world.sensed(k)
            q,u,a,clip=causal_packet(model,ctrl,k,y)
            s,t,amp=world.truth(k)
            response=paired_after(world,tr["ref"],k,u,a,forks)
            inputs.append(q)
            labels.append(dict(state=s,theta=t,response=response,amp=amp,clip=np.array(float(clip))))
            issued.append(u);plan.append(a[0])
    finally:world.reset_parameters()
    np.testing.assert_array_equal(issued[1:],plan[:-1])
    x,y=pack(inputs),pack(labels)
    if forks:np.testing.assert_allclose(y["response"][:-1,1],y["response"][1:,0],atol=1.e-10,rtol=0.)
    return x,y

def wave_parent(i,split):
    assert split in ("train","test")
    train=split=="train"
    seed=DATA_D["train"][0]if train else W_CHECK
    spec=sample_setup(seed,i,split)
    tr=trial(seed,i,spec["program"],spec["surface"],strength=spec["strength"])
    z,j=calibrate(tr)
    data=[];truth=[];tags=[]
    for name in W_TRAIN if train else W_TEST:
        c=curve(tr,seed,i,name)
        x,y=dynamic_session(tr,z,j,c,spec["settings"])
        if train and name=="smooth":
            freeze=c["start"]+c["duration"]
            for key in x:np.testing.assert_allclose(x[key][:freeze],data[0][key][:freeze],rtol=1.e-11,atol=1.e-11)
        if not train and name!="steady":
            for key in x:np.testing.assert_array_equal(x[key][:c["start"]],data[0][key][:c["start"]])
        if not train and i<8 and c["dynamic"]:
            q,y0=dynamic_session(tr,z,j,curve(tr,seed,i,name),spec["settings"],False)
            for key in x:np.testing.assert_array_equal(x[key],q[key])
            np.testing.assert_array_equal(y["state"],y0["state"])
        data.append(x);truth.append(y);tags.append([i,c["start"],c["duration"]])
    if train:
        # Check that the selected replacement is attached to its correct existing parent.
        root=verify(DIR/"dxduet"/f"train{i//16*16}",False)
        with np.load(root/"legal.npz")as p:
            stop=tags[0][1]
            for k in data[0]:
                assert data[0][k][:stop].astype("f").tobytes()==p[k][i%16,0,:stop].tobytes()
    plant.robot.cache_clear()
    return pack(data),pack(truth),np.array(tags)
