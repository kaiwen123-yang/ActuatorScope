"""Use new evidence while planning the later command. The real three-way drive change is hidden.
For each probe treatment, all choices use the identical history until the 1250 ms action.
"""
from mx_dxjointmodel import *
from dx_issue import Estimation,ISSUE_FILES
from dx_quickobs import native_context
from concurrent.futures import TimeoutError as NoPlan
SW_FILES=tuple(dict.fromkeys(JOINT_FILES+ISSUE_FILES+("mx_dxjointmodel.py","dx_switch.py",
          DIR/"dxjointmodel/summary/done.json")))
SW_TRAIN=4019591
SW_DEV=4019592
SW_WIDTH=8
SW_COUNT={"fit":288,"test":96}
SW_DOSAGE=.18
SW_PROFILES=("natural","pulse")
SW_FEATURES=("current","gain","hybrid")

def sw_sample(seed,i):
    tr=trial(seed,i,C_DRIVER[i%4],C_MATERIALS[(i//4)%3])
    z,j=calibrate(tr)
    sign=float(np.random.default_rng([seed,i,381]).choice([-1.,1.]))
    return tr,z,j,sign

class PilotSwitch(Estimation):
    def __init__(self,q,geo,tape,z,j,models,pulse=False,role="main",geometry=True):
        self.pulse=pulse;self.role=role;self.geom=geo;self.coef=z;self.j=j
        self.start=tape[-1].copy();self.nominal=q
        view=dict(geo=geo,ref=dict(q=q,start=self.start,last=self.start),tape=tape)
        self.obs=LocalObserver(view,z,j)
        arm=("local","original","direct")if role=="local"else ("frozen","high20","positive")if role=="positive"else MAIN_B
        self.sensor=ReadStream(arm,models)
        self.positions=[];self.rates=[];self.reports=[];self.signals=[]
        self.geometry=geometry
        if geometry:self.geometry_init()
    def start_step(self,y,mass,sign):
        ref=context(dict(q=self.nominal,m0=mass),self.geom,self.start,y,sign)
        self.ref=ref
        view=dict(geo=self.geom,ref=ref)
        self.obs.ref=ref;self.obs.filter.last=ref["start"].copy()
        self.ctrl=PhaseLaw(view,self.coef,self.j,"static",BASE_GAINS,None,False)
        self.ctrl.offset=gravity_tape(self.ctrl.pi,self.coef)
        self.observer=self.ctrl
        self.tap=np.zeros((44,6))
        if self.pulse:
            self.tap[0]=SW_DOSAGE*ref["axis"][20]
            self.tap[1]=-SW_DOSAGE*ref["axis"][21]
    def step(self,k,y):
        if self.geometry:self.ready(k)
        a=self.ctrl;p=a.pi
        u=p.committed.copy()
        record=self.obs.read(k,y,p.last,p.integral)
        d=make_observation(record,a.ref,y)
        current,signal=self.sensor.step(d)
        if k<20:
            self.positions.append(float(record["p"][2]))
            self.rates.append(float(self.geom.terms(y[:6])[3][2]@record["base"][2:8]))
            self.reports.append(current)
        if 16<=k<=24:
            # All terms below come from the legal readout before any plan has been incorporated.
            self.signals.append(np.r_[y[6:],d["aux"][24:31],d["split"][:21],d["x"][24:42],
                        current,signal,d["static"][0],d["aux"][23]])
        flag=a.advance(k,signal,record["p"],float(record["aux"][24]))
        assert np.array_equal(p.last,u)
        if k==19 and self.role=="main":lock_gravity(self)
        if self.pulse and k in (19,20):
            p.committed,hit=clip_command(p.committed+self.tap[k-19],u,a.ref["q"])
            flag=flag or hit
        return u,current,signal,flag
    def make_model(self):
        a=self.ctrl;p=a.pi;r=self.ref
        assert p.step==20 and self.role=="main"and len(self.reports)==20
        contact=envelope_fit(r["nominal"],np.asarray(self.positions),np.asarray(self.rates),np.asarray(self.reports),"observer_pair")
        sensor=SimpleNamespace(filter=SimpleNamespace(obs=SimpleNamespace(device=self.obs.filter.obs.device.o)))
        packet=dict(start=20,ref=r,mass=p.mass,preview=p.preview.copy(),I=p.integral,last=p.last.copy(),
            next=p.committed.copy(),co=self.context_table(),geometry=a.geom,sensor=sensor,coef=self.coef,mode=self.j)
        m=estimate_law(packet,contact["model"])
        # The first command was already modified at k=19. The known second excitation is in the preview.
        if self.pulse:m["plan"][1,:6]+=self.tap[1]
        return m
    def amend(self,k,y,edit,flag):
        if not 24<=k<LC-1:return flag
        r=self.ref;p=self.ctrl.pi
        delta=edit[k-19]
        if not np.any(delta):return flag
        raw=p.committed
        if flag:
            tip=self.geom.terms(y[:6])[4]
            raw=p.preview[k]+r["axis"][k+1]*p.integral+.60*(r["map"][:,:2]@(r["request"][50*k,:2]-tip[:2]))
        p.committed,flag=clip_command(raw+delta,p.last,r["q"])
        return flag
    def evidence(self):
        assert len(self.signals)==9
        return np.stack(self.signals)

def switch_features(history,which,count):
    a=history[...,:(5+count),:]
    if which=="current":a=a[...,:6]
    elif which=="gain":a=a[...,6:13]
    else:assert which=="hybrid"
    before=a[...,:5,:]
    after=a[...,5:,:]
    centered=after-before[...,-1:,:]
    average=before.mean(-2)
    difference=after.mean(-2)-average
    raw=np.concatenate([difference,average,after.reshape(*a.shape[:-2],-1),centered.reshape(*a.shape[:-2],-1)],-1)
    return raw.astype(float)

def learn_sensor(obs,which,count):
    x=switch_features(obs,which,count)
    y=np.broadcast_to(np.eye(3),(*x.shape[:-1],3)).reshape(-1,3)
    x=x.reshape(len(y),-1)
    center=x.mean(0);scale=np.maximum(.01,x.std(0))
    r=(x-center)/scale
    v=np.linalg.solve(r.T@r+.10*len(r)*np.eye(r.shape[1]),r.T@y)
    return center,scale,v

def select_shift(obs,params,which="hybrid",count=4):
    center,scale,v=params
    x=switch_features(obs,which,count)
    scores=((x-center)/scale)@v
    return scores.argmax(-1)

def collect_switch(sample,models):
    tr,z,j,sign=sample
    cells=[]
    for use in (False,True):
        variants=[]
        for change in JOINT_FACTORS:
            env=LoadDependent(tr,drive_switch(tr,change),2)
            a=PilotSwitch(tr["d"]["q"],tr["geo"],tr["tape"],z,j,models,use,geometry=False)
            commands=[]
            try:
                for k in range(25):
                    y=env.sensed(k)
                    if k==0:a.start_step(y,tr["d"]["m0"],sign)
                    u,_,_,_=a.step(k,y)
                    commands.append(u.copy())
                    env.advance(k,u)
            finally:env.reset_parameters()
            v=a.evidence()
            if variants:np.testing.assert_array_equal(v[:5],variants[0][:5])
            elif not use:ref=np.stack(commands)
            elif use:np.testing.assert_array_equal(np.stack(commands)[:20],ref[:20])
            variants.append(v)
        cells.append(variants)
    plant.robot.cache_clear()
    return np.array(cells)
