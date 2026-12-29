"""One actual force estimate and a distinct feedback signal, with all history local to a single controller."""
from mx_dxheadscore import *
from dx_phase import PhaseLaw,permitted,make_observation,BASE_GAINS,gravity_tape
from dx_quickobs import LocalObserver,QO_FILES
from mx_dxphasecal import PC_FILES
BS_C_FILES=BH_SCORE_FILES+QO_FILES+PC_FILES+("mx_dxheadscore.py","mx_dxphasecal.py",
     "dx_bstream.py",DIR/"dxheadscore/summary/done.json")
BS_C_SEED=4019541
BS_C_ACT=(("local","original","direct"),*((b,k,"mixed")for b in BHC_REFS for k in ("original","interaction","high20")),
          ("frozen","state","mixed"),("frozen","track","exact"),("frozen","filtered","exact"),
          ("frozen","original","positive"),("frozen","high20","positive"),("frozen","high20","deadband"),
          ("frozen","interaction","direct"),("frozen","high20","direct"))
BS_C_LABELS=tuple("_".join(q)for q in BS_C_ACT)

def load_live_bs():
    teachers={}
    for b,code in BHC_KEYS.items():
        directory=verify(DIR/"dxoctfit"/(code if b=="linear"else name_oct(code,OCT_SEEDS[0])))
        teachers[b]=dict(np.load(directory/"packet.npz"))
    params={(b,key):dict(np.load(bh_dir(b,key,BS_SEED[0])/"head.npz"))for b in BHC_REFS for key in BHC_TRAIN}
    for rule in ("track","filtered"):
        params[("frozen",rule)]=dict(np.load(bh_dir("frozen",rule,BS_SEED[0])/"head.npz"))
    return teachers,params

class ReadStream:
    def __init__(self,version,models):
        teacher,coeff=models
        self.b,self.k,self.rule=version
        if self.b!="local":
            typ=BHC_KEYS[self.b];code=OCT_KIND.get(typ,typ)
            self.estimate=Predictor(code,{code:teacher[self.b]})
            if self.k!="original":
                key="interaction"if self.k=="high20"else self.k
                self.head=SingleHead(coeff[(self.b,key)])
        self.pre=0.;self.late=0.;self.hp=0.
    def step(self,o):
        l=float(o["aux"][23])
        if self.b=="local":return l,l
        state,_,theta=self.estimate.forward(o)
        f=float(state[0]);self.pre=.8*self.pre+.2*(f-l)
        if self.k!="original":
            x=o["x"].copy()
            if self.b=="gru":
                x[NREAD:]=0.
                vec=arrange_features(x,np.zeros_like(o["split"]),theta,state,f,f,f)
            else:
                vec=arrange_features(x,o["split"],theta,state,f,l,l+self.pre)
            vec[-2:]=0.
            correction=self.head.step(vec)
            if self.rule=="exact":return f,l+self.pre+correction
            if self.k=="high20":
                self.hp=.8*self.hp+.2*correction
                correction-=self.hp
            f+=correction
        self.late=.8*self.late+.2*(f-l)
        if self.rule=="direct":return f,f
        if self.rule=="deadband":return f,l+np.sign(self.late)*max(0.,abs(self.late)-.05)
        if self.rule=="positive":return f,l+max(0.,self.late)
        assert self.rule=="mixed"
        return f,l+self.late

class ActuatorFeedback:
    def __init__(self,tr,z,j,arm,models):
        v=permitted(tr)
        self.ctrl=PhaseLaw(v,z,j,"static",BASE_GAINS,None,False)
        self.ctrl.offset=gravity_tape(self.ctrl.pi,z)
        self.obs=LocalObserver(v,z,j)
        self.sensor=ReadStream(arm,models)
    def next(self,k,y):
        a=self.ctrl;p=a.pi
        u=p.committed.copy()
        r=self.obs.read(k,y,p.last,p.integral)
        frame=make_observation(r,a.ref,y)
        force,value=self.sensor.step(frame)
        changed=a.advance(k,value,r["p"],float(r["aux"][24]))
        assert np.array_equal(u,p.last)
        return u,changed,force,value

def bs_trajectory(tr,z,j,condition,arm,models,sub=2):
    law=ActuatorFeedback(tr,z,j,arm,models)
    env=LoadDependent(tr,condition,sub)
    data=[];cmd=[];clip=[];instant=[];ctrl=[]
    try:
        for k in range(LC):
            u,limited,force,val=law.next(k,env.sensed(k))
            data.append(env.advance(k,u))
            cmd.append(u);clip.append(limited);instant.append(force);ctrl.append(val)
    finally:env.reset_parameters()
    path=np.stack(cmd)
    assert abs(np.diff(path,axis=0)).max()<.02500001 and abs(path-tr["ref"]["q"]).max()<.12000001
    v=np.vstack(data)
    trial0=(v,np.asarray(ctrl),np.r_[False,clip[:-1]],np.zeros(LC),path)
    result0=evaluate_contact(tr["ref"],trial0)
    return np.r_[result0,rms(np.array(instant)[20:46]-v[1000:2300:50,50]),rms(np.array(instant)-v[::50,50])]
