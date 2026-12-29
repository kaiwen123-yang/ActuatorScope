"""Single-stream contact policies. No true force, plane, stiffness or program identity is passed in.
Methods with action forecasts keep the exact lower policy used for branch training.
"""
from dx_surface import *
DRY=1.e-7
BASE_CTL=("none","static","angle","impulse","filter")
LEARN_CTL=("raw_pair","gravity","observer","observer_pair","ridge")
ACTION_CTL=("choose_raw","choose_neural","choose_guard","choose_ridge")
LAG_CTL=("delay_static","delay_impulse","delay_neural","delay_raw")
ALL_CTL=BASE_CTL+LEARN_CTL+ACTION_CTL+LAG_CTL
CLOSE_FILES=SURFILES+("dx_contactctl.py","dx_fit.py","dx_belief.py","mx_dxdata.py","mx_dxtouch.py",
    "mx_dxtouchfit.py","dx_touchlearn.py","dx_touchscore.py","mx_dxtouchscore.py",DIR/"dxtouch/summary/done.json",
    DIR/"dxtouchfit/summary/done.json",DIR/"dxtouchscore/summary/done.json")

def sigmoid(x):return 1./(1.+np.exp(-np.clip(x,-50.,50.)))
def swish(x):return x*sigmoid(x)

class DirectNet:
    def __init__(self,name,W):
        self.name=name;self.W=W
        self.h=np.zeros(96,dtype="f")
        self.raw=name in ("raw","raw_pair")
        self.full=name in ("full","observer","observer_pair")
        self.physics=name in ("observer","observer_pair")
    def apply(self,n,x):
        return self.W[n+".weight"]@x+self.W[n+".bias"]
    def forward(self,x,prior,baseline,y):
        v=x.astype("f")
        if not self.full:
            v[NREAD:]=0.
            if not self.raw:v[NREAD]=baseline[3]/2.
        f=swish(self.apply("input.0",v))
        wx=self.W["temporal.weight_ih_l0"]@f+self.W["temporal.bias_ih_l0"]
        wh=self.W["temporal.weight_hh_l0"]@self.h+self.W["temporal.bias_hh_l0"]
        r=sigmoid(wx[:96]+wh[:96]);g=sigmoid(wx[96:192]+wh[96:192])
        self.h=g*self.h+(1.-g)*np.tanh(wx[192:]+r*wh[192:])
        level=self.apply("direct.2",swish(self.apply("direct.0",self.h)))
        head=self.apply("response.2",swish(self.apply("response.0",self.h))).reshape(3,15)
        f0=x[60]*2. if self.raw else baseline[3]
        # Exactly the same measured-current anchor and causal differences as in training.
        cur=y[6:]
        if self.physics:a=prior[:14]
        else:a=np.r_[f0,f0,.16*x[24:30],plant.KT*cur]
        estimate=a+2.*self.W["sx"]*level
        base=np.r_[np.repeat(estimate[0],3),abs(cur),abs(estimate[8:14])]+1.8*self.W["sf"]*head[0]
        return estimate,np.vstack([base,base+self.W["sf"]*head[1:]])

class RidgeTick:
    def __init__(self,W):
        self.W=W;self.last=None;self.earlier=None
    def forward(self,x,prior,baseline,y):
        if self.last is None:self.last=self.earlier=x
        q=np.r_[1.,x,self.last,self.earlier]
        state=prior[:14]+q@self.W["state"]
        pred=np.r_[np.repeat(prior[0],3),abs(y[6:]),abs(prior[8:14])]+(q@self.W["forecast"]).reshape(3,15)
        self.earlier=self.last;self.last=x
        return state,pred

def readout_name(key):
    return dict(choose_raw="raw_pair",choose_neural="observer_pair",choose_guard="observer_pair",
                choose_ridge="ridge",delay_static="static",delay_raw="raw_pair",
                delay_impulse="impulse",delay_neural="observer_pair").get(key,key)

class Control:
    def __init__(self,tr,z,j,key,models):
        assert key in ALL_CTL
        self.key=key;self.kind=readout_name(key);self.ref=tr["ref"]
        self.i=0.;self.old=self.ref["last"];self.bias=0.;self.expire=0
        self.mean=0.
        self.model=Observer(tr,z,j)
        self.history=[]
        self.goal=np.array([self.ref["request"][(k+1)*50:(k+5)*50,3].mean()for k in MOMENTS])
        if self.kind=="ridge":self.net=RidgeTick(models["ridge"])
        elif self.kind in LEARN_CTL:self.net=DirectNet(self.kind,models[self.kind])
        else:self.net=None

    def act(self,k,y):
        rec=self.model.read(k,y,self.old,self.i)
        p=rec["p"];b=rec["mechanics"][:6]
        estimate=0.;forecast=None
        # Recompute the gravity-only baseline without velocity rather than using a hidden reference.
        gravity,_=static_force(self.model.filter.geo,(self.model.filter.weight,self.model.filter.data),self.model.m,y)
        if self.net:
            state,forecast=self.net.forward(rec["x"],rec["base"],b,y)
            estimate=float(state[0])
        elif self.kind=="static":estimate=gravity
        elif self.kind=="angle":estimate=rec["base"][14]
        elif self.kind=="impulse":estimate=rec["base"][0]
        elif self.kind=="filter":
            self.mean=.60*self.mean+.40*gravity
            estimate=self.mean
        # If late estimator is available, update the integrator for the next tick only.
        gain=0. if self.key=="none"else NORMAL_GAIN
        feedback=gravity if self.key in ACTION_CTL else estimate
        bias=self.bias if k<self.expire else 0.
        u,it,flag=policy(self.ref,k,y[:6],p,self.old,feedback,self.i,gain,bias)
        if self.key in LAG_CTL:
            r=self.ref["request"][k*50]
            xy=np.r_[r[:2]-p[:2],0.]
            raw=self.ref["base"][k]+self.ref["axis"][k]*self.i+.20*(self.ref["map"]@xy)
            u,flag=clip_command(raw,self.old,self.ref["q"])
        self.old=u;self.i=it
        selected=0
        if k in MOMENTS and self.key in ACTION_CTL:
            target=self.goal[MOMENTS.index(k)]
            error=abs(forecast[:,1]-target)
            if self.key=="choose_guard":
                valid=(forecast[:,2]<=np.maximum(self.ref["request"][:,3].max()+.15,forecast[0,2])+.02)
                limits=forecast[0,3:]+.05*abs(forecast[0,3:])
                valid&=(forecast[:,3:]<=limits+1.e-7).all(1)
                valid&=(error+.025<error[0])
                valid[0]=True
                error=np.where(valid,error,1.e6)
            selected=int(np.argmin(error))
            self.bias=OPTIONS[selected]
            self.expire=k+5
        return u,flag,estimate,selected,rec

def trajectory(tr,z,j,key,models):
    ctl=Control(tr,z,j,key,models)
    sim=tr["sim"];sim.restore(tr["initial"])
    full=[];est=[];flags=[];choices=[];cmds=[]
    for k in range(LC):
        y=sim.x[OBS]+tr["noise"][k]
        u,limit,f,choice,rec=ctl.act(k,y)
        v=sim.step(u,tr["real"][k*50:k*50+50])
        est.append(f);flags.append(limit);choices.append(choice);cmds.append(u);full.append(v)
    return np.concatenate(full),np.array(est),np.array(flags),np.array(choices),np.stack(cmds)

def evaluate_contact(ref,record):
    v,f,flags,choices,u=record
    r=ref["request"]
    target=float(r[:,3].max())
    s=slice(1000,2300)
    force=v[:,50]
    residual=force-r[:,3]
    pressure=force[s]
    xy=np.linalg.norm(v[:,44:46]-r[:,:2],axis=1)
    q=np.r_[rms(residual),rms(residual[s]),1000*rms(xy),1000*rms(xy[s]),v[:,57].max(),
         force[2900:].max(),np.mean(pressure<.1),rms(f[FOCUS]-v[::50,50][FOCUS]),
         rms(f-v[::50,50]),np.sum(abs(residual))*.001,float(np.sum(flags)),v[:,71].max(),
         np.sum(choices!=0),rms(v[::50,18:24]),np.ptp(v[1000:2300,44])*1.e3,
         v[s,57].max()-target,rms(v[:,24:30],0),rms(v[:,32:38],0),v[:,59:71].max(0)]
    assert q.shape==(40,)and np.isfinite(q).all()
    return q
NAMES_C=("force_all_N","force_slide_N","xy_all_mm","xy_slide_mm","peak_N","release_N",
         "loss_fraction","estimated_slide_N","estimated_all_N","abs_impulse_error_Ns",
         "clips","saturation","choices","speed_rad_s","sweep_mm","peak_excess_N")

def joint_contact(v,baseline):
    d=v-baseline
    force=(d[...,0]<-DRY)&(d[...,1]<-DRY)
    lateral=(d[...,2]<=DRY)&(d[...,3]<=DRY)
    peak=(d[...,4]<=DRY)&(d[...,5]<=DRY)&(d[...,6]<=DRY)
    over=(d[...,16:]>DRY).any(-1)
    high=(v[...,16:]>1.05*baseline[...,16:]+DRY).any(-1)
    return dict(force=force,kinematic=force&lateral,task=force&lateral&peak,
                joint=force&lateral&peak&~over,burden=over,over5=high)
