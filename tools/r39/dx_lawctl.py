"""Per-packet inference and policy selection. Learned models are fixed at deployment.
The nominal continuation never reads the actual next four conditions or forces.
"""
from dx_policybank import *
SEED_POLICY=40801
LEARNED=("raw","sensed","rollout_input","rollout","raw_joint","rollout_joint","sensed_joint")
FEATURED=("rollout_input","rollout","rollout_joint")
EVALUATED=("fixed","boost","rule","physical","ridge",*LEARNED,"limit5","noload","calibrated","benefit")
F_FILES=BFILE+("dx_lawnet.py","dx_lawscore.py","dx_lawctl.py","mx_dxlawscore.py","mx_dxlawtrain.py",
               "mx_dxforkforce.py","mx_dxlawnative.py",DIR/"dxlawtrain/summary/done.json",
               DIR/"dxlawscore/summary/done.json",DIR/"dxforkforce/summary/done.json",DIR/"dxlawnative/summary/done.json")

def cost_estimate(table,cap):
    return np.maximum(table[:,0],0.)+.045*np.maximum(table[:,1],0.)+.2*np.maximum(table[:,2]-max(cap,.15)-.12,0.)

def select_act(pred,cap,policy,gate=0.):
    utility=cost_estimate(pred,cap);ok=np.isfinite(utility)
    if policy in ("limit5","noload"):
        tol=.05 if policy=="limit5"else 0.
        # Local predicted costs only. Full execution remains separately scored.
        threshold=pred[0,5:]+tol*abs(pred[0,5:])
        ok&=(pred[:,5:]<=threshold+1.e-7).all(1)
        ok&=(pred[:,2]<=pred[0,2]+1.e-7)&(pred[:,4]<=pred[0,4]+1.e-7)
        if policy=="noload":
            ok&=(pred[:,0]<pred[0,0]-1.e-7)&(pred[:,1]<=pred[0,1]+1.e-7)
    if policy=="calibrated":ok&=utility+gate<utility[0]
    if policy=="benefit":ok&=utility+.012<utility[0]
    ok[0]=True
    return int(np.argmin(np.where(ok,utility,np.inf)))

def export_law(net):
    return {k:t.detach().cpu().numpy().copy()for k,t in net.state_dict().items()}

class LawCPU:
    def __init__(self,kind,w):
        self.h=np.zeros(112,dtype="f")
        self.name=kind
        self.w=w
    def linear(self,x,k):return x@self.w[k+".weight"].T+self.w[k+".bias"]
    def advance(self,x,tare):
        if self.name.startswith("raw"):
            x=x.copy();x[NREAD:127]=0.
        a=swish(self.linear(np.r_[x,tare*.25].clip(-10.,10.).astype("f"),"enc.0"))
        fx=self.w["history.weight_ih_l0"]@a+self.w["history.bias_ih_l0"]
        fh=self.w["history.weight_hh_l0"]@self.h+self.w["history.bias_hh_l0"]
        r=sigmoid(fx[:112]+fh[:112]);g=sigmoid(fx[112:224]+fh[112:224])
        self.h=g*self.h+(1.-g)*np.tanh(fx[224:]+r*fh[224:])
    def query(self,x,tare,ctx,physical):
        z=ctx.astype("f")
        if self.name.startswith("raw"):z[:9]=0.
        h=self.linear(np.r_[self.h,z],"key.0")
        h=(h-h.mean())/np.sqrt(h.var()+1.e-5)
        key=swish(h*self.w["key.1.weight"]+self.w["key.1.bias"])
        current=tare.astype("f")+.5*x[12:18].astype("f")
        tau=current*self.w["kt"]
        f=z[12::4]*2.
        base=np.r_[0.,0.,f.max(),f.mean(),0.,abs(current),abs(tau),abs(current),abs(tau)].astype("f")
        if self.name in FEATURED:
            t=physical.astype("f")
            a=np.column_stack([self.w["action"],((t-base)/self.w["scale"]).clip(-8.,8.),
                              ((t-t[:1])/self.w["sd"]).clip(-8.,8.)])
        else:
            a=np.column_stack((self.w["action"],np.zeros((M_N,2*DIM_F),dtype="f")))
        p=self.linear(swish(self.linear(a,"response.0")),"response.2")
        delta=self.linear(swish(self.linear(key+p,"dec.0")),"dec.2")
        if self.name in ("rollout","rollout_joint"):return t+delta*self.w["scale"]
        return base+2.*delta*self.w["scale"]

def ridge_predict(x,prev,tare,ctx,physical,W):
    z=np.r_[1.,tare,x,prev,ctx,physical[0],physical[1]-physical[2],physical[5]-physical[0]]
    return physical+(z@W).reshape(M_N,DIM_F)

def forecast_method(name):
    return "rollout_joint"if name in ("limit5","noload","calibrated","benefit")else name

class Stream:
    def __init__(self,tr,z,j,policy,models,gate=0.,pool=None,workers=1):
        self.w=tr["ref"];self.g=tr["geo"]
        self.policy=policy;self.kind=forecast_method(policy)
        self.net=LawCPU(self.kind,models[self.kind])if self.kind in LEARNED else None
        self.ridge=models["ridge"]if self.kind=="ridge"else None
        self.e=Observer(tr,z,j)
        self.sensor=DirectNet("observer_pair",models["sensor"])
        self.bank=Bank(self.e,self.w,workers)if self.kind in (*FEATURED,"physical","ridge")else None
        self.tare=self.w["amp0"];self.history=[]
        self.last=self.w["last"];self.action=0;self.integral=0.
        self.gate=gate;self.pool=pool;self.previous=None
    def step(self,k,y,disable=False):
        r,z,v=features_frame(self.sensor,self.e,self.g,k,y,self.last,self.integral)
        f,p=static_force(self.g,(self.e.filter.weight,self.e.filter.data),self.e.m,y)
        self.last,self.integral,limited=next_forces(self.w,k,p,f,self.integral,self.last,self.action)
        self.history.append([p[2],v,z[0]])
        x=np.r_[r["x"],z[:2]/2.,z[2:8]/.08,z[8:]/3.5,self.integral,(self.last-self.w["start"])/.05,MENU[self.action]]
        if self.net is not None:self.net.advance(x,self.tare)
        predicted=None;candidate=0
        if k in FORK_TICKS:
            if self.kind=="boost":
                candidate=5
            elif self.kind=="rule":
                # Always boost the tangential servo. Use the estimated signed normal error only.
                e=z[0]-self.w["request"][50*k,3]
                candidate=5+(1 if e>.08 else 2 if e<-.08 else 0)
            elif self.kind!="fixed":
                params,ctx=surface_context(self.history,k,self.w,p)
                table=self.bank.branch(k,self.last,self.integral,params,self.pool)if self.bank else None
                if self.net is not None:predicted=self.net.query(x,self.tare,ctx,table)
                elif self.ridge is not None:predicted=ridge_predict(x,self.previous,self.tare,ctx,table,self.ridge)
                else:predicted=table
                if not np.isfinite(predicted).all():raise ValueError("invalid prediction")
                cap=self.w["request"][(k+1)*50:(k+5)*50,3].max()
                candidate=select_act(predicted,cap,self.policy,self.gate)
            self.action=0 if disable else candidate
        elif k==FORK_TICKS[-1]+F_DEPTH:self.action=0
        self.previous=x
        return self.last,limited,z[0],candidate,predicted

def full_policy(tr,z,j,policy,weights,gate=0.,pool=None,workers=1,disable=False):
    s=Stream(tr,z,j,policy,weights,gate,pool,workers)
    sim=tr["sim"];sim.restore(tr["initial"])
    hist=[];f=[];flags=[];choice=[];u=[];forecast=[]
    for k in range(LC):
        x=sim.x[OBS]+tr["noise"][k]
        cmd,flag,a,c,pred=s.step(k,x,disable)
        if pred is not None:forecast.append(pred)
        hist.append(sim.step(cmd,tr["real"][50*k:50*(k+1)]))
        f.append(a);flags.append(flag);u.append(cmd);choice.append(c)
    return (np.vstack(hist),np.array(f),np.array(flags),np.array(choice),np.stack(u)),np.array(forecast)
