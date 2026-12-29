"""Finite-horizon disturbance propagation on the very same nominal contact history.
The open reference tape and the paired perturbations are diagnostic data, not deployment inputs.
"""
from mx_dxphasecal import *
from scipy.linalg import solve_triangular
R_FILES=PC_FILES+("mx_dxphasecal.py","dx_response.py",DIR/"dxphasecal/summary/done.json")
R_NAMES=("truth","static","local","neural","mixed","reverse","fixed20","low_error")
FIRST_R=20
COUNT_R=26
DOSE_R=.015
KI_R=(.16,.28,.46)
STATE_R=("gain_rms","gain_worst","point_noise","mean_bias","open_impulse","mean_impulse","direct_error")

def conv_filter(T,alpha):
    i=np.arange(T)
    lag=i[:,None]-i
    return np.where(lag>=0,alpha*(1.-alpha)**np.maximum(0,lag),0.)

def transmitted(signal,force,gain):
    # I[t+1]=.992 I[t]+gain*(sensor[t]+noise[t]).
    T=len(force)
    lag=np.arange(T)[:,None]-np.arange(T)
    L=np.where(lag>0,gain*.992**np.maximum(0,lag-1),0.)
    op=np.eye(T)-L@signal
    assert abs(np.triu(op,1)).max()<1.e-9
    M=solve_triangular(op,L,lower=True,unit_diagonal=True)
    response=force@M
    return M,response

class TapeExperiment:
    def __init__(self,seed,i,weights):
        tr,z,j=phase_trial(seed,i,False)
        self.tr=tr;self.r=tr["ref"];self.o=tr["sim"]
        self.p=Delayed(tr,z,j,"static",None,BASE_GAINS)
        self.model=SplitObserver(permitted(tr),z,j)
        self.net=CachedReadout("gate_features",weights)
        self.tape=[];self.cross=np.zeros(2)
        o=self.o;o.restore(tr["initial"])
        for k in range(FIRST_R):
            y=o.x[OBS]+tr["noise"][k]
            self.read(k,y,self.p.last)
            u,_,_=self.p.act(k,y)
            self.tape.append(u)
            o.step(u,tr["real"][k*50:k*50+50])
        self.snap=(o.state(),self.model.filter.state(),self.model.prev.copy(),self.model.old.copy(),
                   self.net.at,self.cross.copy())
        actual=[]
        for k in range(FIRST_R,FIRST_R+COUNT_R):
            y=o.x[OBS]+tr["noise"][k]
            u,_,_=self.p.act(k,y);self.tape.append(u)
            actual.append(o.step(u,tr["real"][k*50:k*50+50])[:,50])
        self.recorded=np.stack(actual)
        self.tape=np.stack(self.tape)
        self.base,self.mean,w,valid=self.replay(np.zeros(COUNT_R))
        assert abs(self.mean-self.recorded.mean(1)).max()<1.e-11
        assert abs(self.base[:,0]-self.recorded[:,0]).max()<1.e-11
        assert abs(w).max()==0.
    def reset(self):
        a,b,c,d,t,e=self.snap
        self.o.restore(a);self.model.filter.restore(b)
        self.model.prev=c.copy();self.model.old=d.copy()
        self.net.at=t;self.cross=e.copy()

    def read(self,k,y,last):
        p=self.p
        f,_=static_force(p.g,p.pair,p.mass,y)
        v=self.model.read(k,y,last,0.)
        direct=self.net.forward(make_observation(v,self.r,y))[0]
        local=float(v["aux"][23]);net=float(direct[0])
        goal=self.r["request"][50*k,3]
        self.cross=.80*self.cross+.20*np.array((net-local,net-goal))
        physical=force_label(self.tr["geo"],self.o.x,self.tr["real"][50*k])
        return np.array((physical,f,local,net,local+self.cross[0],net-self.cross[0],
                        .8*local+.2*net,goal+self.cross[1]))

    def replay(self,edits,feedback=None,noise=None,gain=.46):
        self.reset()
        u=self.tape[FIRST_R-1]
        source=[];pressure=[];actual=[]
        shift=0.;limits=0
        for t in range(COUNT_R):
            k=t+FIRST_R
            y=self.o.x[OBS]+self.tr["noise"][k]
            force=self.read(k,y,u)
            value=shift+edits[t]
            u,lim=clip_command(self.tape[k]+self.r["axis"][k]*value,u,self.r["q"])
            before=self.o.step(u,self.tr["real"][50*k:50*k+50])
            assert abs(before[0,50]-force[0])<1.e-8
            actual.append(value);pressure.append(before[:,50].mean());source.append(force);limits+=int(lim)
            if feedback is not None:
                step=.992*shift+gain*(force[feedback]-self.base[t,feedback]+noise[t])
                limits+=int(abs(step)>.25)
                shift=float(np.clip(step,-.25,.25))
        return np.stack(source),np.array(pressure),np.array(actual),limits

def response_experiment(seed,i,w,validate=True):
    sys=TapeExperiment(seed,i,w)
    matrix=np.zeros((len(R_NAMES),COUNT_R,COUNT_R))
    real=np.zeros((COUNT_R,COUNT_R));count=0
    for j,pulse in enumerate(np.eye(COUNT_R)*DOSE_R):
        a,v,_,q=sys.replay(pulse)
        b,u,_,k=sys.replay(-pulse)
        matrix[:,:,j]=((a-b)/(2.*DOSE_R)).T
        real[:,j]=(v-u)/(2.*DOSE_R)
        count+=q+k
    assert abs(np.triu(matrix)).max()<1.e-8
    assert abs(np.triu(real,1)).max()<1.e-8
    identity=matrix[2]+conv_filter(COUNT_R,.20)@(matrix[3]-matrix[2])
    residual=float(abs(identity-matrix[4]).max())
    assert residual<1.e-8
    fields=[];pilot=[]
    rng=np.random.default_rng([seed,i,11723])
    note=rng.normal(0.,.003,COUNT_R)
    for k,D in enumerate(matrix):
        scores=[]
        for ki in KI_R:
            action,G=transmitted(D,real,ki)
            sq=np.linalg.norm(G)/np.sqrt(COUNT_R)
            p=np.linalg.svd(G,compute_uv=False)[0]
            endpoint=np.linalg.norm(matrix[0]@action)/np.sqrt(COUNT_R)
            repeated=rms(G@np.ones(COUNT_R))
            scores.append([sq,p,endpoint,repeated,np.linalg.norm(D)/np.sqrt(COUNT_R),
                           np.linalg.norm(real)/np.sqrt(COUNT_R),rms(sys.base[:,k]-sys.base[:,0])])
            if validate and ki==.46 and k in (0,2,3,4):
                a,v,cmd,m=sys.replay(np.zeros(COUNT_R),k,note,ki)
                discrepancy=(v-sys.mean)-(G@note)
                pilot.append([k,rms(discrepancy),rms(v-sys.mean),rms(cmd-action@note),m])
        fields.append(scores)
    plant.robot.cache_clear()
    return np.array(fields),np.array(pilot),residual,count
