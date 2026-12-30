"""Identical physical features and temporal context, different state equations.
A common causal information-weighted statistic is provided even to the unstructured GRU.
"""
from dx_octfit import (FactorNet, H_D, nn, torch, np, memory_kernel, cat, flatten_data,
                       NREAD,NFILT,N_SPLIT,OF_FILES, array_oct, tens, setup, OCT_BATCH, OCT_STEPS)
from dx_duocpu import Predictor,swish,sigmoid
from mx_flow import DIR,verify
from dx_duet import save

J_SEEDS=(42101,42102,42103)
J_KINDS=("gru","plug","fuse","gru_fx","fuse_fx")
J_HISTORY=.32
J_WIDTH=NREAD+NFILT+12+N_SPLIT+31+14+1+14
J_FILES=tuple(dict.fromkeys(OF_FILES+("jx_state.py","mx_dxoctfit.py",DIR/"dxoctfit/summary/done.json")))

def id_j(kind,seed):return kind+"_"+str(seed)
def fixed_moments(split,aux,weights):
    # Diagonal evidence is a score, not a posterior covariance.
    e=1.-torch.exp(-4.*split[...,:7].clamp(0.,5.))
    m=torch.matmul(weights,e)
    n=torch.matmul(weights,e*aux[...,24:31].clamp(-3.,3.))
    return n/(.03+m),m

class JointState(FactorNet):
    def __init__(self,version):
        assert version in J_KINDS
        super().__init__("feature_pair")
        self.version=version
        self.family=version.split("_")[0]
        self.encoder=nn.Sequential(nn.Linear(J_WIDTH,H_D),nn.SiLU())
        self.readout=nn.Sequential(nn.Linear(H_D,H_D),nn.SiLU(),nn.Linear(H_D,29))
        self.register_buffer("hist",torch.tensor(memory_kernel(alpha=J_HISTORY),dtype=torch.float32))
    def observe(self,d,h0=None):
        assert h0 is None
        aux=d["aux"];n=aux.shape[1]
        hist,info=fixed_moments(d["split"],aux,self.hist[:n,:n])
        obs=cat(d["x"]*self.mask,.25*d["tare"],.25*d["signal"],d["split"],
                  aux.clamp(-6.,6.),d["prior"],.5*d["static"],hist,info)
        h,hn=self.memory(self.encoder(obs))
        raw=self.readout(h)
        prior=2.65*torch.tanh(raw[...,14:21]/2.65)
        mix=torch.sigmoid(raw[...,22:29])
        # The equal-information baseline can freely gate its seven latent coordinates.
        theta=prior*(.5+mix) if self.family!="fuse"else prior+mix*info*(hist-prior)
        gate=torch.sigmoid(raw[...,21:22])
        if self.family=="gru":
            anchor=cat(d["prior"][...,:1]+gate*(d["static"]-d["prior"][...,:1]),d["prior"][...,1:])
        else:
            shift=(aux[...,2:16].reshape(*theta.shape[:-1],2,7)*theta.unsqueeze(-2)).sum(-1)
            force=(aux[...,:2]-shift).clamp(0.,9.)
            static=(d["static"]+(aux[...,16:22]*theta[...,1:]).sum(-1,keepdim=True)).clamp(0.,9.)
            end=force[...,1:]+gate*(static-force[...,1:])
            anchor=cat(end,force.mean(-1,keepdim=True),d["prior"][...,2:])
        return anchor+2.*self.sx*raw[...,:14],theta,h,hn
    def loss_j(self,inputs,labels):
        # Single forward pass. Identical loss terms, scale and supervision within each comparison.
        d=flatten_data(inputs);t=flatten_data(labels)
        x,theta,y,_=self(d)
        e=x-t["state"];p=y-t["response"]
        a=p[:,:,2:]-p[:,:,1:2]
        def rho(q):return torch.sqrt(1.+q.square())-1.
        v=(rho(e/self.sx)*self.wx).mean()+.18*rho(theta-t["theta"]).mean()
        v+=.45*(rho(p/self.sr)*self.wr).mean()+.22*(rho(a/self.se)*self.wr).mean()
        def contrasts(z):
            n=z.shape[-1]
            return (self.diffs@z.reshape(-1,8,63*n)).reshape(-1,16,63,n)
        v+=.15*rho(contrasts(e/self.unit)).mean()+.10*rho(contrasts(a[...,0]/.045)).mean()
        if self.version.endswith("_fx"):
            delta=contrasts(e[...,:1])[:,:,16:51]
            v+=.08*rho(delta[:,8:12]/.048).mean()+.14*rho(delta[:,12:]/.026).mean()
            # Encourage finite effect fidelity on actuator load, not just motion.
            v+=.10*rho(contrasts((a[...,4:16]/self.se[4:16]).flatten(2))[:,0:8]).mean()
        return v

def to_array(model):
    return {n:t.detach().cpu().numpy()for n,t in model.state_dict().items()
           if n not in ("hist","kernel","unit","diffs","wr","wx")}

class StateStep(Predictor):
    """Fast state-only path. Candidate offers are not evaluated while observing a packet."""
    def __init__(self,key,weights):
        super().__init__(key,{key:weights})
        self.family=key.split("_")[0]
        self.den=np.zeros(7,dtype="f");self.num=np.zeros(7,dtype="f")
    def read(self,d):
        aux=d["aux"].astype("f");split=d["split"].astype("f")
        s=d["static"].astype("f");p=d["prior"].astype("f")
        a=1.-np.exp(-4.*np.clip(split[:7],0.,5.))
        self.den=(1-J_HISTORY)*self.den+J_HISTORY*a
        self.num=(1-J_HISTORY)*self.num+J_HISTORY*a*aux[24:31].clip(-3.,3.)
        context=self.num/(.03+self.den)
        obs=np.concatenate((d["x"]*self.w["mask"],.25*d["tare"],.25*d["signal"],split,
                      aux.clip(-6.,6.),p,.5*s,context,self.den)).astype("f")
        feature=swish(self.layer("encoder.0",obs))
        w=self.w
        x=w["memory.weight_ih_l0"]@feature+w["memory.bias_ih_l0"]
        h=w["memory.weight_hh_l0"]@self.h+w["memory.bias_hh_l0"]
        r=sigmoid(x[:112]+h[:112]);z=sigmoid(x[112:224]+h[112:224])
        self.h=z*self.h+(1.-z)*np.tanh(x[224:]+r*h[224:])
        raw=self.layer("readout.2",swish(self.layer("readout.0",self.h)))
        a=2.65*np.tanh(raw[14:21]/2.65)
        mix=sigmoid(raw[22:29])
        theta=a*(.5+mix)if self.family!="fuse"else a+mix*self.den*(context-a)
        gate=sigmoid(raw[21:22])
        anchor=p.copy()
        if self.family=="gru":anchor[0]=(p[:1]+gate*(s-p[:1]))[0]
        else:
            f=(aux[:2]-aux[2:16].reshape(2,7)@theta).clip(0.,9.)
            static=(s+aux[16:22]@theta[1:]).clip(0.,9.)
            anchor[0]=f[1]+gate[0]*(static[0]-f[1])
            anchor[1]=f.mean()
        return anchor+2.*w["sx"]*raw[:14],theta

@torch.no_grad()
def check_state(net,packet):
    net.cpu().eval()
    d=flatten_data(tens(packet,"cpu"))
    full=net(d)
    for t in (1,9,33,49):
        v=net({k:x[:,:t]for k,x in d.items()})
        for i in range(3):torch.testing.assert_close(v[i],full[i][:,:t],atol=2.e-5,rtol=0.)
    alternate=net(dict(d,act=-d["act"],forecast=d["forecast"].flip(2)))
    for i in (0,1,3):torch.testing.assert_close(full[i],alternate[i],atol=0.,rtol=0.)
    w=to_array(net);worst=0.
    for i in range(len(d["x"])):
        s=StateStep(net.version,w)
        for t in range(63):
            u=s.read({k:v[i,t].numpy()for k,v in d.items()})
            worst=max(worst,*(float(abs(u[j]-full[j][i,t].numpy()).max())for j in (0,1)))
    assert worst<1.e-4,worst
    return worst,w
