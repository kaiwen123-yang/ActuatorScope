"""Causal force separation for the pad. The running scalar normal equation sees only admissible earlier packets."""
from tl_observer import Observer,unpack,apply_balance,torch,nn,np
from mx_trdata import name,chunks
from mx_flow import DIR,verify
from mx_tzdata import GROUP,COUNT,ROOT,tag
KINDS=("physical","coupled","direct","learned","hard","uncross","static")
def stiffness(r,i):
    rng=np.random.default_rng([r,i,86401])
    rng.uniform(.14,.52);rng.choice([350,450,600])
    return rng.uniform(570.,1220.)
def dataset(mix,limit=COUNT):
    assert limit%GROUP==0
    keys=("x","prior","physics","y")
    blocks=[]
    for r,i in chunks("fit"):
        if i>=limit:break
        assert r==ROOT
        with np.load(verify(DIR/"trdata"/name(r,i))/"internal.npz")as f:
            blocks.append({k:f[k][:,2]for k in keys})
    z={k:torch.from_numpy(np.concatenate([a[k]for a in blocks]))for k in keys}
    del blocks
    labels=np.array([stiffness(ROOT,i)for i in range(limit)])
    if mix:
        items=[]
        for i in range(0,limit,GROUP):
            with np.load(verify(DIR/"tzdata"/tag(i))/"pad.npz")as f:
                np.testing.assert_array_equal(f["k"],labels[i:i+GROUP])
                items.append({k:f[k]for k in keys})
        for k in keys:
            b=torch.from_numpy(np.concatenate([q.pop(k)for q in items]))
            z[k]=torch.stack((z[k],b),1)
    else:
        z={k:t[:,None]for k,t in z.items()}
    z["label"]=torch.tensor(labels*.001,dtype=torch.float32)
    assert z["x"].shape==(limit,1+int(mix),2,2,2,76,98)
    return z

class PadBelief(Observer):
    def __init__(self,k,scale):
        assert k in KINDS
        super().__init__("direct"if k=="direct"else "coupled",scale)
        self.kind=k
        self.material=nn.Sequential(nn.Linear(288,96),nn.SiLU(),nn.Linear(96,5))
    def forward(self,x,p,g,k,cache=None):
        h,base,cmd=unpack(x,p,g)
        def standard(v,n):
            return ((v-getattr(self,"n_"+n+"0")[k,None])/getattr(self,"n_"+n+"1")[k,None]).clamp(-12.,12.)
        obs=self.net(standard(h,"h"))
        v,hn=self.memory(obs,None if cache is None else cache[0])
        layer=torch.cat([obs,v],-1);raw=self.output(layer)
        kind="direct" if self.mode=="direct"else"res"
        z=raw[...,:22]*getattr(self,"n_"+kind+"1")[k,None]+getattr(self,"n_"+kind+"0")[k,None]
        if self.mode!="direct":z=apply_balance(x,g,z+base,raw[...,22:].sigmoid())
        a=self.material(layer)
        net=z[...,14]
        J=g[...,60:66]
        vz=(J*z[...,:6]).sum(-1)
        depth=-x[...,82]*1000.
        d=(depth+.35*a[...,0].tanh()).clamp(-.8,12.)
        # Only the first twelve samples have a no-extra-load guarantee in this simulated task.
        weight=(.1+.9*a[...,1].sigmoid())*(d>.15)*(net>0.)*(x[...,4]<11.5/76.)
        moments=torch.stack([weight*d*d,weight*d*(net+5.*vz)],-1).cumsum(1)
        if cache is not None:moments=moments+cache[1]
        analytic=((.20*.895+moments[...,1])/(.20+moments[...,0])).clamp(.45,1.40)
        estimate=.45+.95*a[...,2].sigmoid()
        gain=a[...,3].sigmoid()
        K=analytic*gain+estimate*(1.-gain)
        if self.kind in ("coupled","learned","direct"):K=estimate
        if self.kind=="static":K=analytic
        F=(d>0.).to(d.dtype)*torch.relu(K*d-5.*vz)
        mix=a[...,4].sigmoid()
        if self.kind in ("direct","coupled"):mix=mix*0.
        if self.kind=="hard":mix=mix*0.+1.
        output=F*mix+z[...,15]*(1.-mix)
        z=torch.cat([z[...,:15],output[...,None],z[...,16:]],-1)
        change=self.rate(torch.cat((layer,standard(z-base,"res"),standard(cmd,"cmd")),-1))
        pred=torch.cat((z[...,:16],x[...,14:26]),-1)+change*self.n_rate1[k,None]+self.n_rate0[k,None]
        return z,pred,(hn,moments[:,-1:]),self.sign(layer).squeeze(-1),K,analytic,mix
    def objective(self,x,p,g,y,target,k):
        z,q,_,logit,K,fit,mix=self(x,p,g,k)
        C=torch.cat((y[...,:16],x[...,14:26]),-1)
        current=(z-y)/self.n_res1[k,None];nextv=(q[:,:-1]-C[:,1:])/self.n_rate1[k,None]
        def loss(v):
            x=(v.square()+.015).sqrt()
            return x.mean()+.5*x[...,15].mean()+.22*x[...,14].mean()
        def cross(e):
            v=e.reshape(-1,2,2,*e.shape[-2:]);d=v[:,1]-v[:,0]
            return d[:,1]-d[:,0]
        a=loss(current);b=loss(nextv)
        action=loss(cross(current))+.45*loss(cross(nextv))
        c=logit.reshape(-1,2,2,76)
        prob=.5*(nn.functional.softplus(c[:,0])+nn.functional.softplus(-c[:,1])).mean()
        calibration=((K[:,5:]-target[:,None]).square()/.18**2+.01).sqrt().mean()
        total=a+.45*b+.05*prob+.20*calibration
        if self.kind!="uncross":total=total+.12*action
        return total,torch.stack([total,a,b,calibration,action,mix.mean()]).detach()
