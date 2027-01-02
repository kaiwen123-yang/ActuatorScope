"""Motor, compliant shaft and link balance from the same causal context.
The only I/O available to parameter estimation is the original TL feature interface.
"""
from tl_observer import Observer,unpack,apply_balance,LENGTH,TASKS,STEPS,torch,nn,np
from mx_trdata import chunks,name,DIR,verify,plant
from mx_tlfit import seed
KINDS=("coupled","aux","shaft","rotor","junction","exact","uncross","direct","clean")
DRAG=np.array([.052,.085,.074,.020,.020,.009])
def physics(device):
    return [torch.as_tensor(a,device=device,dtype=torch.float32)for a in
            (plant.K,plant.D,plant.KT,plant.BA,plant.JROT,DRAG)]
def anchor(x,prior,constants):
    K,D,KT,B,J,drag=constants
    w=prior[...,:6];prior_tau=prior[...,6:12]
    return torch.cat([prior_tau/K,w*0.,prior[...,16:22],drag*torch.tanh(w/.065),w*0.,
                      x[...,20:26],D.expand_as(w),x[...,26:32]],-1)
def dataset(s,max_chunks=None):
    buf={};parts=chunks(s)[:max_chunks]
    for j,(r,i)in enumerate(parts):
        with np.load(verify(DIR/"trdata"/name(r,i))/"internal.npz")as f:
            for k in f.files:
                a=f[k]
                if not j:buf[k]=np.empty((len(parts)*len(a),*a.shape[1:]),dtype=a.dtype)
                buf[k][j*len(a):(j+1)*len(a)]=a
    return {k:torch.from_numpy(z)for k,z in buf.items()}
def scales(d,normal=False):
    tables=[]
    constants=physics("cpu")
    floor=torch.tensor([.001]*6+[.001]*6+[.01]*4+[.04]*6)
    floor_i=torch.tensor([5.e-6]*6+[.0002]*6+[.015]*6+[.001]*6+[.01]*6+[.002]*6+[.02]*6+[.00005]*6)
    def floor_for(k):
        if k in ("direct","res"):return floor
        if k=="rate":return torch.cat((floor[:16],torch.full((6,),.0001),torch.full((6,),.005)))
        if k=="inner":return floor_i
        return torch.tensor(1.e-6)
    for j,n in enumerate(LENGTH):
        sums={}
        def update(k,z):
            a=z.reshape(-1,z.shape[-1]).double()
            if k not in sums:sums[k]=[0.,0.,0]
            sums[k][0]+=a.sum(0);sums[k][1]+=(a*a).sum(0);sums[k][2]+=len(a)
        for l in range(0,len(d["x"]),32):
            stop=1 if normal else 2
            x,p,g,y,m=[d[k][l:l+32,j,:stop,:,:,:n].flatten(0,3)for k in ("x","prior","physics","y","inner")]
            f,init,cmd=unpack(x,p,g)
            update("h",f);update("cmd",cmd);update("direct",y);update("res",y-init)
            z=torch.cat([y[...,:16],x[...,14:26]],-1)
            update("rate",z[:,1:]-z[:,:-1]);update("inner",m-anchor(x,init,constants))
        row={}
        for k,(a,b,n)in sums.items():
            row[k+"0"]=(a/n).float()
            std=(b/n-(a/n)**2).clamp_min(0.).sqrt().float()
            row[k+"1"]=torch.maximum(std,floor_for(k))
        tables.append(row)
    return {k:torch.stack([row[k]for row in tables]) for k in tables[0]}
def equations(u,w,constants):
    K,D,KT,B,J,drag=constants
    deformation,slip,acc,friction,mem,current,damp,reference=u.split(6,-1)
    shaft=K*deformation+damp*slip
    motor=KT*current-B*(w+slip)-J*acc-friction
    return shaft,motor
def reconcile(u,w,tau,sd,constants):
    K,D,KT,B,J,drag=constants
    s,m=equations(u,w,constants)
    d=u[...,36:42]
    # Diagonal normalization is fit only. Solve 2 by 2 per joint. Slippage enters both equations.
    ve,vv,va=sd[...,:18].square().split(6,-1)
    a=K.square()*ve+d.square()*vv
    b=-d*B*vv
    c=B.square()*vv+J.square()*va
    det=(a*c-b*b).clamp_min(1.e-30)
    q0=(c*(tau-s)-b*(tau-m))/det
    q1=(a*(tau-m)-b*(tau-s))/det
    delta=torch.cat([ve*K*q0,vv*(d*q0-B*q1),-va*J*q1],-1)
    return torch.cat([u[...,:18]+delta,u[...,18:]],-1)
class Mechanism(Observer):
    def __init__(self,k,s):
        super().__init__("coupled",s)
        assert k in KINDS
        self.mode=k
        self.internal=nn.Sequential(nn.Linear(288,160),nn.SiLU(),nn.Linear(160,66))
        for key,a in zip(("K","D","KT","B","J","fr"),physics("cpu")):self.register_buffer(key,a)
    @property
    def parameters_si(self):return self.K,self.D,self.KT,self.B,self.J,self.fr
    def forward(self,x,p,g,k,h0=None):
        h,base,cmd=unpack(x,p,g)
        def standard(v,label):
            return ((v-getattr(self,"n_"+label+"0")[k,None])/getattr(self,"n_"+label+"1")[k,None]).clamp(-12.,12.)
        obs=self.net(standard(h,"h"))
        v,hn=self.memory(obs,h0)
        layer=torch.cat([obs,v],-1)
        raw=self.output(layer)
        attr="direct"if self.mode=="direct"else"res"
        z=raw[...,:22]*getattr(self,"n_"+attr+"1")[k,None]+getattr(self,"n_"+attr+"0")[k,None]
        if self.mode!="direct":z=z+base
        inner=self.internal(layer)
        s=self.n_inner1[k,None]
        m=anchor(x,base,self.parameters_si)+self.n_inner0[k,None]+inner[...,:48]*s
        # Damping and memory respect the simulation prior. No physical parameter labels enter here.
        m=torch.cat((m[...,:24],m[...,24:30].clamp(-1.,1.),m[...,30:36],
            torch.maximum(.70*self.D,torch.minimum(1.30*self.D,m[...,36:42])),m[...,42:]),-1)
        tau=z[...,6:12]
        shaft,rotor=equations(m,z[...,:6],self.parameters_si)
        if self.mode=="shaft":tau=shaft
        elif self.mode=="rotor":tau=rotor
        elif self.mode in ("junction","exact","uncross","clean"):
            weight=inner[...,48:].reshape(*z.shape[:-1],3,6).softmax(-2)
            tau=(weight*torch.stack((tau,shaft,rotor),-2)).sum(-2)
        if self.mode!="direct":
            z=torch.cat([z[...,:6],tau,z[...,12:]],-1)
            gain=raw[...,22:].sigmoid()
            if self.mode=="exact":gain=torch.cat([gain[...,:1],torch.ones_like(gain[...,1:])],-1)
            z=apply_balance(x,g,z,gain)
        agreement=self.mode in ("junction","exact","uncross","clean")
        if agreement:m=reconcile(m,z[...,:6],z[...,6:12],s,self.parameters_si)
        change=self.rate(torch.cat([layer,standard(z-base,"res"),standard(cmd,"cmd")],-1))
        y=torch.cat((z[...,:16],x[...,14:26]),-1)+change*self.n_rate1[k,None]+self.n_rate0[k,None]
        return z,y,hn,self.sign(layer).squeeze(-1),m
    def objective(self,x,p,g,y,hidden,k):
        z,q,_,logit,u=self(x,p,g,k)
        C=torch.cat((y[...,:16],x[...,14:26]),-1)
        mask=self.mask_time[k]
        cur=(z-y)/self.n_res1[k,None];pred=(q[:,:-1]-C[:,1:])/self.n_rate1[k,None]
        def smooth(a,weight):
            e=(a.square()+.015).sqrt()
            return ((e.mean(-1)+.32*e[...,15]+.18*e[...,12:15].mean(-1))*weight).sum()/weight.sum()
        base=smooth(cur,mask);ahead=smooth(pred,mask[:,1:])
        def cross(e):
            v=e.reshape(-1,2,2,*e.shape[-2:]);d=v[:,1]-v[:,0]
            return d[:,1]-d[:,0]
        paired=smooth(cross(cur),mask[::4])+.45*smooth(cross(pred),mask[::4,1:])
        delta=(u-hidden)/self.n_inner1[k,None]
        inner=(((delta.square()+.01).sqrt().mean(-1))*mask).sum()/mask.sum()
        a=logit.reshape(-1,2,2,76)
        value=.5*(nn.functional.softplus(a[:,0])+nn.functional.softplus(-a[:,1]))
        w=mask[::4,None].float()
        info=(value*w).sum()/w.sum()/2.
        loss=base+.45*ahead+.050*info
        if self.mode!="uncross":loss=loss+.12*paired
        if self.mode not in ("coupled","direct"):loss=loss+.35*inner
        return loss,torch.stack([loss,base,ahead,paired,inner,info]).detach()
def test_projection():
    rng=np.random.default_rng(90018)
    t=lambda *s:torch.from_numpy(rng.normal(size=s))
    q=t(700,48)
    K,D,KT,B,J,F=[x.double()for x in physics("cpu")]
    q[:,36:42]=D*(1.+.30*t(700,6).tanh())
    w=t(700,6);tau=t(700,6);s=torch.exp(t(700,48).clamp(-2.,2.))
    s[:,:6]*=.0002;s[:,6:12]*=.01
    v=(K,D,KT,B,J,F)
    new=reconcile(q,w,tau,s,v)
    a,b=equations(new,w,v)
    gap=max(float(abs(a-tau).max()),float(abs(b-tau).max()))
    assert gap<1.e-9
    # Normalized correction is orthogonal to the null direction of the two balances.
    direction=torch.cat([-q[:,36:42]/K,torch.ones_like(w),(-B/J).expand_as(w)],-1)
    d=(new[:,:18]-q[:,:18])*direction/s[:,:18].square()
    defect=(d.reshape(-1,3,6).sum(1).abs()/d.abs().reshape(-1,3,6).sum(1).clamp_min(1.e-9)).max()
    assert defect<1.e-8
    return dict(axis_samples=tau.numel(),gap=gap,normal=float(defect))
if __name__=="__main__":print(test_projection())
