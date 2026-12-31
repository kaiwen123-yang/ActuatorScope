"""A causal observer. Current-state estimates exclude the current command.
Its committed-interval forecast may use this command, but no subsequent command or sensor message."""
from mx_wopackets import S,request,data,labels,chunks,DIR,verify,np
from kv_learn import stats,standard,torch,nn,tensors
from zt_model import block,put
KINDS=("joint","direct","nocommand","noaction","nocross","instant")
SEEDS=(65001,65002,65003)
F=S+("wo_filter.py","zt_model.py","jx_state.py",DIR/"wopackets/summary/done.json",
     DIR.parents[1]/"work/experiments/r39/wo_time.md")
def sources(k):return (DIR/"wopackets"/k/"done.json",)+tuple(DIR/"kvworld"/t/"done.json"for t in chunks(k))
def features(d):
    obs=d["obs"];h=d["hidden"];u=d["cmd"];T=u.shape[-2]
    assert T==64 and obs.shape[-1]==66 and h.shape[-1]==112
    prev=lambda x:np.concatenate((x[...,:1,:],x[...,:-1,:]),-2)
    offset=prev(u)-u[...,:1,:];step=u-prev(u);lag=prev(step)
    a=obs[...,6:].reshape(*obs.shape[:-1],6,10)
    clock=np.broadcast_to(request(),(*obs.shape[:-1],2))
    joint=np.concatenate((a,np.stack((offset,lag,prev(lag)),-1)),-1)
    info=np.concatenate((obs[...,:6],h,clock),-1)
    before=np.concatenate((obs[...,:1],a[...,2],a[...,3]),-1)
    future=np.concatenate((obs[...,:1],a[...,0],a[...,3]),-1)
    return dict(axis=joint,summary=info,tick=step[...,None],base=np.concatenate((before,future),-1))
def scales(x,y):
    s={}
    for k in ("axis","summary","tick"):s[k+"0"],s[k+"1"]=stats(x[k])
    s["unit"]=np.sqrt(np.mean((x["base"]-y)**2,axis=(0,1,2,3),dtype=float)).clip(1.e-5).astype("f")
    return s
def design(x,s):return (*[standard(x[k],s[k+"0"],s[k+"1"])for k in ("axis","summary","tick")],x["base"])
def pack(v):
    # Per-axis predictions of common force and local velocity/current and shaft torque.
    z=v.reshape(*v.shape[:-1],3,3).transpose(-2,-3)
    return torch.cat((z[...,0].mean(-1,keepdim=True),z[...,1],z[...,2]),-1)
class Filter(nn.Module):
    def __init__(self,kind,s):
        super().__init__();self.kind=kind
        put(self,"unit",s["unit"])
        self.axis=block(13,48,24)
        self.summary=block(120+24,88,64)
        self.hist=nn.GRU(64,64,batch_first=True)
        self.current=block(24+64,64,9)
        self.response=block(24+64+1,64,9)
        put(self,"allowed",np.tril(np.ones((64,64))))
    def core(self,j,a,u,h=None):
        if self.kind=="nocommand":
            j=torch.cat((j[...,:10],j[...,10:]*0.),-1);u=u*0.
        p=self.axis(j)
        v=self.summary(torch.cat((a,p.mean(-2)),-1))
        if self.kind!="instant":v,h=self.hist(v,h)
        local=torch.cat((p,v[:,:,None].expand(-1,-1,6,-1)),-1)
        q=self.current(local);b=self.response(torch.cat((local,u),-1))
        V,D,z=torch.cat((pack(q),pack(b)),-1).unbind(-2)
        g=z.sigmoid()*.94
        if self.kind in ("direct","instant"):g=g*0.
        return V,D,g,h
    def forward(self,j,a,u,base):
        T=a.shape[-2];n=base.shape[:-2]
        V,D,g,_=self.core(j.reshape(-1,T,6,13),a.reshape(-1,T,120),u.reshape(-1,T,6,1))
        b=(1.-g)*V+g*D
        if self.kind in ("direct","instant"):z=b
        else:
            l=g.clamp_min(1.e-15).log().cumsum(1).transpose(1,2)
            coeff=(l[:,:,:,None]-l[:,:,None,:]).clamp(-90.,0.).exp()*self.allowed[:T,:T]
            z=(coeff@b.transpose(1,2)[...,None]).squeeze(-1).transpose(1,2)
        return base+z.reshape(*n,T,26)*self.unit
    def step(self,j,a,u,base,state=None):
        h,prior=(None,0.)if state is None else state
        V,D,g,h=self.core(j,a,u,h)
        z=(1.-g)*V+g*(D+prior)
        return base+z*self.unit,(h,z)
    def loss(self,j,a,u,base,y):
        e=(self(j,a,u,base)-y)/self.unit
        rho=lambda t:(.04+t.square()).sqrt()-.2
        def measure(v):return rho(v).mean()+.27*rho(torch.stack((v[...,0],v[...,13]),-1)).mean()
        value=measure(e)
        diff=e[:,:,1:]-e[:,:,:1]
        if self.kind!="noaction":value+=.5*measure(diff[:,:,:,25:])
        if self.kind!="nocross":
            value+=.24*measure((e[:,1]-e[:,0])[:,:,20:])
            if self.kind!="noaction":value+=.20*measure((diff[:,1]-diff[:,0])[:,:,25:])
        return value
