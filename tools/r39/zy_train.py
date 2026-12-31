"""Fitting and streaming share the same observation encoder, metric and diagonal pose map."""
from zy_model import Feedback,torch,nn
from zw_data import mapping,features,target,stats_for,design,files,WF
from mx_zydata import YF,batches,N
from zy_observe import CLOCKS
from zs_read import dataset,DIR,verify
from kv_learn import setup,stats,standard,tensors,optimize,save
from mx_core import Geometry
import numpy as np
YFILES=YF+WF+("zw_model.py","zy_model.py","zy_train.py")
def sources(part):
    return files(part)+tuple(DIR/"zydata"/k/"done.json"for k in batches(part))
def causal(x,equal=False):
    a=features(x,not equal)
    # Temporal smoothing across coefficients would mix decisions measured at different times.
    # The reference interpolation already provides a continuous trajectory.
    f=a["L"].copy();n,g=f.shape[:2]
    geo=Geometry(x["q"][0,0,0])
    for i in range(n):
        for j in range(g):
            t=dict(scale=x["scale"][i,j],q=x["q"][i,j])
            f[i,j]=mapping(geo,t,x["response"][i,j,0],"equal"if equal else "state",5,width=1.)[0]
    a["L"]=f
    assert not f[:,:,:12].any()
    mask=np.arange(60)//6
    assert not f[...,mask[:,None]!=mask[None,:]].any()
    p=x["response"]@f[:,:,None]
    r=np.linalg.norm(p,axis=-1)
    a["y"]=p/np.maximum(r[...,None],1.e-9)
    a["row"]=np.stack([np.log1p(1.e5*r),r>1.e-9],-1).transpose(0,1,3,2,4).reshape(n,g,30,8)
    return a
def read(part,equal=False):
    x,y=dataset(part);f=causal(x,equal)
    obs=np.concatenate([np.load(verify(DIR/"zydata"/t)/"sensors.npz")["history"]for t in batches(part)])
    assert obs.shape==(len(f["L"]),2,2,34,220)
    return f,obs,target(y,f)
def specification(f,obs):
    s=stats_for(f);s["m0"],s["m1"]=stats(obs)
    return s
def encode(f,obs,s):
    return (*design(f,s),standard(obs,s["m0"],s["m1"]))
class Stream:
    def __init__(self,x,model):
        self.records=[];self.count=0;self.index=0
        a=causal({k:v[None,None]for k,v in x.items()if k in
                  ("aux","q","scale","response","ref","corrected","h","past","base")},model[0][0].mode=="equal")
        self.L=a["L"][0,0]
        for net,s in model:
            with torch.no_grad():
                v,g,u,h=net.initial_plan(*tensors(design(a,s),"cpu"))
            self.records.append([net,s,v[0,0],g[0,0],u[0],h[0][None].contiguous()])
    @torch.no_grad()
    def step(self,k,y):
        assert k==24+self.count and k<=CLOCKS[-1]
        if self.count==0:self.initial=y.copy()
        take=CLOCKS[self.index]==k
        self.count+=1
        values=[]
        for row in self.records:
            m,s,v,g,entry,h=row
            z=standard(self.initial if m.mode=="static"else y,s["m0"],s["m1"])
            c,state=m.track(m.sensors(torch.as_tensor(z)[None,None]),h)
            row[-1]=state
            if take:
                p=12+6*self.index;d=slice(p,p+6)
                u=m.update(c,v[d][None,None],g[:,d][None,None],entry)[0][0,0]
                values.append(u.numpy().astype(float))
        if not take:return None
        self.index+=1
        return self.L[d,d]@np.mean(values,0)
