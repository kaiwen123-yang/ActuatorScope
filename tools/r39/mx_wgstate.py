"""Early 15-packet state and physical parameter correction, with full vs restricted observations."""
from mx_wgstart import EARLY,inputs,GROUP,pack,batches,K
from mx_zkstate import Posterior,stats,standard,tensors,save,torch,nn,optimize,setup
from mx_flow import DIR,Task,dep,verify,result
from qx_stats import export
from pathlib import Path
import sys,os,numpy as np,json,time
KINDS=("joint","ports","flat","ten")
SEEDS=(63001,63002,63003)
SF=EARLY+("mx_wgstate.py",)
def key(k,j):return k+str(j)
def stages(k):return tuple(DIR/"wgstart"/u/"done.json"for u in batches(k))
def read(k,truth=False):
    fields="labels"if truth else "inputs"
    chunks=[dict(np.load(verify(DIR/"wgstart"/u)/(fields+".npz")))for u in batches(k)]
    return {v:np.concatenate([a[v]for a in chunks])[:,None]for v in chunks[0]}
def target(d,t):
    m=t["material"]
    surface=np.stack(((m[...,0]-d["nominal"])*1.e3,np.log(m[...,1]/900.),
                     (m[...,2]-10.)/6.,m[...,3],m[...,4]),-1)
    return np.concatenate((t["shift"],surface,t["true"]-d["anchor"],
                  (t["force"]-d["est"][...,K,0])[...,None]),-1)
class Early(Posterior):
    def forward(self,p,u,v):
        a,b=p.shape[:2];x=p.flatten(0,1);g=u.flatten(0,1);w=v.flatten(0,1)
        assert x.shape[1:]==(15,6,24)
        if self.key=="ports":
            # Keep measured angles, currents, sent commands and geometry, omit observer channels.
            x=torch.cat((x[...,:8],0*x[...,8:12],x[...,12:20],0*x[...,20:]),-1)
            g=torch.cat((g[...,:4],0*g[...,4:6],g[...,6:7],0*g[...,7:]),-1)
            w=torch.cat((w[:,:7],0*w[:,7:14],w[:,14:]),-1)
        if self.key=="ten":
            x=x[:,:10];g=g[:,:10];w=torch.cat((w[:,:7],0*w[:,7:14],w[:,14:]),-1)
        feat=self.global_read(torch.cat((x.flatten(-2),g),-1))
        z=self.memory(feat,self.start(w)[None].contiguous())[0]
        if self.key=="flat":
            t=self.all(torch.cat((z[:,-1],w),-1)).reshape(a,b,2,55)[...,:54]
        else:
            q=torch.cat([x,z[:,:,None].expand(-1,-1,6,-1)],-1).transpose(1,2)
            h=self.port(q.reshape(a*b*6,x.shape[1],-1))[1][0].reshape(a*b,6,32)
            f=self.part(torch.cat((h,z[:,None,-1].expand(-1,6,-1)),-1)).reshape(a*b,6,2,8).permute(0,2,3,1)
            shared=self.global_head(torch.cat((z[:,-1],w,h.mean(1)),-1)).reshape(a*b,2,7)
            t=torch.cat((f[:,:,0],shared[:,:,:5],f[:,:,1:].flatten(-2),shared[:,:,5:6]),-1).reshape(a,b,2,54)
        return t[:,:,0],.04+1.95*t[:,:,1].sigmoid()
def train(k,j,out):
    start=time.perf_counter();setup(j)
    d=read("fit");y=target(d,read("fit",True))
    x,s=inputs(d);m=Early(k);s["center"],s["unit"]=stats(y)
    loss=optimize(m,(*x,standard(y,s["center"],s["unit"])),2400,64,j)
    assert np.isfinite(loss).all()and loss[:,0].max()<100.
    with torch.no_grad():
        m.cpu().eval();q=tensors([t[:8]for t in x],"cpu")
        a=m(*q)[0];b=m(*(t[:1]for t in q))[0]
        gap=float(abs(a[:1]-b).max())
        assert gap<1.e-5
    torch.save(m.state_dict(),out/"net.pt")
    save(out/"spec.npz",**s);save(out/"trace.npz",trace=loss)
    result(dict(mode=k,seed=j,n=len(y),steps=len(loss),initial=float(loss[:40,0].mean()),final=float(loss[-40:,0].mean()),
          gap=gap,seconds=time.perf_counter()-start))
def load(k,device="cpu"):
    models=[]
    for s in SEEDS:
        p=verify(DIR/"wgstate"/key(k,s))
        m=Early(k);m.load_state_dict(torch.load(p/"net.pt",map_location="cpu",weights_only=True))
        models.append((m.eval().to(device),dict(np.load(p/"spec.npz"))))
    return models
@torch.no_grad()
def predict(d,models,device="cpu"):
    x,_=inputs(d,models[0][1]);v=tensors(x,device)
    means=[];std=[]
    for m,s in models:
        q,r=m(*v)
        means.append(q.cpu().numpy()*s["unit"]+s["center"])
        std.append(r.cpu().numpy()*s["unit"])
    return np.mean(means,0),np.sqrt(np.mean(np.square(std),0)+np.var(means,axis=0))
def single(d,models):
    v={k:d[k][None,None]for k in ("per","obs","memory","diag")}
    return tuple(z[0,0].astype(float)for z in predict(v,models))
def plan():
    f=SF+stages("fit")
    jobs={key(k,j):Task("mx_wgstate.py",(k,j),files=f,gpu=4300)for j in SEEDS for k in KINDS}
    jobs["summary"]=Task("mx_wgstate.py",("summary",),tuple(jobs))
    return jobs
def close(out):
    rows=[json.loads((dep(key(k,j))/"result.json").read_text())for j in SEEDS for k in KINDS]
    export(out/"training.csv",rows)
    result(dict(runs=len(rows),steps=sum(v["steps"]for v in rows),gap=max(v["gap"]for v in rows)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:train(sys.argv[1],int(sys.argv[2]),out)
