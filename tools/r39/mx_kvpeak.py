"""A late measurement can correct the unexecuted suffix. Use losses tied to competing peak times."""
from mx_kvroll import *
import mx_kvroll as prev
from dataclasses import replace
KEYS=("early_time","late_mean","late_time")
FILES=RFILES+("mx_kvroll.py",DIR/"kvroll/summary/done.json")
def data(part,k):
    raw=arrays(part,"prefix",["obs","hidden","virtual","hyp"])
    pos=19 if k=="early_time"else 24
    return dict(trace=intervals(raw["virtual"]),a=raw["obs"][:,:,pos],h=raw["hidden"][:,:,pos],g=raw["hyp"])
class Suffix(Forward):
    def __init__(self,k,s):
        super().__init__("hybrid",s)
        self.kind=k
    def loss(self,x,c,z,y):
        q=self(x,c,z)[...,5:,:];r=y[...,5:,:]
        diff=q-r
        def effect(e):return e[:,:,1:]-e[:,:,:1]
        peak=q[...,30:].amax(-2)-r[...,30:].amax(-2)
        delta=effect(diff)/self.effect
        v=rho(diff/self.sd).mean()+.2*rho(peak/self.sd[30:]).mean()
        v+=.32*rho(delta).mean()+.16*rho(delta[:,1]-delta[:,0]).mean()
        v+=.18*rho(effect(peak)/self.effect[30:]).mean()
        if self.kind!="late_mean":
            # KL over temporal slots, soft rather than arbitrary tie breaking for close peaks.
            target=r[...,30:];pred=q[...,30:]
            t=.4*self.sd[30:]
            pr=torch.softmax((target-target.amax(-2,keepdim=True))/t,-2)
            score=torch.log_softmax((pred-pred.amax(-2,keepdim=True))/t,-2)
            v+=.12*(pr*(torch.log(pr.clamp_min(1.e-15))-score)).sum(-2).mean()
        return v
def train(k,s,out):
    setup(s)
    d=data("fit",k);y,_=training_arrays("fit",True)
    spec=scale_r(d,y);x=xform(d,spec)
    net=Suffix(k,spec)
    trace=optimize(net,(*x,y),STEPS_R,7,s)
    net.cpu().eval();save(out/"stats.npz",**spec);save(out/"curve.npz",values=trace)
    torch.save(net.state_dict(),out/"state.pt")
    result(dict(k=k,seed=s,steps=len(trace)))
def read_peak(k,s):
    p=verify(DIR/"kvpeak"/nid(k,s));spec=dict(np.load(p/"stats.npz"))
    net=Suffix(k,spec)
    net.load_state_dict(torch.load(p/"state.pt",map_location="cpu",weights_only=True))
    return net.eval(),spec
def emit(k,out):
    setup(43200);d=data("check",k);v=[]
    for s in KV_SEEDS:
        net,spec=read_peak(k,s)
        v.append(np.concatenate([infer_r({key:r[j:j+8]for key,r in d.items()},net,spec)for j in range(0,72,8)]))
    data0=np.stack(v);assert np.isfinite(data0).all()
    save(out/"forecast.npz",y=data0);result(dict(k=k,n=72))
def suffix_measures(a,t):
    row=roll_score(a,t)
    err=a-t;v=err[:,:,1:]-err[:,:,:1]
    for label,sl in (("force_N",slice(0,1)),("xy_mm",slice(1,3)),("current_A",slice(3,9)),("shaft_Nm",slice(9,15))):
        for key,r in (("action_",v),("interaction_",v[:,1]-v[:,0])):
            row[key+label]=np.sqrt((r[...,sl]**2).mean((-1,-2))).reshape(len(t),-1).mean(1)
    return row
def score(out):
    y=training_arrays("check",True)[0].astype(float);d=data("check","late_time")
    v={"preplay":d["trace"][None,...,:43],"hybrid":np.load(verify(DIR/"kvroll/pred_hybrid")/"forecast.npz")["y"]}
    for k in KEYS:v[k]=np.load(dep("pred_"+k)/"forecast.npz")["y"]
    allv={}
    for name,q in v.items():
        # Both baseline and learned methods are scored solely after activation for this comparison.
        rows=[suffix_measures(a.astype(float)[...,5:,:],y[...,5:,:])for a in q]
        keys=list(rows[0]);allv[name]=np.stack([np.column_stack(list(z.values()))for z in rows])
    reports=report(allv,v,keys,[("late_time",r)for r in v if r!="late_time"]+[("late_mean","hybrid")],groups(len(y)))
    for k,rows in reports.items():export(out/(k+".csv"),rows)
    result(dict(n=len(y),seeds=KV_SEEDS,steps=STEPS_R,tests=len(reports["pairs"]),activation_ms=1250))
def plan():
    verify_graph("kvroll",True)
    jobs={nid(k,s):Task("mx_kvpeak.py",("fit",k,s),files=FILES,gpu=3700)for s in KV_SEEDS for k in KEYS}
    for k in KEYS:jobs["pred_"+k]=Task("mx_kvpeak.py",("pred",k),tuple(nid(k,s)for s in KV_SEEDS))
    jobs["summary"]=Task("mx_kvpeak.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="fit":train(sys.argv[2],int(sys.argv[3]),out)
    elif key=="pred":emit(sys.argv[2],out)
    else:score(out)
