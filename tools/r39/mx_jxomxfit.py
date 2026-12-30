"""Four-joint, observation-only calibration of B's force readout on the public NAD development split.
No measured force, reference flag, recording index, contact direction or time enters the model.
"""
from jx_omx import *
from dx_duonet import setup
import os,sys,time
import torch
from torch import nn
import torch.nn.functional as F
OMX_TFILES=OMX_FILES+("mx_jxomxdata.py","dx_duonet.py",DIR/"jxomxdata/prepare/done.json")
H=96

class Head(nn.Module):
    def __init__(self,method):
        super().__init__()
        self.method=method
        self.encoder=nn.Sequential(nn.Linear(60,H),nn.SiLU())
        self.gru=nn.GRU(H,H,num_layers=2,batch_first=True)
        self.decoder=nn.Sequential(nn.Linear(2*H,H),nn.SiLU(),nn.Linear(H,9))
        mask=np.ones(60)
        if method=="raw":mask[36:]=0.
        if method=="linked_noenv":mask[20:30]=0.
        self.register_buffer("mask",torch.tensor(mask,dtype=torch.float32))
    def forward(self,x,P):
        h,_=self.gru(self.encoder(x*self.mask))
        out=self.decoder(torch.cat([h[:,-1],h.mean(1)],1))
        force=out[:,:3]*2.
        tau=out[:,3:7]*.25
        projected=(P@tau.unsqueeze(2)).squeeze(2)
        gate=out[:,7:8]
        weight=torch.sigmoid(out[:,8:9])
        if self.method=="project":force=projected
        elif self.method.startswith("linked"):force=weight*projected+(1.-weight)*force
        return force*torch.sigmoid(gate),tau*torch.sigmoid(gate),gate
    def loss(self,x,P,J,y,weight):
        val,tau,gate=self(x,P)
        moment=(y[:,None,:]@J).squeeze(1)
        def robust(z):return (torch.sqrt(1.+z*z)-1.).mean(1)
        force=robust((val-y)/1.5)
        support=robust((tau-moment)/.20)
        label=(y.square().sum(-1,keepdim=True)>1.).to(y)
        gate_loss=F.binary_cross_entropy_with_logits(gate,label,reduction="none").squeeze(1)
        return (weight*(force+.24*support+.04*gate_loss)).mean()

def jx_name(m,s):return m+"_"+str(s)
def asGPU(v):return torch.as_tensor(v,device="cuda",dtype=torch.float32)

def learn_omx(method,seed,out=None):
    start=time.perf_counter()
    setup(seed)
    d,l=get_split("train")
    z,scales=center(mapped(d))
    train=nine(d,z)
    y=l["force"].copy()
    y[l["free"]]=0. # explicit unloaded prior for training only
    wt=np.where(l["free"],.35,1.)
    data=[asGPU(t)for t in (train,d["P"],d["J"],y,wt)]
    model=Head(method).cuda()
    rate=torch.tensor(.0015,device="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=.001,fused=True,capturable=True)
    steps=OMX_STEPS if out is not None else 24
    rng=np.random.default_rng(seed)
    units=np.unique(d["rec"]);starts=np.searchsorted(d["rec"],units)
    lengths=np.bincount(d["rec"])
    rec=rng.integers(0,len(units),size=(steps,OMX_BATCH))
    ids=starts[rec]+(rng.random(rec.shape)*lengths[rec]).astype(int)
    assert np.array_equal(d["rec"][ids],rec)
    idx=torch.tensor(ids,device="cuda")
    at=torch.empty_like(idx[0])
    def step():
        opt.zero_grad(set_to_none=True)
        val=model.loss(*(a[at]for a in data))
        val.backward()
        scale=nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
        opt.step()
        return torch.stack([val.detach(),scale.detach()])
    trace=[];stream=torch.cuda.Stream()
    graph=torch.cuda.CUDAGraph();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for k in range(5):
            at.copy_(idx[k]);trace.append(step())
        with torch.cuda.graph(graph,stream=stream):v=step()
        for k in range(5,steps):
            if k==steps*2//3:rate.fill_(.0004)
            if k==steps*9//10:rate.fill_(.0001)
            at.copy_(idx[k]);graph.replay();trace.append(v.clone())
    torch.cuda.current_stream().wait_stream(stream)
    logs=torch.stack(trace).cpu().numpy()
    assert np.isfinite(logs).all()and logs[:,0].std()>0.
    model.cpu().eval()
    print(method,seed,steps,logs[-1],time.perf_counter()-start,flush=True)
    if out is None:return
    torch.save(model.state_dict(),out/"model.pt")
    save(out/"training.npz",loss=logs,mean=scales[0],std=scales[1])
    result(dict(seed=seed,method=method,n=len(units),frames=len(y),steps=steps,
                parameters=sum(p.numel()for p in model.parameters()),tail=float(logs[-100:,0].mean()),
                seconds=time.perf_counter()-start,mb=torch.cuda.max_memory_reserved()/1.e6))

@torch.no_grad()
def infer_omx(method,out):
    setup(42200)
    d=validation_arrays();rows=[]
    for seed in OMX_SEEDS:
        path=dep(jx_name(method,seed))
        with np.load(path/"training.npz")as f:mu,std=f["mean"],f["std"]
        x=nine(d,center(mapped(d),(mu,std))[0])
        net=Head(method)
        net.load_state_dict(torch.load(path/"model.pt",map_location="cpu",weights_only=True));net.eval()
        y=torch.cat([net(torch.from_numpy(x[j:j+768]),torch.from_numpy(d["P"][j:j+768]))[0]for j in range(0,len(x),768)]).numpy()
        assert y.shape==(len(d["rec"]),3)and np.isfinite(y).all()
        for key in range(96,108):
            first=np.flatnonzero(d["rec"]==key)[0]
            q=net(torch.from_numpy(x[first:first+16]),torch.from_numpy(d["P"][first:first+16]))[0].numpy()
            np.testing.assert_allclose(q,y[first:first+16],atol=2.e-5,rtol=1.e-5)
        rows.append(y)
    save(out/"estimate.npz",force=np.stack(rows))
    result(dict(method=method,frames=len(d["rec"]),seeds=OMX_SEEDS))
def plan():
    verify_graph("jxomxdata",True)
    jobs={jx_name(k,s):Task("mx_jxomxfit.py",("fit",k,s),files=OMX_TFILES,gpu=2400)for s in OMX_SEEDS for k in OO}
    for k in OO:jobs[k]=Task("mx_jxomxfit.py",("test",k),tuple(jx_name(k,s)for s in OMX_SEEDS))
    jobs["summary"]=Task("mx_jxomxfit.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    arg=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if arg=="fit":learn_omx(sys.argv[2],int(sys.argv[3]),out)
    elif arg=="test":infer_omx(sys.argv[2],out)
    else:
        trials=[json.loads((dep(jx_name(k,s))/"result.json").read_text())for s in OMX_SEEDS for k in OO]
        assert len(set(t["parameters"]for t in trials))==1
        result(dict(methods=OO,frames=9,features=36,batch=OMX_BATCH,trials=trials))
