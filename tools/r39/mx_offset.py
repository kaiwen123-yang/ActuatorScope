"""Contact origin and preload. Paired arm worlds have the same q,i unless unilateral contact breaks."""
from mx_contactid import *
from mx_train import setup
from mx_counts import BURDEN
from scipy.stats import t
from time import perf_counter
import torch
from torch import nn

SEEDS=(39311,39312,39313)
TYPES=("plain","structured")
VERSIONS=("masked","algebra","plain","structured","true")
KERNEL=("integral","memory")
STEPS=1536
BATCH=512
SCALE=np.array([400.,.8])
LOC=np.array([900.,1.])
PART=8
BASE_FILES=FILES+tuple("mx_"+v+".py"for v in ("touch","contactid","train","roll","linear","pack","belief","counts"))

def algebra(x):
    # Net r = F-H0. When detached and settled, -r gives the preload.
    d=x[:,:,18];r=x[:,:,19]
    v=np.diff(d,axis=1,prepend=d[:,:1])/.05
    z=np.maximum(0.,d[:,11:])
    k=(np.sum(z*(r[:,11:]-5.*v[:,11:]),1)+2.e-7*900.)/((z*z).sum(1)+2.e-7)
    observed=np.median(d[:,6:9],1)<-.001
    load=np.where(observed,-np.median(r[:,6:9],1),1.)
    return np.column_stack((np.clip(k,450,1450),np.clip(load,.10,1.90)))

def input_only(bank):
    x=bank["x"].reshape(-1,18,27)
    q=np.repeat(bank["q0"],4,0)
    return x,q,algebra(x)

class Origin(nn.Module):
    def __init__(self,name,x,q):
        super().__init__()
        self.name=name
        self.register_buffer("mu",x.mean((0,1)))
        self.register_buffer("sd",x.std((0,1)).clamp(min=1.e-6))
        self.register_buffer("q0",q.mean(0))
        self.register_buffer("qs",q.std(0).clamp(min=.01))
        self.pose=nn.Linear(6,64)
        self.encoder=nn.GRU(27,64,batch_first=True)
        self.read=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2))
    def forward(self,x,q,prior):
        x=((x-self.mu)/self.sd).clamp(-10,10)
        if self.name=="plain":
            x=torch.cat((x[:,:,:18],torch.zeros_like(x[:,:,18:])),2)
            prior=prior*0
        h=self.encoder(x,self.pose((q-self.q0)/self.qs)[None])[0]
        early=self.read(h[:,2])
        late=self.read(h[:,-1])+prior
        return early,late

def aset(d):
    x,q,k=input_only(d)
    return [torch.as_tensor(v,device="cuda",dtype=torch.float32)for v in (x,q,(k-LOC)/SCALE)]

def fit(kind,seed,out):
    setup(seed)
    train=data("fit")
    x,q,a=aset(train)
    label=torch.tensor((train["teacher"].reshape(-1,2)-LOC)/SCALE,device="cuda",dtype=torch.float32)
    model=Origin(kind,x,q).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.0003,fused=True,capturable=True)
    draw=torch.tensor(np.random.default_rng(seed).integers(len(q),size=(STEPS,BATCH)),device="cuda")
    ids=torch.empty_like(draw[0])
    def update():
        opt.zero_grad(set_to_none=True)
        early,late=model(x[ids],q[ids],a[ids])
        y=label[ids]
        loss=(late-y).square().mean()+.15*(early-y).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True);opt.step()
        return loss.detach()
    g=torch.cuda.CUDAGraph();s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
    log=[]
    with torch.cuda.stream(s):
        for i in range(4):ids.copy_(draw[i]);log.append(update())
        with torch.cuda.graph(g,stream=s):val=update()
        for i in range(4,STEPS):
            ids.copy_(draw[i]);g.replay();log.append(val.clone())
    torch.cuda.current_stream().wait_stream(s)
    loss=torch.stack(log).cpu().numpy()
    assert np.isfinite(loss).all() and {int(v["step"].item()) for v in opt.state.values()}=={STEPS}
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),kind=kind,seed=seed),out/"origin.pt")
    save(out/"history.npz",loss=loss)
    result(dict(method=kind,seed=seed,updates=STEPS,start=float(loss[:8].mean()),end=float(loss[-80:].mean())))

@torch.no_grad()
def estimates(out):
    setup(SEEDS[0]);val=data("dev");x,q,a=aset(val)
    pred={"algebra":input_only(val)[2]}
    for kind in TYPES:
        r=[]
        for seed in SEEDS:
            net=Origin(kind,x,q)
            ck=torch.load(dep(f"{kind}_{seed}")/"origin.pt",map_location="cpu",weights_only=True)
            assert ck["seed"]==seed and ck["kind"]==kind
            net.load_state_dict(ck["model"]);net.cuda().eval()
            early,late=net(x,q,a)
            changed=net(x[:,:3],q,a*0.)[0]
            torch.testing.assert_close(changed,early,rtol=1.e-5,atol=1.e-5)
            r.append(torch.stack([early,late],1).cpu().numpy()*SCALE+LOC)
        est=np.mean(r,axis=0)
        pred[kind]=est[:,1]
        if kind=="structured":pred["masked"]=est[:,0]
    for k,v in pred.items():
        pred[k]=v.clip([450.,.10],[1450.,1.90]).reshape(N_ID,3,2,4,2)
        if k=="masked":
            np.testing.assert_allclose(pred[k],np.broadcast_to(pred[k][:,:1,:1,:1],pred[k].shape),atol=.003,rtol=1.e-5)
            pred[k]=np.broadcast_to(pred[k][:,:1,:1,:1],pred[k].shape).copy()
    # No true stiffness, preload or future signal in these estimates.
    save(out/"estimated.npz",**pred)
    result(dict(heads=list(pred),n=N_ID))

def follow(tr,pref,noise_input,khat,H,method):
    x,u,arm,base,priorclips=pref
    geo=arm.geo
    last=u[-1];I=0.;W=H
    ref=geo.q0-geo.inv[:,2]*((2.-H)/khat)
    _,g,_,J,_=geo.terms(ref)
    now=arm.state()
    pieces=[base];observation=[];clips=priorclips
    for j in range(18,76):
        q=arm.x[12:18]+noise_input[j,:6];amps=arm.x[24:30]+noise_input[j,6:]
        _,bias,_,jac,p=geo.terms(q)
        f=max(0.,H+khat*(geo.p0[2]-p[2]))
        if method=="memory":
            raw=f+jac[2]@(plant.KT*amps-bias)/(jac[2]@jac[2]+1.e-6)
            W=.72*W+.28*np.clip(raw,0.,10.)
        I=np.clip(I+.70*(f-2.),-6.,6.)
        # Known command interface, unknown k and steady hand load estimated jointly.
        request=ref+COMPLIANCE*(g-geo.g0+J[2]*(W-2.+I))
        last,hit=clip_command(request,last,geo.q0)
        z=arm.step(last,tr.e[50*j:50*j+50])
        observation.append((f,W));clips+=hit;pieces.append(z)
    arm.restore(now)
    return np.concatenate(pieces),np.asarray(observation),clips

FIELDS=("k_error","load_error","full","after","handover","peak","post_peak","pre","zero_ms",
        "post_zero_ms","sensor_rms","xy_mm","clip","limit_ms","travel_mm",*BURDEN)

def metrics(z,obs,clips,k,H,truth):
    f=z[:,50]
    delta=f-2.
    v=[abs(k-truth[0]),abs(H-truth[1]),rms(delta),rms(delta[900:]),rms(delta[2400:]),
       z[:,57].max(),z[900:,57].max(),rms(delta[:900]),(f<1.e-6).sum(),(f[900:]<1.e-6).sum(),
       rms(obs[:,0]-f[900::50]),1000*rms(np.linalg.norm(z[:,44:46]-z[0,44:46],axis=1)),clips,
       z[:,71].sum(),1000*np.linalg.norm(z[:,44:47]-z[0,44:47],axis=1).max()]
    for a in (z[900:],z):
        for label,peak in ((a[:,24:30],a[:,59:65]),(a[:,32:38],a[:,65:71])):
            for vec in (rms(label,0),peak.max(0)):v.extend(vec.tolist())
    assert len(v)==len(FIELDS)
    return np.array(v)

def play(start,out):
    preds=np.load(dep("lock")/"estimated.npz")
    records=[]
    for i in range(start,start+PART):
        noise_mat=noise(TEST_ID,i)
        for ki,k in enumerate(KS):
            for wi,H in enumerate(LOADS):
                pair=[object_trial(TEST_ID,i,k,H,s) for s in ("carry","handover")]
                for j in range(len(NAMES)):
                    prep=observe(pair[0],j,noise_mat)
                    for v in VERSIONS:
                        estimate=(k,H) if v=="true" else preds[v][i,ki,wi,j]
                        for mode in KERNEL:
                            for leg,tr in enumerate(pair):
                                z,b,n=follow(tr,prep,noise_mat,*estimate,mode)
                                if not leg:begin=z[:2400]
                                else:np.testing.assert_array_equal(begin,z[:2400])
                                records.append(metrics(z,b,n,*estimate,(k,H)))
        print(i,len(records),flush=True)
    v=np.stack(records).reshape(PART,3,2,4,5,2,2,-1)
    assert np.isfinite(v).all()
    save(out/"results.npz",values=v)
    result(dict(parents=PART,trajectories=len(records)))

def plan():
    verify_graph("contactid",True)
    files=BASE_FILES+("mx_contactid.py",DIR/"contactid/summary/done.json")
    tasks={f"{k}_{s}":Task("mx_offset.py",("train",k,s),files=files,gpu=3600)for k in TYPES for s in SEEDS}
    tasks["lock"]=Task("mx_offset.py",("estimate",),tuple(tasks),gpu=3600)
    for i in range(0,N_ID,PART):tasks[f"run{i}"]=Task("mx_offset.py",("play",i),("lock",))
    tasks["summary"]=Task("mx_offset_score.py",(),tuple(tasks))
    return tasks

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="train":fit(sys.argv[2],int(sys.argv[3]),out)
    elif sys.argv[1]=="estimate":estimates(out)
    else:play(int(sys.argv[2]),out)
