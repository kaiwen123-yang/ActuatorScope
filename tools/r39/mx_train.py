"""Mixed-task training. Each job has one model, one optimizer and one held-out receipt."""
from mx_pack import *
from mx_belief import Model,torch,KINDS,SCALE_LABEL,physical,physical_step
import time

BATCH=2048
UPDATES=2304
SEEDS=(39071,39072,39073)

class Tape:
    def __init__(self,split,device="cuda",parts=None):
        arrays={};offset=0
        if parts is None:parts=range(32 if split=="fit" else 16)
        for i in parts:
            folder=verify(DIR/"folds"/f"{split}_{i:02}",True)
            with np.load(folder/"arrays.npz") as d:
                for name in ("vis","lab","config","mat","idx","length","parent","index","gain"):
                    x=d[name]
                    if name=="idx":x=x+offset
                    arrays.setdefault(name,[]).append(x)
                offset+=len(d["mat"])
        for name,values in arrays.items():
            x=torch.from_numpy(np.concatenate(values)).to(device)
            setattr(self,name,x)
        # Stored command t is newly issued AT t. An encoder only receives the command at t-1.
        self.cmd=self.vis[:,:,12:18].clone()
        self.vis[:,1:,12:18]=self.cmd[:,:-1]
        self.vis[:,0,12:18]=0
        self.kind=self.config[self.idx,15:19].argmax(1)
        self.history=torch.arange(-HISTORY+1,1,device=device)
        self.future=torch.arange(STEPS,device=device)
        self.device=device
        self.ntime=len(self.length)
        self.cut=torch.tensor([CUTS[k] for k in TASKS],device=device)
        self.labelscale=torch.tensor(SCALE_LABEL,dtype=torch.float32,device=device)
        self.labelweight=torch.ones(39,device=device)
        self.labelweight[26:]=.25
        self.labelweight[24:26]=2.
        self.labelweight[38]=.6

    def features(self,row,t):
        # A fork is passed no future label. All inputs originate in the fixed protocol.
        idx=self.idx[row]
        return (self.vis[row[:,None],t[:,None]+self.history],self.config[idx],self.mat[idx])

    def get(self,row,t):
        ix=t[:,None]+self.future
        # Interval peaks belong to [t,t+1); state labels correspond to t+1.
        y=torch.cat((self.lab[row[:,None],ix+1,:26],self.lab[row[:,None],ix,26:]),-1)
        return (*self.features(row,t),self.cmd[row[:,None],ix],y)

    def loss(self,pred,y,cfg):
        out=torch.nn.functional.smooth_l1_loss(pred/self.labelscale,y/self.labelscale,
                                               reduction="none")*self.labelweight
        # Brake has no independent contact force field.
        aux=out[:,:,25]+out[:,:,38]
        return (out.sum(-1)-cfg[:,16:17]*aux).mean()/float(len(self.labelscale))

    def indices(self,seed,iterations,batch):
        rng=np.random.default_rng(seed)
        rows=rng.integers(0,self.ntime,(iterations,batch))
        r=torch.tensor(rows,device=self.device)
        times=torch.tensor(rng.random(rows.shape,dtype=np.float32),device=self.device)
        t=((self.length[r]-HISTORY-STEPS)*times).long()+HISTORY
        assert int((self.length[r]-t).min())>STEPS
        return r,t

def setup(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False

def fit(kind,seed,folder,small=False):
    setup(seed)
    assert kind in KINDS
    start=time.monotonic()
    iters=16 if small else UPDATES
    batch=256 if small else BATCH
    d=Tape("fit",parts=range(1) if small else None)
    m=Model(kind).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=1.e-4,capturable=True,fused=True)
    r,t=d.indices(seed,iters,batch)
    row=torch.empty_like(r[0]);cut=torch.empty_like(t[0])
    def train():
        opt.zero_grad(set_to_none=True)
        past,cfg,mat,cmd,y=d.get(row,cut)
        yh=m(past,cfg,mat,cmd)
        err=d.loss(yh,y,cfg)
        err.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True)
        opt.step()
        return torch.stack((err.detach(),norm.detach()))
    logs=[];g=torch.cuda.CUDAGraph()
    # The graph capture itself records kernels but does not execute them.
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for j in range(4):
            row.copy_(r[j]);cut.copy_(t[j]);logs.append(train())
        with torch.cuda.graph(g,stream=stream):
            stats=train()
        for j in range(4,iters):
            row.copy_(r[j]);cut.copy_(t[j]);g.replay();logs.append(stats.clone())
            if (j+1)%256==0 or j+1==iters:
                pair=torch.stack(logs[-min(len(logs),128):]).mean(0).tolist()
                assert np.isfinite(pair).all()
                print(kind,seed,j+1,pair,round(time.monotonic()-start,1),flush=True)
                if not small and (j+1)%768==0:
                    tmp=folder/"partial.tmp"
                    torch.save(dict(state=m.state_dict(),opt=opt.state_dict(),steps=j+1,
                               kind=kind,seed=seed),tmp)
                    tmp.replace(folder/"training.pt")
    torch.cuda.current_stream().wait_stream(stream)
    logs=torch.stack(logs).cpu().numpy()
    assert len(logs)==iters and np.isfinite(logs).all() and (logs[:,1]>0).all()
    steps={int(t["step"].item()) for t in opt.state.values()}
    assert steps=={iters},steps
    if small:torch.save(dict(state=m.state_dict(),steps=iters,kind=kind,seed=seed),folder/"training.pt")
    ckpt=torch.load(folder/"training.pt",weights_only=True,map_location="cpu")
    assert ckpt["steps"]==iters
    fresh=Model(kind)
    fresh.load_state_dict(ckpt["state"])
    m.eval(); fresh=fresh.cuda().eval()
    with torch.no_grad():
        a=d.get(r[-1],t[-1])
        y1=m(*a[:4]);y2=fresh(*a[:4])
        assert torch.isfinite(y1).all() and torch.equal(y1,y2)
        # Neither later commands nor an alternative continuation may change the first step.
        u=a[3].clone();u[:,1:]+=.02
        alt=fresh(*a[:3],u)
        assert torch.equal(alt[:,0],y1[:,0]) and not torch.equal(alt[:,1],y1[:,1])
        state=fresh.prepare(a[0],a[1])
        state,first=fresh.step(state,a[3][:,0],a[2],a[1][:,6:12])
        assert torch.equal(first,y1[:,0])
        _,second=fresh.step(tuple(x.clone() for x in state),a[3][:,1],a[2],a[1][:,6:12])
        assert torch.equal(second,y1[:,1])
    np.save(folder/"loss.npy",logs)
    result(dict(kind=kind,seed=seed,params=sum(p.numel() for p in m.parameters()),
        start_loss=float(logs[:4,0].mean()),end_loss=float(logs[-128:,0].mean()),
        steps=iters,batch=batch,h=HISTORY,steps_ahead=STEPS,
        peak_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start,
        train_records=d.ntime,reloaded=batch,causal=batch,restarted=batch))

if __name__=="__main__":
    fit(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]),sys.argv[3]=="pilot")
