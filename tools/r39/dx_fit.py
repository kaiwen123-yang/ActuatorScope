"""Train with identical pairs, clock, trajectory windows and update count.
Evaluation programs load frozen weights at a separate graph boundary.
"""
import time,json
from mx_dxdata import *
from dx_belief import *

NETFILES=ALL+("mx_dxdata.py","dx_belief.py","dx_fit.py",DIR/"dxdata/summary/done.json")
STEPS=2560
SEEDS=(40201,40202,40203)
BATCH=160  # parents times 2 programs times 2 branches
def setup(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False

def read(split,fname,keys,parts=None):
    arrays={}
    for group in (groups(split)if parts is None else parts):
        p=verify(DIR/"dxdata"/group,False)
        with np.load(p/(fname+".npz"),allow_pickle=False) as data:
            for k in keys:arrays.setdefault(k,[]).append(data[k])
    return {k:np.concatenate(v)for k,v in arrays.items()}

def tens(data,device="cuda"):
    return {k:torch.as_tensor(v,dtype=torch.float32,device=device)for k,v in data.items()}

def begin(split="train",small=False):
    parts=groups(split)[:2]if small else None
    x=tens(read(split,"packets",INPUTS,parts))
    y=read(split,"labels",("Y","meta"),parts)
    z=y["meta"];t=tens(dict(Y=y["Y"]))["Y"]
    if split=="train":
        assert np.array_equal(z[::2,:3],z[1::2,:3])
        assert np.all(z[::2,3]<2)and np.all((z[1::2,3]>=2)&(z[1::2,3]<4))
    return x,t

def take(x,ids,arms):
    return {k:(v[ids[:,None],arms]if k in ("gain","changes")else v[ids])for k,v in x.items()}

def batch_index(seed,n,steps,batch):
    gen=np.random.default_rng(seed)
    ii=gen.integers(0,n//2,size=(steps,batch))
    rows=(2*ii[:,:,None]+np.arange(2)).reshape(steps,-1)
    other=gen.choice([1,3,4,5,6,7],size=ii.shape)
    arms=np.repeat(np.stack((np.where(other==1,0,2),other),2),2,axis=1)
    return tuple(torch.as_tensor(v,device="cuda")for v in (rows,arms))

def train(kind,seed,out,small=False):
    start=time.monotonic()
    setup(seed)
    steps,batch=(15,48)if small else (STEPS,BATCH)
    x,y=begin(small=small)
    tune,vy=begin("tune",small)if not small else (x,y)
    model=Decoder(kind).cuda()
    lr=torch.tensor(.0018,device="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1.e-4,capturable=True,fused=True)
    r,a=batch_index(seed,len(y),steps,batch)
    rows=torch.empty_like(r[0])
    arms=torch.empty_like(a[0])
    def update():
        opt.zero_grad(set_to_none=True)
        pred,_,_=model(take(x,rows,arms))
        loss=model.loss(pred,y[rows[:,None],arms])
        loss.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),1.0,foreach=True)
        opt.step()
        return torch.stack([loss.detach(),norm.detach()])
    @torch.no_grad()
    def assess():
        errs=[]
        for j in range(0,len(vy),96):
            z,_,_=model({k:t[j:j+96]for k,t in tune.items()})
            e=(z-vy[j:j+96])/model.scale
            errs.append(e.abs().mean())
        return float(torch.stack(errs).mean())
    logs=[];vals=[]
    graph=torch.cuda.CUDAGraph()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for j in range(5):
            rows.copy_(r[j]);arms.copy_(a[j]);logs.append(update())
        with torch.cuda.graph(graph,stream=stream):stats=update()
        for j in range(5,steps):
            if j==steps*2//3:lr.fill_(.00065)
            if j==steps*9//10:lr.fill_(.0002)
            rows.copy_(r[j]);arms.copy_(a[j]);graph.replay();logs.append(stats.clone())
            if j+1 in (32,128) or (j+1)%256==0 or j+1==steps:
                mean=torch.stack(logs[-128:]).mean(0).tolist()
                assert np.isfinite(mean).all(),(kind,seed,j,mean)
                print(kind,seed,j+1,mean,round(time.monotonic()-start,2),flush=True)
            if (j+1)%512==0 or j+1==steps:
                val=assess()
                vals.append((j+1,val))
                print("check tune",val,flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    logs=torch.stack(logs).cpu().numpy()
    assert np.isfinite(logs).all()and np.isfinite(vals).all()
    assert np.std(logs[:,0])>0.
    assert np.all([torch.isfinite(p).all().item()for p in model.parameters()])
    if out:
        torch.save(model.cpu().state_dict(),out/"model.pt")
        save(out/"progress.npz",history=logs,tune=vals)
        result(dict(kind=kind,seed=seed,parents=batch,updates=steps,params=sum(i.numel()for i in model.parameters()),
                    train_start=float(logs[:5,0].mean()),train_end=float(logs[-128:,0].mean()),
                    tune=vals,sec=time.monotonic()-start,cuda=torch.cuda.get_device_name(0)))
    return model

@torch.no_grad()
def load_net(path,kind,device="cpu"):
    s=Decoder(kind).to(device)
    s.load_state_dict(torch.load(path/"model.pt",map_location=device,weights_only=True))
    s.eval()
    return s
