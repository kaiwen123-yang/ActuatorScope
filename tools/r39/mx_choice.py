"""P1 and P2 at the same branch point. Uses only legal past and future law, never plant.npz."""
from mx_test import model,MODELS,SEEDSET,setup,torch,physical,physical_step
from mx_fork import *
import json

METHODS=("track","guard","minmax")

def calc(x,law_id,candidate,m):
    q=x["initial"];prev=x["bias"];g=x["config"][:,6:12]
    init=m.prepare if m is not None else lambda h,c:physical(h,c,x["mat"])
    state=init(x["past"],x["config"])
    pred=[];actions=[];position=[]
    for j in range(STEPS):
        u=x["base"][:,j]+candidate[:,None]*float(PROFILE[j])*x["direction"]
        u=u+law_id[:,None]*(x["ref"][:,j]-q)
        slew=x["slew"][:,None]
        u=torch.minimum(torch.maximum(u,torch.maximum(prev-slew,x["lower"])),torch.minimum(prev+slew,x["upper"]))
        if m is not None:
            state,out=m.step(state,u,x["mat"],g)
        else:
            state,out=physical_step(state,u,x["mat"],g)
        q=out[:,:6];prev=u
        dpos=torch.bmm(x["jac"],(q-x["initial"]).unsqueeze(-1)).squeeze(-1)
        err=(dpos-x["goal"][:,j])*1000
        if m is None:
            # No learned pressure decoder. Only pad (known nominal plane), pull (projected net).
            pressure=900*torch.relu(x["origin"][:,2]-dpos[:,2])
            contact=torch.where(x["task"]==0,pressure,torch.relu(out[:,24]))
            out=torch.cat([out,contact[:,None]],1)
        pred.append(out);position.append(err);actions.append(u)
    return torch.stack(pred,1),torch.stack(actions,1),torch.stack(position,1)

def legal_arrays(folders):
    x={k:[] for k in VALKEY}
    for p in folders:
        with np.load(p/"legal.npz")as f:
            for k in VALKEY:x[k].append(f[k])
    return {k:np.concatenate(v) for k,v in x.items()}

def reduce_score(y,err,inputs):
    # [parents,contexts,law,action,frame,feature]
    F=y[...,25]
    goal=inputs["target"][:,:,None,None,:]
    pos=rms(np.linalg.norm(err,axis=-1),-1)
    force=rms(F-goal,-1)
    mode=inputs["task"][:,:,None,None]
    metric=np.where((mode==0)|(mode==3),force,pos)
    g=inputs["config"][:,:,None,None,None,6:12]
    I=y[...,6:12]+g/plant.KT
    tau=y[...,12:18]+g
    dims=np.concatenate((rms(I,-2),rms(tau,-2),np.max(abs(I),-2),np.max(abs(tau),-2)),axis=-1)
    # Same boundary-only power and pressure proxies for every forecaster, including linear.
    cap=np.tile(np.r_[plant.IMAX,plant.CAP],2)
    worst=np.max(dims/cap,axis=-1)
    inc=((dims-dims[...,:1,:])>1.e-7).any(-1)
    over=F.max(-1)
    adverse=np.where((mode==0)|(mode==3),over>over[...,:1]+1.e-7,False)
    ok=~(inc|adverse)
    assert ok[...,0].all()
    assert np.isfinite(dims).all() and np.isfinite(metric).all()
    return metric,ok,worst

def choose(score,ok,worst):
    choices=[]
    for legal in (np.ones_like(ok),ok,worst<=worst[...,:1]+1.e-7):
        choices.append(np.argmin(np.where(legal,score,np.inf),axis=-1))
    return np.stack(choices,-1)

@torch.no_grad()
def evaluate(inputs,kind,seed,device):
    m=model(kind,seed,device)
    n=len(inputs["task"]);shape=(n,len(ALL),len(LAW),len(OPTIONS))
    flat={k:torch.tensor(v.reshape(n*len(ALL),*v.shape[2:]),device=device) for k,v in inputs.items()}
    output=[]
    for begin in range(0,n,16):
        a=torch.arange(begin*len(ALL),min(n,begin+16)*len(ALL),device=device)
        rows,l,c=torch.meshgrid(a.float(),torch.tensor(LAW,device=device,dtype=torch.float32),
                                    torch.tensor(OPTIONS,device=device,dtype=torch.float32),indexing="ij")
        x={k:v[rows.flatten().long()] for k,v in flat.items()}
        z=calc(x,l.flatten(),c.flatten(),m)
        output.append([t.cpu().numpy() for t in z])
    y,cmd,err=[np.concatenate(v).reshape(*shape,STEPS,-1)for v in zip(*output)]
    score,ok,w=reduce_score(y,err,inputs)
    choice=choose(score,ok,w)
    for key in (0,12):
        np.testing.assert_array_equal(choice[:,key],choice[:,key+1])
        np.testing.assert_allclose(y[:,key],y[:,key+1],rtol=1e-5,atol=1e-5)
    return dict(y=y,cmd=cmd,error=err,score=score,ok=ok,choice=choice,worst=w)

if __name__=="__main__":
    setup(39081)
    kind=sys.argv[1]
    folders=[dep(k)for k in sorted(json.loads(os.environ["MX_DEPS"]),key=lambda k:int(k[1:]))]
    x=legal_arrays(folders)
    records=[]
    for seed in (SEEDSET if kind!="linear" else [0]):
        r=evaluate(x,kind,seed,"cuda")
        records.append(r)
        print(kind,seed,len(r["choice"]),flush=True)
    save(Path(os.environ["MX_OUT"])/"forecast.npz",**{k:np.stack([v[k] for v in records]) for k in records[0]})
    result(dict(roots=len(x["task"]),kind=kind,repeats=len(records),decisions=int(r["choice"].size)))
