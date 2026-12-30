"""Joint-local shared encoders condition a current observer or recurrent residual preview.
All training scales come from complete training parents. No score label is an inference feature.
"""
from mx_kvworld import chunks,KV_SPLITS,KV_SRC,KV_SEEDS,pack,save
from jx_state import torch,nn,np,setup
from mx_flow import DIR,verify
from scipy.stats import t as student

L_FILES=KV_SRC+("mx_kvworld.py","kv_learn.py",DIR/"kvworld/summary/done.json")
def arrays(part,name,keys=None,pilot=False):
    blocks=[]
    for k in chunks(part)[:2 if pilot else None]:
        with np.load(verify(DIR/"kvworld"/k,False)/(name+".npz"))as f:
            blocks.append({n:f[n]for n in (keys if keys is not None else f.files)})
    return {k:np.concatenate([v[k]for v in blocks])for k in blocks[0]}

def intervals(a):
    # Five 10 ms bins per feedback slot. Keep per-axis maxima and exact mean square.
    z=a.reshape(*a.shape[:-2],a.shape[-2]//5,5,49)
    return np.concatenate([z[...,:15].mean(-2),np.sqrt(z[...,15:30].mean(-2).clip(0)),
                 z[...,30:43].max(-2),z[...,43:49].mean(-2)],-1)
def stats(a):
    flat=a.reshape(-1,a.shape[-1]).astype(float)
    return flat.mean(0).astype("f"),flat.std(0).clip(1.e-5).astype("f")
def standard(a,mean,sd):return ((a-mean)/sd).clip(-6.,6.).astype("f")
def tensors(a,dev="cuda"):
    return tuple(torch.as_tensor(t,dtype=torch.float32,device=dev)for t in a)

def optimize(net,inputs,steps,batch,seed):
    values=tensors(inputs);net=net.cuda()
    lr=torch.tensor(.0018,device="cuda")
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.006,capturable=True,fused=True)
    ix=np.random.default_rng(seed).integers(0,len(inputs[0]),(steps,batch))
    take=torch.tensor(ix,device="cuda");idx=torch.empty_like(take[0])
    def update():
        opt.zero_grad(set_to_none=True)
        loss=net.loss(*(a[idx]for a in values));loss.backward()
        grad=nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True);opt.step()
        return torch.stack([loss.detach(),grad.detach()])
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph();trace=[]
    with torch.cuda.stream(stream):
        for k in range(5):
            idx.copy_(take[k]);trace.append(update())
        with torch.cuda.graph(graph,stream=stream):v=update()
        for k in range(5,steps):
            if k==steps*2//3:lr.fill_(.00045)
            if k==steps*9//10:lr.fill_(.0001)
            idx.copy_(take[k]);graph.replay();trace.append(v.clone())
    torch.cuda.current_stream().wait_stream(stream)
    log=torch.stack(trace).cpu().numpy()
    assert np.isfinite(log).all()and log[:,0].std()>0.
    return log

def report(allvalues,methods,metrics,pairs,groups):
    rows=[];tests=[];individual=[];contrast=[]
    for label,mask in groups.items():
        for k in methods:
            d=allvalues[k][:,mask]
            rows.append(dict(group=label,method=k,n=d.shape[1],**dict(zip(metrics,d.mean((0,1))))))
            for seed,values in zip(KV_SEEDS if len(d)>1 else [0],d):
                individual.append(dict(group=label,method=k,seed=seed,n=len(values),**dict(zip(metrics,values.mean(0)))))
        for name,ref in pairs:
            delta=(allvalues[name].mean(0)-allvalues[ref].mean(0))[mask]
            for j,f in enumerate(metrics):
                tests.append((dict(group=label,method=name,reference=ref,metric=f),delta[:,j]))
    for row,v in tests:
        h=student.ppf(1.-.025/len(tests),len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
        contrast.append(dict(**row,n=len(v),delta=v.mean(),lo=v.mean()-h,hi=v.mean()+h,lower=int((v<0).sum())))
    return {"results":rows,"seeds":individual,"pairs":contrast}
def groups(n):
    i=np.arange(n)
    return dict(all=i,known=i[i%4<2],unseen=i[i%4>=2])
def nid(k,s):return k+"_"+str(s)
def rho(v):return torch.sqrt(1.+v.square())-1.
