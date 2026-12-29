"""Verify a streaming implementation against held full-sequence outputs, including the last frame."""
from mx_dxattention import *
from dx_cache import *

@torch.no_grad()
def equivalence(x,net,kind):
    shape=x["x"].shape[:3]
    inputs=flatten_data(tens(x,"cpu"))
    weights={n:v.numpy().copy()for n,v in net.state_dict().items()}
    result0=net(inputs)
    errors=[];mismatch=0;times=[]
    for i in range(len(inputs["x"])):
        impl=CachedReadout(kind,weights)
        data=[]
        for k in range(shape[2]):
            inp={a:b[i,k].numpy()for a,b in inputs.items()}
            tick=time.perf_counter()
            A,Q,H=impl.forward(inp)
            times.append(1000.*(time.perf_counter()-tick))
            data.append((A,H,Q))
        s,h,y=[np.stack(a)for a in zip(*data)]
        errors.append([float(abs(q-result0[j][i].numpy()).max())for j,q in enumerate((s,h,y))])
        r=inputs["act"][i,:,32].numpy()*2.
        first=metric_loss(y[:,1:],r)
        second=metric_loss(result0[2][i,:,1:].numpy(),r)
        mismatch+=int((first.argmin(1)!=second.argmin(1)).sum())
    a=np.max(errors,0)
    assert max(a)<2.e-4,(kind,a)
    return weights,dict(name=kind,n=len(errors),packets=len(times),state=a[0],mechanism=a[1],response=a[2],
             changes=mismatch,median_ms=np.median(times),p99_ms=np.quantile(times,.99),cache_bytes=int(impl.cache.nbytes))
def run(out):
    setup(PSEED[0]);records=[]
    x,_,_=load_duet("test","features",1)
    for k in ATTN_K:
        p=verify(DIR/"dxattention"/f"{k}_{PSEED[0]}")
        net=model_at(k,p,AttentionControl)
        w,record=equivalence(x,net,k)
        save(out/f"{k}.npz",**w)
        records.append(record)
    result(dict(seed=PSEED[0],methods=records))
def plan():
    verify_graph("dxattention",True)
    return {"weights":Task("mx_dxcache.py",files=CACHE_FILES)}
if __name__=="__main__":run(Path(os.environ["MX_OUT"]))
