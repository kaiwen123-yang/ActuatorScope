"""B2 productive use of a previously unexcited internal current limit.
Build conditional distributions of 25-plan costs before and after real reports. Each first
action has its own causal update. Simulated truth is never passed to any candidate scorer.
"""
from common import *
import b2_limit as lim,b2_data as data,b2_plant as b,b2_cuda as gpu,b2_sample as sm
import torch as t
import sys
from concurrent.futures import ThreadPoolExecutor
DIR=b.HOME/"conditional"
DIR.mkdir(exist_ok=True)
def sig():return [*lim.sig(),sha(Path(sm.__file__)),sha(Path(__file__))]
def path(tag,i):return DIR/f"{tag}_{i:05d}.npz"
def callback(raw,index):
    n=len(raw["d"]);base=raw["d"].shape[1]
    # Stored first four observations are generated after committing a first action. Indexing of
    # the next control is only permitted inside that branch in subsequent comparisons.
    def flat(k):return raw[k][:,index].reshape(-1,raw[k].shape[-1])
    d,u,c=flat("d"),flat("z"),flat("c");copies=len(d)//n
    step=raw["step"].repeat(copies)
    from b2_refresh import simulate
    cmd=c[:,None].repeat(5,1)
    cmd[:,:,36:]+=b.actions(step,b.GRID[::5])
    values=simulate(d.repeat(5,0),u.repeat(5,0),cmd.reshape(-1,60),sub=4)
    eps=raw["eps"].repeat(copies,0)[:,:40];sd=raw["sd"].repeat(copies,0)
    obs=b.quant(values.reshape(-1,5,40,2),eps[:,None],sd[:,None,None])
    check((obs[:,:,:36]==raw['h'][:,index].reshape(-1,1,36,2)).all(),"arrival history")
    return obs[:,:,36:].copy()
def prefix(tag,i,refresh=False):
    f=data.data_path(tag,i)
    idx=slice(None) if tag=="fit" else slice(None,None,data.N)
    raw=data.readpath(f)
    row=lambda k:raw[k][:,idx].reshape(-1,raw[k].shape[-1])
    d,c=row("d"),row("c")
    rep=len(c)//32
    if tag=='fit':post=callback(raw,idx)
    else:
        import b2_online as o
        post=o.receipts(tag,i)
    sd=raw['sd'].repeat(rep,0)
    step=raw['step'].repeat(rep)
    ap=lim.aligned.path(tag,i)
    with np.load(ap) as v:
        check(v['sig'][-2]==sha(f),"history")
        z=v["z"].copy()
    return d,c,z,step,sd,post

def datafile(tag,i):
    f=path(tag,i)
    import b2_refresh as ref
    label=[sha(ref.path(tag,i))] if tag!="fit" else []
    ids=np.array([*sig(),sha(data.data_path(tag,i)),sha(lim.aligned.path(tag,i)),sha(Path(ref.__file__)),*label])
    if f.exists():
        with np.load(f) as z:np.testing.assert_array_equal(z["sig"],ids)
        return None
    return f,ids,prefix(tag,i)
def forecast(d,c,z,menu):
    cap,enabled,u=lim.worlds(d,z,c)
    support=u[:,1:].contiguous()
    x,h=gpu.advance(d,support,c)
    check(float(abs(h-h[:,:1]).max())<.0005,"shared evidence")
    forecasts=gpu.predict(d,support,c,x,menu)[:,:,:,lim.CHANNELS]
    sensor=[]
    for i in range(5):
        cmd=c.clone()
        cmd[:,36:40]+=menu[:,i*5,:4]
        _,future=gpu.advance(d,support,cmd,360,400,x,c)
        sensor.append(future)
    return forecasts,t.stack(sensor,1)
def after(pred,predobs,sd,reported):
    n=len(pred)
    obs=predobs.flatten(0,1)
    likelihood=sm.evidence(obs,reported.flatten(0,1),sd.repeat_interleave(5,0)).view(n,5,-1)
    logw=sm.normalize(likelihood.flatten(0,1)).view(n,5,-1)
    w=logw.exp()
    # A separate mixture for each committed prefix; no peeking into any other real branch.
    values=pred.view(n,lim.Q,5,5,-1).transpose(1,2)
    mean=(w[:,:,:,None,None]*values).sum(2)
    base=t.bmm(w,pred[:,:,0])
    sigma=((w[:,:,:,None,None]*(values-mean[:,:,None]).square()).sum(2)).sqrt()
    centroid=predobs.mean(2)
    innovation=(reported-centroid)/sd[:,None,None]
    spread=predobs.std(2,correction=0)/sd[:,None,None]
    meta=t.cat([innovation.flatten(2).asinh(),spread.flatten(2).asinh(),
                (1/w.square().sum(-1,keepdim=True))/lim.Q,logw.amax(2,keepdim=True)],-1)
    return mean,base,sigma,meta,w

def validate(pred,sim,sd,reported):
    vals=after(pred,sim,sd,reported)
    alt=reported.clone();alt[:,1:]=alt[:,1:]+4
    new=after(pred,sim,sd,alt)
    for v,r in zip(vals,new):t.testing.assert_close(v[:,0],r[:,0],rtol=0,atol=0)
    t.testing.assert_close(vals[-1].sum(-1),t.ones_like(vals[-1][:,:,0]),atol=2e-4,rtol=2e-4)
@t.inference_mode()
def main(tags):
    verify();b.function();t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.15)
    lim.function();gpu.kernels()
    tasks=[(tag,i) for tag in tags for i in range(0,b.SPLITS[tag][1],32)]
    with ThreadPoolExecutor(int(os.getenv("AS_WORKERS",12))) as pool:
        for k,item in enumerate(pool.map(lambda a:datafile(*a),tasks)):
            if item is None:continue
            f,stamp,(d,c,z,step,sd,post)=item
            d,c,z,std,y=[gpu.tensor(x)for x in (d,c,z,sd,post)]
            pred,sim=forecast(d,c,z,gpu.tensor(b.actions(step)))
            if k==0:validate(pred,sim,std,y)
            u,base,sigma,meta,w=after(pred,sim,std,y)
            payload=dict(update=u,ref=base,sigma=sigma,innov=meta,weight=w,
                         measure=y,obs=sim,values=pred)
            pack={key:v.cpu().numpy() for key,v in payload.items()}
            check(all(np.isfinite(v).all() for v in pack.values()),"finite")
            save(f,sig=stamp,**pack)
            if k%24==0:print("conditional",k+1,len(tasks),flush=True)
    print("done",tags)
if __name__=="__main__":main(sys.argv[1:])
