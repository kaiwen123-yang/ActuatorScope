"""Locked view of passive 25-plan predictions, no response labels in the pricing function."""
from common import *
import b2_plant as b,b2_data as data,b2_inverse as inv,b2_cuda as gpu,b2_model as net,b2_sample as sm,b2_features as feat
import torch as t
import sys
DIR=b.HOME/"passive"
DIR.mkdir(exist_ok=True)
NAMES=("cleanIS","robustIS","direct","center")
BURDEN=[1,2,3,4,6,7,8,9]
def source():return [*net.signature(),sha(Path(sm.__file__)),sha(Path(__file__))]
def views(tag,i):
    return sm.device_views(tag,i,np.arange(0,32*6*data.N,data.N))
def control_grid(step):
    grid=step.new_tensor(b.GRID)
    m=step.new_zeros(len(step),len(grid),24)
    m[:,:,:2]=step[:,None,None]*grid[None,:,0,None]
    m[:,:,4:6]=step[:,None,None]*grid[None,:,1,None]
    return m

def summarize(yy,logp):
    # delta and risk relative to doing exactly the same thing through the cut, then baseline.
    p=logp.exp()
    d=yy-yy[:,:,:1]
    r=d[:,:,:,BURDEN]
    mask=(r>1.e-7).any(3)
    dy=(p[:,:,None,None]*d[:,:,:,:12]).sum(1)
    sq=(p[:,:,None,None]*d[:,:,:,:12].square()).sum(1)
    std=(sq-dy.square()).clamp_min(0).sqrt()
    risk=(mask*p[:,:,None]).sum(1)
    return t.cat([dy,std,risk[:,:,None]],2)
def center(ctx,z):
    z=z[:,None,:].contiguous()
    x,_=gpu.advance(ctx["d"],z,ctx["c"])
    return gpu.predict(ctx["d"],z,ctx["c"],x,control_grid(ctx["step"]))
def common_physics(ctx,law,count,seed):
    direct=law is not None
    samples,m,x,w,y,ratio=sm.posterior(ctx,law,count,seed)
    xx=ctx["d"];c=ctx["c"];menu=control_grid(ctx["step"])
    # x and y were generated under the actual history. No task command in this update.
    robust=sm.normalize(sm.evidence(gpu.advance(xx,samples,c)[1],ctx["y"],ctx["sd"],True)+ratio)
    metrics=gpu.predict(xx,samples,c,x,menu)
    result={};extra={}
    for name,lp in (("cleanIS",w),("robustIS",robust)):
        result[name]=summarize(metrics,lp)
        extra[name]=1/lp.exp().square().sum(1)
    if direct:
        latent,m,x,raw,_,_=sm.posterior(ctx,law,count,seed,direct=True)
        metrics=gpu.predict(xx,latent,c,x,menu)
        result["direct"]=summarize(metrics,raw)
    return result,extra
def location(tag,s,mode,count):
    return DIR/f"{tag}_{s}_{mode}_{count}.npz"
def member(tag,mode,s,count,loader):
    f=location(tag,s,mode,count)
    deep=mode!="physical"
    inputs=[sha(data.data_path(tag,i)) for i in range(0,b.SPLITS[tag][1],32)]
    stamp=np.array([*source(),str(s),str(count),*inputs]+([sha(net.target(mode,s))] if deep else []))
    if f.exists():
        with np.load(f) as z:np.testing.assert_array_equal(z["sig"],stamp)
        return
    tic=time.monotonic()
    model=net.frozen(mode,s) if deep else None
    acc={}
    for i,ctx in enumerate(loader):
        law=model(*ctx["features"]) if deep else None
        out,ess=common_physics(ctx,law,count,seed=11213+17*i+s)
        if deep:
            point=center(ctx,model.moments(law))
            out["center"]=summarize(point,point.new_zeros(point.size(0),1))
            diag=t.cat([law[0].logsumexp(-1).exp(),model.moments(law)],1)
        else:diag=ctx["z"]
        for k,v in {**out,**{"ess_"+k:x for k,x in ess.items()},"diagnostic":diag}.items():
            acc.setdefault(k,[]).append(v.cpu().numpy())
    arrays={k:np.concatenate(v) for k,v in acc.items()}
    check(all(np.isfinite(v).all() for v in arrays.values()),"forecasts")
    save(f,sig=stamp,**arrays)
    print(tag,mode,s,count,"mean ESS",arrays["ess_cleanIS"].mean(),"score_seconds",round(time.monotonic()-tic,2),flush=True)
@t.inference_mode()
def main(tag,seed,count,modes):
    verify();net.setup(seed)
    check(seed in data.SEEDS and tag in b.SPLITS and count in (16,32,64,128,256,512),"configuration")
    # Preload immutable measurement features only; candidate truths are not part of the model API.
    loader=[views(tag,i) for i in range(0,b.SPLITS[tag][1],32)]
    for mode in modes:member(tag,mode,seed,count,loader)
if __name__=="__main__":main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
