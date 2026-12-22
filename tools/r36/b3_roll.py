"""Twelve independent, observation-causal decisions with endogenous feedback.
Virtual recourse uses a common GN2 controller from the current belief in all methods."""
from common import *
import b2_plant as b,b2_fork as f,b2_virtual as virt,b2_valuebase as vb,b2_cuda as gpu
import torch as t,sys
DIR=b.HOME/"closed"
DIR.mkdir(exist_ok=True)
def replicate(x,w):return virt.repeat(x,w)
def run_virtual(ctx,z,k,worlds,states,noise=None):
    n,w,_=worlds.shape
    check(set(ctx)=={"d","y","sd","reference","step","c"} and ctx["y"].shape==(n,36+2*k,2),"information boundary")
    # Every action obtains an identical controller belief but its own state and measurements.
    actor=replicate(ctx,w*5)
    twin=dict(device=worlds.reshape(n*w,1,16).repeat_interleave(5,0),
              state=states.reshape(n*w,1,19).repeat_interleave(5,0))
    prior=z.repeat_interleave(w*5,0)
    first=t.arange(5,device=z.device).repeat(n*w)
    zero=z.new_zeros(n*w*5,2,2)
    choices=[]
    for j in range(k,12):
        if j>k:prior,first,_,_=f.control(actor,prior,j)
        choices.append(first)
        shock=zero if noise is None else noise[:,:,2*j:2*j+2].reshape(n*w,2,2).repeat_interleave(5,0)
        virt.commit(actor,twin,j,first,shock)
    return virt.objective(twin["state"][:,0]).reshape(n,w,5,11),t.stack(choices,-1).reshape(n,w,5,-1)
def quadrature(ctx,z,k,w):
    loci,states,_,active,err=virt.proposals(ctx,z,k,w+1)
    return loci[:,1:].contiguous(),states[:,1:].contiguous(),active,err
def reference(ctx,z,k,w=1):
    at=360+20*k
    state=f.r.deterministic(ctx,z,at)
    return state["z"].expand(-1,w,-1),state["x"].expand(-1,w,-1),z.new_zeros(len(z)),z.new_zeros(len(z))
def relative(y,orig):
    return y-y.gather(2,orig[:,None,None,None].expand(-1,y.size(1),1,y.size(-1)))
def elect(price,orig):
    good=(price[:,:,1:9]<=1.e-8).all(-1)&(price[:,:,0]<-1.e-6)
    a=t.where(good,price[...,0],t.inf).argmin(1)
    return t.where(good.any(1),a,orig)
def choose(ctx,z,k,orig,mode):
    w=8
    if mode=="point":worlds,x,active,err=reference(ctx,z,k)
    elif mode in ("low","robust","avg"):
        worlds,x,active,err=quadrature(ctx,z,k,w)
        if mode=="low":worlds,x=worlds[:,:1],x[:,:1]
    else:raise ValueError(mode)
    y,moves=run_virtual(ctx,z,k,worlds,x)
    effect=relative(y,orig)
    val=effect.amax(1) if mode=="robust" else effect.mean(1)
    return elect(val,orig),val,active,err
def integrate(inputs,history,result,packets):
    d,z,c,sd,eps,step,_=inputs
    commands=np.array([0,-1,1,-2,2],float)[history]*step.astype('f')[:,None]
    offsets=commands[:,None].repeat(2,axis=-1)
    h,_,y,s=b.run(d,z,c,offsets,sub=4,feedback=True)
    np.testing.assert_allclose(y[:,0],result,rtol=1.e-8,atol=1.e-7)
    received=b.quant(np.concatenate([h,s[:,0]],1),eps,sd[:,None]).astype('f')
    np.testing.assert_array_equal(received,packets)
    return b.run(d,z,c,offsets,sub=8)[2][:,0]
def live(inputs,mode,cap=12,policy=choose):
    ctx,private,loc=f.state(inputs)
    n=len(loc);num=t.zeros(n,device="cuda",dtype=t.int64)
    record=[]
    for k in range(12):
        loc,original,_,_=f.control(ctx,loc,k)
        action,cost,act,err=policy(ctx,loc,k,original,mode)
        pick=t.where(num<cap,action,original)
        num=num+(pick!=original)
        delta=ctx["step"]*ctx["step"].new_tensor([0.,-1.,1.,-2.,2.])[pick]
        record.append((loc,original,pick,cost,act,err))
        truth=f.apply(ctx,private,k,delta)
    results={h:t.stack(values,1).cpu().numpy() for h,values in zip(
                    ("z","base","moves","price","active","err"),zip(*record))}
    results["truth"]=truth.cpu().numpy()
    results["packets"]=ctx["y"].cpu().numpy()
    check(all(np.isfinite(v).all()for v in results.values()),"nonfinite")
    check(results["err"].max()<5.e-4,"prefix equality")
    results["fine"]=integrate(inputs,results["moves"],results["truth"],results["packets"])
    return results
def path(tag,mode,cap,i):
    return DIR/f"{tag}_{mode}_{cap}_{i:05d}.npz"
def src():return [*virt.signature(),sha(Path(__file__))]
def sig(tag,i,mode,cap):
    return np.array([*src(),*f.stamp(tag,i),mode,str(cap)])
def overlap(tag,i,out,mode,cap):
    # Two independent execution routes must agree until an extra intervention.
    with np.load(f.path(tag,i)) as orig,np.load(virt.dest(tag,i,9)) as sh:
        np.testing.assert_array_equal(orig["sig"],f.stamp(tag,i))
        np.testing.assert_array_equal(sh["sig"],[*virt.signature(),"9",sha(f.path(tag,i))])
        pc=vb.candidates(sh["y"][...,:9].astype(float),orig["default"].astype(int))
        price=pc["uniform" if mode=="avg" else mode]
        a=vb.policy(price)
        t0=np.where(a<0,12,a//5)
        good=np.arange(12)[None]<=t0[:,None]
        np.testing.assert_allclose(out["price"][good][...,:9],price[good],atol=1.e-5,rtol=1.e-6)
        k=(out["moves"]!=out["base"])
        act=np.where(k.any(1),k.argmax(1)*5+out["moves"][np.arange(len(k)),k.argmax(1)],-1)
        np.testing.assert_array_equal(a,act)
        if cap==1:
            tape=np.where((a<0)[:,None],orig["actions"],orig["suffix"][np.arange(len(a)),a//5,a%5])
            np.testing.assert_array_equal(tape,out["moves"])
            actual=np.where((a<0)[:,None],orig["actual"],orig["response"][np.arange(len(a)),a//5,a%5])
            np.testing.assert_allclose(actual,out["truth"],rtol=1.e-8,atol=1.e-7)
@t.inference_mode()
def batch(tag,mode,cap,start,end,stride,combine):
    verify();f.r.bm.setup(4101,.24)
    check(tag in ("pilot","dev","cal") and 0<=start<end<=b.SPLITS[tag][1] and stride%32==0 and 1<=cap<=12,"scope")
    tic=time.monotonic()
    jobs=[]
    for i in range(start,end,stride):
        item=path(tag,mode,cap,i)
        if item.exists():
            with np.load(item) as a:np.testing.assert_array_equal(a["sig"],sig(tag,i,mode,cap))
        else:jobs.append(i)
    for j in range(0,len(jobs),combine):
        bunch=jobs[j:j+combine]
        sample=tuple(np.concatenate(rows)for rows in zip(*[f.inputs(tag,i)for i in bunch]))
        tt=time.monotonic()
        out=live(sample,mode,cap)
        speed=time.monotonic()-tt
        for ix,i in enumerate(bunch):
            y={key:a[192*ix:192*(ix+1)] for key,a in out.items()}
            if tag in ("dev","cal"):overlap(tag,i,y,mode,cap)
            save(path(tag,mode,cap,i),sig=sig(tag,i,mode,cap),**y)
        print(tag,mode,cap,bunch,round(time.monotonic()-tic,2),round(speed,3),
           t.cuda.max_memory_allocated()//2**20,int((out["moves"]!=out["base"]).sum()),flush=True)
if __name__=="__main__":batch(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
