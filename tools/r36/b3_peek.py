"""Privileged simulation controls to separate parameter error and continuation error.
Never exposed to executable estimators. Clairvoyant recourse uses actual simulated future noise."""
from common import *
import b2_plant as b,b2_fork as f,b2_virtual as virt,b3_roll as roll,b2_valuebase as v
import torch as t,sys
DIR=b.HOME/"privileged"
DIR.mkdir(exist_ok=True)
MODES=("ceilings","device","device4","clairvoyant")
def price(ctx,point,k,simulator):
    # All alternatives use the same observer state. Its observation interface is unchanged.
    mimic=virt.repeat(ctx,5)
    truth=virt.repeat(simulator,5)
    loc=point.repeat_interleave(5,0)
    action=t.arange(5,device=point.device).repeat(len(point))
    for j in range(k,12):
        if j>k:loc,action,_,_=f.control(mimic,loc,j)
        offset=mimic["step"]*point.new_tensor([0.,-1.,1.,-2.,2.])[action]
        y=f.apply(mimic,truth,j,offset)
    return y.reshape(-1,5,14)[:,:,v.IDX]
def experiment(inputs,mode):
    ctx,real,z=f.state(inputs)
    n=len(z)
    record=[]
    for k in range(12):
        z,default,_,_=f.control(ctx,z,k)
        if mode in ("device4","clairvoyant"):
            oracle=f.clone(real)
            if mode=="device4":oracle["eps"].zero_()
            sample=price(ctx,z,k,oracle)
        else:
            w=real["z"].float()
            if mode=="ceilings":
                p=z.clone();p[:,[2,13]]=w[:,[2,13]]
                w=p
            x=f.r.deterministic(ctx,w,360+20*k)
            raw,_=roll.run_virtual(ctx,z,k,x["z"],x["x"])
            sample=raw[:,0,:,:9].double()
        baseline=sample.gather(1,default[:,None,None].expand(-1,1,9))
        d=sample-baseline
        ok=(d[...,1:]<=0.).all(2)&(d[...,0]<-1.e-6)
        best=t.where(ok,d[...,0],t.inf).argmin(1)
        chosen=t.where(ok.any(1),best,default)
        diff=d.gather(1,chosen[:,None,None].expand(-1,1,9))[:,0]
        record.append((default,chosen,diff,baseline[:,0]))
        step=ctx["step"]*z.new_tensor([0.,-1.,1.,-2.,2.])[chosen]
        truth=f.apply(ctx,real,k,step)
    arrays={k:t.stack(a,1).cpu().numpy() for k,a in zip(("default","actions","forecast","baseline"),zip(*record))}
    arrays["truth"]=truth.cpu().numpy()
    arrays["fine"]=roll.integrate(inputs,arrays["actions"],arrays["truth"],ctx["y"].cpu().numpy())
    check(all(np.isfinite(z).all()for z in arrays.values()),"simulation")
    if mode=="clairvoyant":
        direct=arrays["baseline"]+arrays["forecast"]
        np.testing.assert_allclose(direct[:,:-1],arrays["baseline"][:,1:],atol=1.e-7,rtol=1.e-8)
        np.testing.assert_allclose(direct[:,-1],arrays["truth"][:,v.IDX],atol=1.e-7,rtol=1.e-8)
        check((arrays["forecast"]<=0.).all(),"nonpositive predicted change")
    return arrays
def src():return [*roll.src(),sha(Path(__file__))]
def path(tag,i,mode):return DIR/f"{tag}_{mode}_{i:05d}.npz"
def sig(tag,i,mode):return np.array([*src(),*f.stamp(tag,i),mode,sha(f.path(tag,i))])
@t.inference_mode()
def main(tag,mode,start,end,combine):
    verify();f.r.bm.setup(4101,.12)
    check(tag in ("dev","cal") and mode in MODES and 0<=start<end<=b.SPLITS[tag][1],"privileged diagnostic")
    tic=time.monotonic();jobs=[]
    for i in range(start,end,32):
        if path(tag,i,mode).exists():
            with np.load(path(tag,i,mode))as q:np.testing.assert_array_equal(q["sig"],sig(tag,i,mode))
        else:jobs.append(i)
    for j in range(0,len(jobs),combine):
        items=jobs[j:j+combine]
        inputs=tuple(np.concatenate(x)for x in zip(*[f.inputs(tag,i) for i in items]))
        allrows=experiment(inputs,mode)
        for ix,i in enumerate(items):
            rows={k:a[192*ix:192*(ix+1)] for k,a in allrows.items()}
            if mode=="clairvoyant":
                with np.load(f.path(tag,i))as q:
                    y=q['actual'][:,v.IDX]
                    np.testing.assert_allclose(y,rows["baseline"][:,0],atol=1.e-7,rtol=1.e-8)
                    np.testing.assert_allclose(y+rows["forecast"].sum(1),rows["truth"][:,v.IDX],atol=1.e-7,rtol=1.e-8)
                    check((rows["truth"][:,v.IDX]-y<=1.e-10).all(),"true dominance")
            save(path(tag,i,mode),sig=sig(tag,i,mode),**rows)
        print(tag,mode,items,round(time.monotonic()-tic,1),t.cuda.max_memory_allocated()//2**20,flush=True)
if __name__=="__main__":main(*sys.argv[1:3],*map(int,sys.argv[3:]))
