"""AS-R36ABC2. Local conditioning directions, paired virtual interventions, and evidence tokens."""
from common import *
import torch as t
import b2_plant as b,b2_data as data,b2_inverse as inv,b2_cuda as gpu
import sys
from concurrent.futures import ThreadPoolExecutor
DIR=b.HOME/"derived";DIR.mkdir(exist_ok=True)
def signature():return [*inv.source(),sha(Path(__file__)),sha(Path(gpu.__file__))]
def path(tag,i):return DIR/f"{tag}_{i:05d}.npz"

def features(d,c,y,sd,z,cov,r):
    n=len(d)
    check(z.shape==(n,16) and c.shape==(n,36),"only committed history")
    # GN posterior covariance times the i-th coordinate, normalized in that metric.
    # Gives the local minimum-information-cost perturbation of coordinate i.
    marginal=cov.diagonal(dim1=1,dim2=2).clamp_min(1.e-9).sqrt()
    axis=cov/marginal[:,:,None]
    cloud=(z[:,None]+t.cat([axis,-axis],1)).clamp(-1.,1.).contiguous()
    cmd=t.cat([c,c[:,-1:].expand(-1,24)],1).contiguous()
    state,h=gpu.advance(d,cloud,cmd)
    probes=d.new_zeros(n,5,24)
    probes[:,:,:2]=d.new_tensor([0.,.024,-.024,.125,-.125])[None,:,None]
    # Fixed artificial actions, never a score on the real task.
    pay=gpu.predict(d,cloud,cmd,state,probes)[:,:,:,:5]/d.new_tensor([12.,.5,.2,.32,.14])
    effects=(pay[:,:,1:]-pay[:,:,:1]).flatten(2)
    diff=effects[:,:16]-effects[:,16:]
    score=(diff.square().mean(-1)+1.e-8).sqrt()
    norm=(sd**2+d.new_tensor(b.QUANT)**2/12)**.5
    e=(h-y[:,None])/norm[:,None,None]
    evidence=-2.5*t.log1p(e.square()/4)
    llr=evidence[:,:16]-evidence[:,16:]
    balance=llr.sum(-1).cumsum(2).sigmoid()
    dw=t.diff(balance,dim=2,prepend=balance.new_full((n,16,1),.5))
    local=t.cat([llr.asinh(),dw[...,None]*4,(dw*score[:,:,None])[...,None].asinh(),
                 ((h[:,:16]-h[:,16:])/norm[:,None,None]).asinh()],-1)
    lengths=axis.norm(dim=-1)
    meta=t.cat([z[:,:,None],marginal.log().clamp(-10,1)[...,None],lengths[...,None],
                score.log1p()[...,None],diff.asinh()],-1)
    # Static device scales cannot depend on future data.
    dx=d/d.new_tensor([.0012,.006,125.,.27,.62,20.,.2,1100.,250.,2.,.07,3.,1.])
    one=t.arange(36,device=c.device)
    e0=(one>=24).float().expand(n,-1)
    token=t.cat([c[...,None]/.04,y/d.new_tensor([.06,1.]),
                t.diff(y,dim=1,prepend=t.zeros_like(y[:,:1]))/d.new_tensor([.01,.5]),
                r.asinh(),e0[...,None],(sd/d.new_tensor([.001,.03]))[:,None].expand(-1,36,-1),
                dx[:,None].expand(-1,36,-1)],-1)
    check(token.shape==(n,36,23) and meta.shape==(n,16,24) and local.shape==(n,16,36,6),"features")
    return token,meta,local

def inputs(pair):
    tag,i=pair
    sig=np.array([*signature(),sha(data.data_path(tag,i)),sha(inv.path(tag,i))])
    f=path(tag,i)
    if f.exists():
        with np.load(f) as a:np.testing.assert_array_equal(sig,a["sig"])
        return None
    d,c,h,sd=inv.batch(tag,i)
    with np.load(inv.path(tag,i)) as z:
        np.testing.assert_array_equal(z["sig"],np.array([*inv.source(),sig[-2]]))
        bundle=(d,c[:,:36],h,sd,z["z8"],z["cov"],z["r"])
    return f,sig,bundle

@t.inference_mode()
def main(tags):
    verify();gpu.kernels()
    t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.12)
    t.backends.cuda.matmul.allow_tf32=False
    jobs=[(tag,i) for tag in tags for i in range(0,b.SPLITS[tag][1],32)]
    with ThreadPoolExecutor(3) as pool:
        for k,values in enumerate(pool.map(inputs,jobs)):
            if values is None:continue
            f,sig,bundle=values
            args=[gpu.tensor(x) for x in bundle]
            out=features(*args)
            arrays=[v.cpu().numpy().astype(np.float16) for v in out]
            check(all(np.isfinite(z).all() for z in arrays),"overflow")
            save(f,sig=sig,token=arrays[0],meta=arrays[1],local=arrays[2])
            if k%24==0:print("feature",k+1,len(jobs),t.cuda.max_memory_allocated()//2**20,flush=True)
    print("complete",tags)
if __name__=="__main__":main(sys.argv[1:])
