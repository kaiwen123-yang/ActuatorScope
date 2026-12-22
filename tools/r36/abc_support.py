"""ABC1S. Matched continuous perturbations, blind finite quadrature and fixed virtual probes."""
from common import *
import abc_plant as p, abc_probe as pr
import sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product

ROOT=p.BASE/"support"
ROOT.mkdir(exist_ok=True)
GROUPS={"fit":(370120,2048),"dev":(370121,1024),"new1":(370122,2048),"new2":(370123,2048)}
GRID=np.array(list(product([.75,1.,1.25],[.85,1.,1.15],[0,1,2])))
CENTER=int(np.flatnonzero((GRID==[1,1,0]).all(1))[0])
BS=16
def files(tag):return [ROOT/f"{tag}_{i:04d}.npz" for i in range(0,GROUPS[tag][1],BS)]
def source():return np.array([p.identity(),sha(Path(__file__)),sha(Path(pr.__file__))])
def perturb(params,factors):
    x=params.copy()
    x[...,1]*=factors[...,0]
    x[...,2]*=factors[...,1]
    x[...,12]+=factors[...,2]
    return x
def library(base):
    n=len(base)
    return perturb(np.broadcast_to(base[:,None],(n,27,32,16)),GRID[None,:,None,:])
def generate(job):
    tag,i=job
    f=files(tag)[i//BS];seed=GROUPS[tag][0]
    if f.exists():
        with np.load(f) as a:check(np.array_equal(a['sig'],source()),"stale support")
        return
    par,cmd,task=p.design(seed,i,BS)
    rng=np.random.default_rng([seed,i,137])
    factors=np.column_stack([rng.uniform(.625,1.375,BS),rng.uniform(.775,1.225,BS),rng.integers(3,size=BS)])
    select=rng.integers(32,size=BS)
    true=[]
    for world in (par,perturb(par,factors[:,None,:])):
        sim=p.simulate(world,cmd,4)
        true.append([v[np.arange(BS),select] for v in sim])
    h,x,extra,out=[np.stack(a,1) for a in zip(*true)]
    # The quadrature bank uses only the base design, never the hidden perturbation or its ID.
    bank=library(par)
    np.testing.assert_array_equal(bank[:,CENTER],par)
    flat=bank.reshape(-1,32,16);plans=cmd.repeat(27,0)
    hh,_,post,y=p.simulate(flat,plans,2)
    virtual=pr.query(flat,plans)
    shape=lambda v:v.reshape(BS,864,*v.shape[2:]).astype('f')
    check(np.isfinite(y).all() and np.isfinite(virtual).all(),"dynamics")
    save(f,sig=source(),seed=seed,par=par,cmd=cmd,task=task,factors=factors,select=select,h=h,out=out,
         extra=extra,bank=shape(hh),future=shape(y),probe=shape(virtual),post=shape(post))
def main(tags):
    verify();p.build()
    jobs=[(tag,i) for tag in tags for i in range(0,GROUPS[tag][1],BS)]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",18))) as pool:
        for k,f in enumerate(as_completed([pool.submit(generate,j) for j in jobs])):
            f.result()
            if k%10==0: print(k+1,len(jobs),flush=True)
    print("complete",tags,flush=True)
if __name__=="__main__":main(sys.argv[1:] or list(GROUPS))
