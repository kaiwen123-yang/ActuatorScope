"""Offline physical secants for auxiliary counterfactual supervision. Training only."""
from common import *
import torch as t
import b2_plant as b,b2_data as data,b2_inverse as inv,b2_cuda as gpu
from concurrent.futures import ThreadPoolExecutor
DIR=b.HOME/"secants"
DIR.mkdir(exist_ok=True)
PLANS=[0,3,4,15,18,19,20,23,24]
COLUMNS=[0,1,2,3,4,11,12,13]
SCALE=[10.,.5,.25,.35,.15,20.,20.,1.]
def sig():return [*inv.source(),sha(Path(gpu.__file__)),sha(Path(__file__))]
def path(i):return DIR/f"fit_{i:05d}.npz"
def read(i):
    src=np.array([*sig(),sha(inv.path("fit",i)),sha(data.data_path("fit",i))])
    dest=path(i)
    if dest.exists():
        with np.load(dest) as v:np.testing.assert_array_equal(src,v["sig"])
        return None
    inp=data.readpath(data.data_path("fit",i))
    with np.load(inv.path("fit",i)) as a:
        np.testing.assert_array_equal(a["sig"],[*inv.source(),src[-1]])
        return dest,src,inp["d"].reshape(-1,13),inp["c"].reshape(-1,60),a["z8"],inp["step"].repeat(4)

def linearize(d,c,z,menu,eps=.025):
    e=t.eye(16,device=d.device)[None]*eps
    a=z[:,None]
    world=t.cat([a,(a+e).clamp_max(1.),(a-e).clamp_min(-1.)],1)
    width=(world[:,1:17]-world[:,17:]).diagonal(dim1=1,dim2=2)
    x,_=gpu.advance(d,world,c)
    y=gpu.predict(d,world,c,x,menu)
    y=y[:,:,:,COLUMNS]/d.new_tensor(SCALE)
    jac=(y[:,1:17]-y[:,17:])/width[...,None,None]
    return y[:,0].contiguous(),jac

@t.inference_mode()
def main():
    verify();gpu.kernels();t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.10)
    with ThreadPoolExecutor(2) as pool:
        for i,v in enumerate(pool.map(read,range(0,b.SPLITS["fit"][1],32))):
            if v is None:continue
            dest,s,d,c,z,step=v
            nominal,jac=linearize(*[gpu.tensor(x) for x in (d,c,z,b.actions(step,b.GRID[PLANS]))])
            j=jac.cpu().numpy().astype('e')
            check(np.isfinite(j).all() and (abs(j).sum()>0),"jacobian")
            save(dest,sig=s,y=nominal.cpu().numpy(),jac=j)
            if i%24==0:print("block",i+1,flush=True)
    print("complete")
if __name__=="__main__":main()
