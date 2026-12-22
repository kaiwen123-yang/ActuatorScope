"""Task-conditional response sensitivity. Query side of a read-only candidate decoder."""
from common import *
import b2_plant as b,b2_data as data,b2_cuda as gpu,b2_features as feat,b2_align as align
from concurrent.futures import ThreadPoolExecutor
import sys
import torch as t
DIR=b.HOME/"response"
DIR.mkdir(exist_ok=True)
def path(tag,i):return DIR/f"{tag}_{i:05d}.npz"
def sig():return [*feat.signature(),*align.sig(),sha(Path(__file__))]
def inputs(job):
    tag,i=job
    f=path(tag,i)
    target=np.array([*sig(),sha(align.path(tag,i)),sha(feat.inv.path(tag,i)),sha(data.data_path(tag,i))])
    if f.exists():
        with np.load(f) as a:np.testing.assert_array_equal(a["sig"],target)
        return None
    z=data.readpath(data.data_path(tag,i))
    sl=slice(None) if tag=="fit" else slice(None,None,data.N)
    flat=lambda k:z[k][:,sl].reshape(-1,z[k].shape[-1])
    ix=slice(None) if tag=="fit" else slice(None,None,data.N)
    with np.load(feat.inv.path(tag,i)) as r,np.load(align.path(tag,i)) as a:
        d,c=flat('d'),flat('c')
        return f,target,d,c,a["z"],r["cov"][ix],z["step"].repeat(len(d)//32)
def response(d,c,z,cov,menu):
    width=cov.diagonal(dim1=1,dim2=2).clamp_min(1.e-9).sqrt()
    direction=cov/width[:,:,None]
    # Move along each column jointly, retaining correlations with the other physical quantities.
    world=(z[:,None]+t.cat([direction,-direction],1)).clamp(-1,1)
    x,_=gpu.advance(d,world,c)
    y=gpu.predict(d,world,c,x,menu)[:,:,:,:5]
    s=y.new_tensor([1.5,.08,.04,.05,.02])
    v=(y[:,:16]-y[:,16:])/s
    response=(v-v[:,:,:1]).asinh()
    # One candidate must never affect any other candidate's physical state.
    return response.permute(0,2,1,3).contiguous()
def main(tags):
    verify();gpu.kernels();t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.12)
    jobs=[(k,i) for k in tags for i in range(0,b.SPLITS[k][1],32)]
    with ThreadPoolExecutor(3) as pool:
        for k,item in enumerate(pool.map(inputs,jobs)):
            if item is None:continue
            f,target,d,c,z,cov,step=item
            dx=response(*[gpu.tensor(x) for x in (d,c,z,cov,b.actions(step))])
            check(bool(t.isfinite(dx).all()) and not bool(dx[:,0].abs().max()),"action effects")
            save(f,sig=target,response=dx.cpu().numpy().astype('e'))
            if k%32==0:print(k+1,len(jobs),flush=True)
    print('done',tags)
if __name__=="__main__":main(sys.argv[1:])
