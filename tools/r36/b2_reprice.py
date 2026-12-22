"""Hold executed references fixed and refine all 60 fork trajectories at double integration rate."""
from common import *
import b2_plant as b,b2_fork as f
from concurrent.futures import ProcessPoolExecutor
import sys
D=b.HOME/"reprice";D.mkdir(exist_ok=True)
def path(tag,i):return D/f"{tag}_{i:05d}.npz"
def run(job):
    tag,i=job
    dest=path(tag,i);stamp=np.array([*f.src(),sha(Path(__file__)),sha(f.path(tag,i))])
    if dest.exists():
        with np.load(dest) as q:np.testing.assert_array_equal(q["sig"],stamp)
        return
    d,z,c,_,_,step,_=f.inputs(tag,i)
    with np.load(f.path(tag,i)) as q:
        np.testing.assert_array_equal(q["sig"],f.stamp(tag,i))
        act=q["suffix"];nominal=q["actions"];y=q["response"];cost=q["actual"]
    n=len(d)
    ids=np.concatenate([nominal[:,None],act.reshape(n,60,12)],1)
    delta=np.array([0.,-1.,1.,-2.,2.])[ids]*step.astype('f')[:,None,None]
    charges=b.run(d,z,c,delta.repeat(2,2),sub=8)[2]
    allfine=charges[:,1:].reshape(n,12,5,14)
    np.testing.assert_array_equal(np.take_along_axis(allfine,nominal[:,:,None,None],axis=2)[:,:,0],np.broadcast_to(charges[:,0:1],(n,12,14)))
    save(dest,sig=stamp,baseline=charges[:,0],outcomes=allfine,delta_max=abs(allfine-y).max((0,1,2)))
def main(tags):
    verify();b.function()
    tasks=[(tag,i) for tag in tags for i in range(0,b.SPLITS[tag][1],32)]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",19))) as pool:
        for i,_ in enumerate(pool.map(run,tasks)):
            if i%8==0:print(i+1,len(tasks),flush=True)
    print("complete",tags)
if __name__=="__main__":main(sys.argv[1:])
