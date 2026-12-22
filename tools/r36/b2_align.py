"""Extra multi-start reference for paired training histories. Never select on teacher outcomes."""
from common import *
import b2_plant as b,b2_data as data,b2_inverse as inv,b2_points as point
import sys
from concurrent.futures import ProcessPoolExecutor
DIR=b.HOME/"alignment"
DIR.mkdir(exist_ok=True)
def sig():return [*point.sig(),sha(Path(__file__))]
def path(tag,i):return DIR/f"{tag}_{i:05d}.npz"
def block(job):
    tag,i=job;f=path(tag,i)
    stamp=np.array([*sig(),sha(data.data_path(tag,i)),sha(inv.path(tag,i))])
    if f.exists():
        with np.load(f) as v:np.testing.assert_array_equal(v["sig"],stamp)
        return
    d,c,y,sd=inv.batch(tag,i)
    if tag=='fit':
        with np.load(inv.path(tag,i)) as v:
            z,val,origin=point.solve(d,c,y,sd,v["z8"].astype(float),v["val8"].astype(float))
        step=data.readpath(data.data_path(tag,i))["step"].repeat(4)
    else:
        # Use the identical first-stage reference in development and independent checks.
        with np.load(point.path(tag,i)) as v:
            np.testing.assert_array_equal(v["sig"],[*point.sig(),sha(inv.path(tag,i)),sha(data.data_path(tag,i))])
            z=v["models"][:,-1].astype(float)
            origin=v["choice"]
        d,c,y,sd=[x[::data.N] for x in (d,c,y,sd)]
        step=data.readpath(data.data_path(tag,i))["step"].repeat(6)
    z=z.astype('f')
    h,x,forecast,_=b.run(d,z,c,b.actions(step))
    save(f,sig=stamp,z=z,origin=origin,forecast=forecast,h=h.astype('f'),x=x.astype('f'))
def main(tags):
    verify();b.function()
    tasks=[(tag,i) for tag in tags for i in range(0,b.SPLITS[tag][1],32)]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",19))) as pool:
        for i,_ in enumerate(pool.map(block,tasks)):
            if i%12==0:print("aligned",i+1,len(tasks),flush=True)
    print("done",tags)
if __name__=="__main__":main(sys.argv[1:])
