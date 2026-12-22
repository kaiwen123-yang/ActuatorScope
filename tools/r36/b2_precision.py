"""Re-price unchanged actions at finer steps. Blind to controller internals."""
from common import *
import b2_data as data,b2_plant as b
from concurrent.futures import ProcessPoolExecutor
import sys
DIR=b.HOME/"verification"
DIR.mkdir(exist_ok=True)
def location(tag,i):return DIR/f"{tag}_{i:05d}.npz"
def run(job):
    tag,i=job;file=data.data_path(tag,i)
    f=location(tag,i)
    stamp=np.array([*data.sig(),sha(Path(__file__)),sha(file)])
    if f.exists():
        with np.load(f) as a:np.testing.assert_array_equal(a["sig"],stamp)
        return
    src=data.readpath(file)
    flat=lambda k:src[k][:,::data.N].reshape(-1,src[k].shape[-1])
    d,u,c=map(flat,("d","z","c"))
    step=src["step"].repeat(6)
    y=b.run(d,u,c,b.actions(step),sub=8)[2]
    original=src["y"][:,::data.N].reshape(-1,25,14)
    save(f,sig=stamp,metrics=y,maximum=abs(original-y).max((0,1)))
def load(tag):
    tables=[]
    for i in range(0,b.SPLITS[tag][1],32):
        with np.load(location(tag,i)) as z:
            np.testing.assert_array_equal(z["sig"],[*data.sig(),sha(Path(__file__)),sha(data.data_path(tag,i))])
            tables.append(z["metrics"])
    return np.concatenate(tables)
def generate(tags):
    verify();b.function()
    jobs=[(tag,i) for tag in tags for i in range(0,b.SPLITS[tag][1],32)]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",19))) as pool:
        for i,_ in enumerate(pool.map(run,jobs)):
            if i%16==0:print("refined",i+1,len(jobs),flush=True)
    print("ready",tags)
if __name__=="__main__":generate(sys.argv[1:])
