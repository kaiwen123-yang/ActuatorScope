"""ABC1. Fixed virtual queries, independent of the actual action menu and task continuation."""
from common import *
import abc_plant as p
from concurrent.futures import ProcessPoolExecutor
import sys
def query(par,cmd):
    # Virtual hold around the last historical command. Never read the future trajectory.
    fixed=np.zeros_like(cmd)
    fixed[:,:24]=cmd[:,:24];fixed[:,24:44]=fixed[:,23:24]
    fixed[:,44]=.04
    return p.simulate(par,fixed,2)[-1][:,:,[1,4,7],0]
def sig(f):return np.array([p.identity(),sha(f),sha(Path(__file__))])
def path(f):return p.BASE/"virtual"/(f.parent.name+"_"+f.name)
def block(f):
    dest=path(f);ids=sig(f)
    if dest.exists():
        with np.load(dest) as b:check(np.array_equal(b["sig"],ids),"old query")
        return
    with np.load(f) as a:
        check(a["source"]==p.identity(),"plant")
        y=query(a["p"],a["command"])
        save(dest,sig=ids,probe=y.astype(np.float32))
if __name__=="__main__":
    verify();p.build()
    (p.BASE/"virtual").mkdir(exist_ok=True)
    files=[f for tag in sys.argv[1:] for f in p.blocks(tag)]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",18))) as pool:
        for i,_ in enumerate(pool.map(block,files)):
            if i%16==0:print("queries",i,len(files),flush=True)
    print("ready",len(files))
