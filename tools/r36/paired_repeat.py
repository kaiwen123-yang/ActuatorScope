"""Freeze E20E and E25 and rerun only on new simulation roots. One family per process."""
from common import *
from concurrent.futures import ProcessPoolExecutor
import sys

def freeze(root,seed,modules):
    # Protocol and exact upstream code guard resumable shards. No edits to E20E / E25.
    root.mkdir(exist_ok=True,parents=True)
    spec={"seed":seed,"driver":sha(Path(__file__)),"source":{Path(v.__file__).name:sha(Path(v.__file__)) for v in modules}}
    file=root/"identity.json"
    if file.exists():check(json.loads(file.read_text())==spec,"driver mismatch")
    else:write(file,spec)

def launch_arm(i):
    import allocation as x
    x.SEED=367106;x.ROOT=RUN/"er/six/rep106"
    x.run_one(i)

def arm():
    import allocation as x
    x.SEED=367106;x.ROOT=RUN/"er/six/rep106"
    freeze(x.ROOT,x.SEED,[x,x.a,x.g,x.g.b])
    if sys.argv[1]=="arm":
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",16))) as pool:
            for i,_ in enumerate(pool.map(launch_arm,range(x.N))):
                if (i+1)%8==0:print("new parents",i+1,flush=True)
    # The original scorer uses a module-local report function. Only redirect its result name.
    def publish(name,**data):
        check(name=="e25" and data["seed"]==367106,"output")
        report("e25r",**data)
    x.report=publish
    x.score()

def new_block(j):
    import phase_check as x
    x.SEED=367009;x.ROOT=RUN/"er/uncertain20/rep009"
    x.generate(j)

def single():
    import phase_check as x
    x.SEED=367009;x.ROOT=RUN/"er/uncertain20/rep009"
    freeze(x.ROOT,x.SEED,[x,x.od,x.ac,x.o,x.uf])
    if sys.argv[1]=="make":
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14))) as pool:
            for i,_ in enumerate(pool.map(new_block,range(x.N//x.pd.BLOCK))):
                if (i+1)%8==0:print("teacher",i+1,flush=True)
    elif sys.argv[1]=="score":
        def publish(name,**data):
            check(name=="e20e" and data["seed"]==367009,"output")
            report("e20f",**data)
        x.report=publish
        x.score()
    else:x.run(int(sys.argv[1]))

if __name__=="__main__":
    verify()
    if sys.argv[1] in ("arm","arm_score"):arm()
    else:single()
