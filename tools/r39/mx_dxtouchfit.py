"""Train six contact observers with three initializations on identical data and locked end steps."""
from dx_touchlearn import *
def validate():
    # Exact construction of tare from two centered legal input channels, not from shaft labels.
    worst=0.
    for split in TOUCH:
        for key in blocks(split):
            with np.load(verify(DIR/"dxtouch"/key,False)/"legal.npz")as d:
                v=d["x"][:,:,0,NREAD+34:NREAD+40]
                worst=max(worst,float(np.max(abs(v))))
    assert worst<9.99
    e=0.
    for i in range(8):
        seed=TOUCH["train"][0];shared,strength,law=motion_info(seed,i,"train")
        tr=trial(seed,i,law,"linear",shared=shared,strength=strength)
        with np.load(verify(DIR/"dxtouch/train0",False)/"legal.npz")as d:
            t=d["prior"][i,0,0,8:14]-d["x"][i,0,0,NREAD+34:NREAD+40]*PHYS_SCALE[34:40]
            e=max(e,float(abs(t-tr["ref"]["amp0"]*plant.KT).max()))
    assert e<1.e-5
    result(dict(checked=8,tare_peak=worst,tare_error=e))

def plan():
    verify_graph("dxtouch",True)
    jobs={"tare":Task("mx_dxtouchfit.py",("tare",),files=TOUCHFILES)}
    for s in NET_SEEDS:
        for k in NETS:
            jobs[f"{k}_{s}"]=Task("mx_dxtouchfit.py",(k,s),("tare",),gpu=5600)
    jobs["summary"]=Task("mx_dxtouchfit.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1]
    if k=="tare":validate()
    elif k=="summary":
        train=[json.loads((dep(g)/"result.json").read_text())for g in json.loads(os.environ["MX_DEPS"])if g!="tare"]
        assert len(train)==len(NETS)*len(NET_SEEDS)and all(v["steps"]==TRAIN_STEPS for v in train)
        result(dict(tare=json.loads((dep("tare")/"result.json").read_text()),fits=train,seeds=NET_SEEDS,methods=NETS))
    else:train_touch(k,int(sys.argv[2]),Path(os.environ["MX_OUT"]))
