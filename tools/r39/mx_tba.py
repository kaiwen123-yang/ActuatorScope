"""Early and persistent unknown opposing loads. Only the simulator receives the load generator."""
from mx_tzdata import (F,ROOT,GROUP,COUNT,tag,Surrogate,pack,play,noise,material,moved,bound,
     np,plant,DIR,TOP,Task,verify,dep,result,export,Path,os,sys,json)
from mx_tasks import ramp
FILES=F+("mx_tba.py","mx_tzdata.py","mx_tzdrive.py","mx_tzcheck.py",
       TOP/"experiments/r39/tba_load.md",DIR/"tzdrive/summary/done.json")
def transform(tr,r,i,mode):
    rng=np.random.default_rng([r,i,984515])
    amp=rng.uniform(.35,2.40)
    t=np.arange(len(tr.e))
    if mode==0:
        on=int(rng.integers(10,430));time=int(rng.integers(120,460))
        off=on+time+int(rng.integers(110,790));decay=int(rng.integers(140,520))
        load=amp*(ramp(t,on,time)-ramp(t,off,decay))
    elif mode==1:
        # Crosses contact with an unknown nonzero preload, then retains some or all.
        off=int(rng.integers(1200,3100))
        load=amp*(1.-rng.uniform(0.,.85)*ramp(t,off,450))
    else:raise ValueError(mode)
    tr.e[:,1]+=load
    return tr,amp
def trajectory(r,i,h,mode,dose):
    tr,pr,g=material(r,i,"pad",h,"fit")
    if mode:tr,_=moved(tr,r,i)
    tr,amp=transform(tr,r,i,mode)
    factor=np.random.default_rng([r,i,2,891352]).uniform(.80,2.20)
    op=bound(play,noise=lambda *a,**kw:factor*noise(*a,**kw))
    ctrl=Surrogate(tr,r,i) if (i//8+mode)%2 else None
    d=op(tr,pr,g,r,i,dose,policy=ctrl)
    return {k:d[k]for k in ("x","prior","physics","y")},float(tr.e[0,3]),amp
def one(i):
    a=[];targets=[];loads=[]
    for mode in (0,1):
        b=[]
        for h in (0,1):
            c=[]
            for dose in (0.,.0016*(1. if (i//4+2)%2 else -1.)):
                d,z,k=trajectory(ROOT,i,h,mode,dose)
                c.append(d);targets.append(z);loads.append(k)
            v=pack(c)
            np.testing.assert_array_equal(v["x"][0,:4],v["x"][1,:4]);b.append(v)
        w=pack(b)
        np.testing.assert_array_equal(w["x"][0,:,:3],w["x"][1,:,:3]);a.append(w)
    assert len(set(targets))==len(set(loads))==1
    return pack(a),targets[0],loads[0]
def run(i,n=GROUP):
    cases,a,b=zip(*(one(j)for j in range(i,i+n)))
    z={k:v.astype("f") for k,v in pack(cases).items()}
    plant.robot.cache_clear()
    assert z["x"].shape==(n,2,2,2,76,98)and all(np.isfinite(x).all()for x in z.values())
    return z,a,b
def plan():
    q={tag(i):Task("mx_tba.py",(i,),files=FILES)for i in range(0,COUNT,GROUP)}
    q["summary"]=Task("mx_tba.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(i))/"result.json").read_text())for i in range(0,COUNT,GROUP)]
        result(dict(n=len(a)*GROUP,calls=len(a)*GROUP*8,min_N=min(v["low"]for v in a),max_N=max(v["high"]for v in a)))
    else:
        i=int(sys.argv[1]);z,k,amp=run(i)
        np.savez(out/"load.npz",**z,k=np.array(k))
        result(dict(i=i,low=min(amp),high=max(amp)))
