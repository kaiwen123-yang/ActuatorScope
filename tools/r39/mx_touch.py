"""FX: the same pressure task as MX2, now with legal pre-load calibration.

Simulated 20 Hz; the nominal plane origin and absence of the disturbance before 0.9 s
are known. The actual stiffness, subsequent release and real pressure are hidden.
"""
from mx_tasks import *
from mx_policy import Pad
from mx_flow import result,Task,dep,verify,verify_graph
import json,csv

START=900
EARLY=250
PREPS=("passive","push","ease")
SENSOR=np.r_[np.full(6,.00010),np.full(6,.010)]
FIT=3994100
SELECT=3994101
FRESH=3994102
NFIT=2048
NSEL=384
NEVAL=96
JOBSZ=16
FILES=tuple(source_files())+("mx_tasks.py","mx_policy.py")

def conf(seed,i):
    q,_,d=plant.sample(seed,i)
    rng=np.random.default_rng([seed,i,125])
    k=rng.uniform(500.,1300.)
    w=rng.uniform(.18,.62)
    return q,d,k,w

def noise(seed,i):
    return np.random.default_rng([seed,i,665]).normal(size=(76,12))*SENSOR

def prefix(tr,action,noise_input,sub=2):
    # Prior pressure estimate uses the unchanged 900 N/m model for all three histories.
    arm=tr.arm(sub)
    ref=tr.target[:,3].copy()
    t=np.arange(START)
    offset=(0.,1.,-1.)[action]*.45*np.sin((t-EARLY)*np.pi/200.)
    ref[:START]+=np.where((t>EARLY)&(t<EARLY+400),offset,0.)
    ctrl=Pad(arm.geo,"feedback",ref,False,.9)
    xs=[];log=[];commands=[];flags=[];zs=[]
    # Observations at 0..850ms. The 900ms decision uses the upper estimate frozen at 850ms.
    for j,t in enumerate(range(0,START,PERIOD)):
        q=arm.x[12:18]+noise_input[j,:6]
        i=arm.x[24:30]+noise_input[j,6:]
        r,a,p=ctrl.load(q,i)
        depth=arm.geo.p0[2]-p[2]
        local=np.r_[q-arm.geo.q0,i-arm.geo.g0/plant.KT,ctrl.last-arm.geo.q0]
        xs.append(np.r_[local,depth,-r,ctrl.I,ref[t],a])
        u,flag,_=ctrl.act(t,q,i,None)
        commands.append(u)
        flags.append(int(flag))
        zs.append(arm.step(u,tr.e[t:t+PERIOD]))
    return np.array(xs),np.array(commands),arm,ctrl,np.concatenate(zs),sum(flags)

def control_trial(seed,i,action,k,sub=2):
    q,d,_,m=conf(seed,i)
    tr=schedule("pad",q,d,m,"handover",k)
    return tr,prefix(tr,action,noise(seed,i),sub)

def projection(x,stop=18):
    d=x[...,1:stop,18]
    force=x[...,1:stop,19]
    v=np.diff(x[...,:stop,18],axis=-1)/.05
    # Robust only to finite resolution: fall back to nominal when depths are tiny.
    d=np.maximum(d,0.)
    ridge=.00025**2*2.
    k=((d*(force-5.*v)).sum(-1)+ridge*900.)/((d*d).sum(-1)+ridge)
    return np.clip(k,450.,1450.)

def prepare(seed,i,k):
    xs=[];cmd=[];q,d,_,mass=conf(seed,i)
    tr=schedule("pad",q,d,mass,"handover",k)
    for j in range(3):
        x,u,*_=prefix(tr,j,noise(seed,i))
        xs.append(x)
        cmd.append(u)
    for j in (1,2):
        np.testing.assert_array_equal(xs[0][:6],xs[j][:6])
        np.testing.assert_array_equal(cmd[0][:6],cmd[j][:6])
    x=np.array(xs)
    return dict(x=x,q0=q,k=k,estimate=projection(x),initial=projection(x,6))

def test_grid(seed,i):
    if seed==FRESH:return (600.,900.,1200.)
    return (conf(seed,i)[2],)

def initial(seed,start,n,out):
    records=[]
    for i in range(start,start+n):
        for k in test_grid(seed,i):
            records.append(prepare(seed,i,k))
    d={k:np.stack([r[k] for r in records])for k in records[0]}
    assert np.isfinite(d["x"]).all()
    save(out/"samples.npz",**d)
    result(dict(parents=n,cases=len(records),seed=seed,prefixes=len(records)*3))

def read_samples(group):
    n={"fit":NFIT,"select":NSEL,"fresh":NEVAL}[group]
    arr=[]
    for i in range(0,n,JOBSZ):
        d=verify(DIR/"touch"/f"{group}{i}")
        with np.load(d/"samples.npz")as f:arr.append(dict(f))
    return {k:np.concatenate([r[k]for r in arr]) for k in arr[0]}

def plan():
    jobs={}
    for label,seed,n in (("fit",FIT,NFIT),("select",SELECT,NSEL),("fresh",FRESH,NEVAL)):
        for i in range(0,n,JOBSZ):
            jobs[label+str(i)]=Task("mx_touch.py",("generate",seed,i,JOBSZ),files=FILES)
    jobs["summary"]=Task("mx_touch.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    if sys.argv[1]=="generate":initial(*map(int,sys.argv[2:]),Path(os.environ["MX_OUT"]))
    else:
        rows=[json.loads((dep(k)/"result.json").read_text()) for k in json.loads(os.environ["MX_DEPS"])]
        result({str(seed):sum(r["prefixes"] for r in rows if r["seed"]==seed) for seed in (FIT,SELECT,FRESH)})
