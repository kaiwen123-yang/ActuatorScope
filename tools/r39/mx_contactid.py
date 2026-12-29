"""Simulation counterexample: equal net actions at different unknown preload/contact origins."""
from mx_touch import *
import itertools
import csv,json

LEARN_ID=3996100
TEST_ID=3996101
N_ID=96
N_FIT=1536
SIZE_ID=16
LOADS=(.40,1.60)
KS=(600.,900.,1200.)
NAMES=("build","press","release","small")
AMPS=(0.,2.2,-2.2,-.80)  # positive here pushes down
TIMES=np.arange(START)
SHAPE=ramp(TIMES,100,100)*(1.-ramp(TIMES,400,100))
# Use an externally set task common to all policies. Preparation motion is counted.
PREF=ramp(TIMES,100,500)*1.6

def object_trial(seed,i,k,load,suffix,sub=2):
    q,d,_,m=conf(seed,i)
    tr=schedule("pad",q,d,m,suffix,k)
    tr.e[:,2]+=load/k
    tr.e[:,1]+=load
    tr.target[:,3]=2.
    return tr

def observe(tr,prep,noise_mat,sub=2):
    arm=tr.arm(sub);g=arm.geo
    last=g.q0
    # Task-space waveform preplanned at t=0. Always leave built-in servo feedback enabled.
    step=g.inv[:,2]/900.+COMPLIANCE*g.J0[2]
    waveform=PREF+AMPS[prep]*SHAPE
    cmd=[];a=[];x=[];limited=0
    for t in range(0,START,50):
        j=t//50
        q=arm.x[12:18]+noise_mat[j,:6]
        amps=arm.x[24:30]+noise_mat[j,6:]
        _,gravity,_,J,p=g.terms(q)
        depth=g.p0[2]-p[2]
        net=J[2]@(gravity-plant.KT*amps)/(J[2]@J[2]+1.e-6)
        x.append(np.r_[q-g.q0,amps-g.g0/plant.KT,last-g.q0,depth,net,J[2],waveform[t]])
        u,hit=clip_command(g.q0-step*waveform[t],last,g.q0)
        limited+=hit
        z=arm.step(u,tr.e[t:t+50])
        a.append(z)
        cmd.append(u);last=u
    y=np.concatenate(a)
    return np.array(x),np.array(cmd),arm,y,limited

def many(seed,i,stiff,load):
    obs=[];minima=[];detached=[];params=[];errors=[]
    for j in range(len(NAMES)):
        tr=object_trial(seed,i,stiff,load,"handover")
        a,u,arm,z,n=observe(tr,j,noise(seed,i))
        minima.append(z[:,58].min())
        detached.append(np.sum(z[:,50]<1e-7))
        obs.append(a)
        params.append([stiff,load])
        errors.append(rms(z[:,50]-2.))
    return dict(x=np.array(obs),low=np.array(minima),off=np.array(detached),
                teacher=np.array(params),q0=tr.q0,pre_error=np.array(errors))

def generate(seed,start,n,out):
    samples=[];differences=[]
    for i in range(start,start+n):
        if seed==LEARN_ID:
            rng=np.random.default_rng([seed,i,991])
            k=rng.uniform(550.,1250.)
            # Multiple physical explanations for each task. Match noise and initial net force.
            scenarios=[(k,rng.uniform(.2,.8),rng.uniform(1.2,1.8))]
        else:scenarios=[(k,*LOADS)for k in KS]
        for k,l0,l1 in scenarios:
            x,y=[many(seed,i,k,l)for l in (l0,l1)]
            # Once the surface releases, pressure saturation can separate the two mechanisms.
            for j,name in enumerate(NAMES):
                delta=abs(x["x"][j]-y["x"][j])
                equal_contact=min(x["low"][j],y["low"][j])>0.
                if equal_contact:assert np.max(delta)<1.e-7
                differences.append(dict(parent=i,k=k,prep=name,continuous=int(equal_contact),
                    equal=int(np.max(delta[:,:12])<=1.e-8),q_mrad=1000*np.max(delta[:,:6]),
                    amp_A=np.max(delta[:,6:12]),low1=x["low"][j],low2=y["low"][j],
                    ms1=x["off"][j],ms2=y["off"][j]))
            samples.extend([x,y])
    save(out/"data.npz",**{k:np.stack([r[k]for r in samples]) for k in samples[0]})
    export(out/"ambiguity.csv",differences)
    result(dict(seed=seed,parents=n,labels=len(samples),rollouts=len(samples)*len(NAMES)))

def data(scope):
    n=N_FIT if scope=="fit" else N_ID
    parts=[]
    for i in range(0,n,SIZE_ID):
        with np.load(verify(DIR/"contactid"/f"{scope}{i}")/"data.npz") as z:parts.append(dict(z))
    return {k:np.concatenate([d[k] for d in parts])for k in parts[0]}

def plan():
    tasks={}
    for tag,seed,n in (("fit",LEARN_ID,N_FIT),("dev",TEST_ID,N_ID)):
        for i in range(0,n,SIZE_ID):
            tasks[tag+str(i)]=Task("mx_contactid.py",("input",seed,i),files=FILES+("mx_touch.py",))
    tasks["summary"]=Task("mx_contactid.py",("summary",),tuple(tasks))
    return tasks

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="input":generate(int(sys.argv[2]),int(sys.argv[3]),SIZE_ID,out)
    else:
        a=[]
        for k in json.loads(os.environ["MX_DEPS"]):
            if k.startswith("dev"):
                with (dep(k)/"ambiguity.csv").open()as f:a.extend(list(csv.DictReader(f)))
        items=[]
        for m in NAMES:
            x=[v for v in a if v["prep"]==m]
            col=lambda key:np.array([float(r[key]) for r in x])
            items.append(dict(prep=m,parents=N_ID,pairs=len(x),continuous=int(col("continuous").sum()),
              same=int(col("equal").sum()),any_release=int(((col("ms1")+col("ms2"))>0).sum()),
              max_angle_mrad=max(col("q_mrad")),max_current_A=max(col("amp_A"))))
        export(out/"indistinguishable.csv",items)
        result(dict(training=N_FIT*8,development=N_ID*24))
