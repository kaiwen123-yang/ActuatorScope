"""New parents for two consecutive commitments in a single hypothetical motor."""
from base39 import *
import alias_data39 as lab
import clock_data39 as clock
import ray_data39 as bank
from alias_data39 import u,fit37,SPEC,K,SIGMA,UNIT
from jobs39 import job,run

D=OUT/"dual"
for directory in ("input","channel","decision","prefix","reply","truth","report","kernel"):
    (D/directory).mkdir(exist_ok=True,parents=True)
TASK=("advance","hold","reverse")
PILOT="dual_pilot"
CAL=tuple(f"dual_cal{j}"for j in range(6))
TEST=tuple(f"dual_eval{j:02d}"for j in range(12))
ALL=(PILOT,*CAL,*TEST)
SPEC[PILOT]=(3909099,64,160,"dual")
TASKS={PILOT:"hold"}
K[PILOT]="unknown"
for tags,start,m in ((CAL,3909100,2),(TEST,3909200,4)):
    for j,tag in enumerate(tags):
        K[tag]=u.KINDS[j%m]
        TASKS[tag]=TASK[j//m]
        SPEC[tag]=(start+j,512,160,"dual")
AMP=np.array([0.,.005,-.005,.015,-.015,.030,-.030])
SHAPE=np.array([0.,.5,1.,.5,-.5,-1.,-.5,0.])


def source():
    return {**lab.version(),**signed(__file__,clock.__file__,bank.__file__,fit37.__file__)}


def paths(tag):
    assert tag in ALL
    return [D/"input"/(tag+x)for x in (".seen.npz",".hidden.npz",".json")]


def cpaths(tag):
    return [D/"input"/(tag+x)for x in (".fit.npz",".fit.json")]


def generate(tag):
    z,cmd,goal,noise,amp=lab.make(tag)
    prev=np.repeat(cmd[:,0,:160],2,0)
    n=len(prev)
    state,full,g,_=lab.simulate(K[tag],z,prev)
    packet=u.basic.ref.receive(full,np.repeat(noise[:,:160],2,0))
    np.testing.assert_array_equal(packet[::2,:156],packet[1::2,:156])
    np.testing.assert_array_equal(packet[::2][amp==0.],packet[1::2][amp==0.])
    lead=.018+dict(advance=.010,hold=0.,reverse=-.014)[TASKS[tag]]*np.arange(8)
    tail=goal.astype("d")
    tail[:,:6]=lead[-1]+(tail[:,5:6]-lead[-1])*np.arange(1,7)/6.
    ref=np.column_stack([np.broadcast_to(lead,(len(goal),8)),tail])
    actions=lead+AMP[:,None]*SHAPE
    plan=np.broadcast_to(actions,(n,7,8))
    assert abs(actions).max()<.15 and abs(np.diff(actions,axis=1)).max()<.047
    assert abs(actions[:,0]-prev[0,-1]).max()<.047
    np.testing.assert_array_equal(actions[:,[0,-1]],np.broadcast_to(lead[[0,-1]],(7,2)))
    np.testing.assert_array_equal(plan[:,0,:],np.repeat(ref[:,:8],2,axis=0))
    visible,hidden,meta=paths(tag)
    save(visible,cmd=prev,packet=packet,ref=np.repeat(ref,2,axis=0),plan=plan)
    save(hidden,state=state,z=z,past=full[:,:,:6],noise=np.repeat(noise[:,160:188],2,axis=0),extra=amp)
    write(meta,dict(source=source(),spec=SPEC[tag],task=TASKS[tag],driver=K[tag],
                    view=sha(visible),label=sha(hidden),zero=int((amp==0.).sum())))
    print(tag,K[tag],TASKS[tag],len(amp),flush=True)


def get(tag,hidden=False):
    v,h,m=paths(tag)
    info=read(m)
    assert info["source"]==source() and info["spec"]==list(SPEC[tag])
    assert info["task"]==TASKS[tag] and info["driver"]==K[tag]
    path=h if hidden else v
    assert sha(path)==info["label" if hidden else "view"]
    return load(path)


def calibrate(tag):
    fit37.motor.setup()
    a=get(tag)
    n=len(a["cmd"])
    fit=fit37.calibration(a["cmd"][::2,:48],a["packet"][::2,:48])
    pack={"fit_"+k:np.repeat(w,2,0)for k,w in fit.items()if k in ("param","score","normalized","residual")}
    assert len(pack)==4 and all(len(x)==n for x in pack.values())
    target,record=cpaths(tag)
    save(target,**pack)
    write(record,dict(weights=sha(target),history=sha(paths(tag)[0]),source=source()))
    print(tag,n//2,flush=True)


def fit(tag):
    f,r=cpaths(tag)
    assert read(r)==dict(weights=sha(f),history=sha(paths(tag)[0]),source=source())
    return load(f)


def split():
    # Same early history census as F, adding timing and search records as well.
    prior=lab.probe.previous
    seen,insert=prior.all_prior()
    for k in prior.REF:
        z,cmd,_,_,noise,*_=u.basic.design(k)
        x=u.previous.simulate(u.previous.parameters(z,k,"standard")[::2],cmd[::2,:48])[1]
        insert(cmd[::2,:48],u.basic.ref.receive(x,noise[::2,:48]))
    for pat in ("*standard.npz","*vary.npz"):
        for f in sorted((prior.Q/"data").glob(pat)):
            a=load(f,"cmd","packet")
            insert(a["cmd"][::2],a["packet"][::2])
    for k in (u.PILOT,*u.ACTIVE):
        a=u.data(k)
        if k in u.EXAM:
            insert(a["cmd"][0,::2],a["packet"][0,::2])
        else:
            insert(a["cmd"][::4],a["packet"][::4])
    s=lab.sample
    for tags,getter in ((s.mem.TAGS,s.mem.data),(s.ALL,s.data),(clock.NAMES,clock.get),(bank.TAGS,bank.get)):
        for k in tags:
            a=getter(k)
            insert(a["cmd"][0,::2],a["packet"][0,::2])
    for k in (lab.probe.PILOT,*lab.probe.TAGS):
        a=lab.probe.view(k)
        insert(a["cmd"][0],a["packet"][0])
    for k in lab.ALL:
        a=lab.get(k)
        insert(a["cmd"][::2,0],a["packet"][::2,0])
    before=len(seen)
    assert before==212960+256+2048,before
    ledger={}
    for k in ALL:
        a=get(k)
        insert(a["cmd"][::2],a["packet"][::2])
        ledger[k]=dict(driver=K[k],task=TASKS[k],seed=SPEC[k][0],parents=SPEC[k][1],
                       data=sha(paths(k)[-1]),calibration=sha(cpaths(k)[-1]))
    assert len(seen)==before+9280
    write(D/"input/split.json",dict(groups=ledger,prior=before,new=len(seen)-before,
           pilot=64,calibration=3072,check=6144))
    print(before,len(seen)-before,flush=True)


def graph():
    for k in ALL:
        yield job(k,["dual_data39.py",k],paths(k),sources=[SRC/"alias_data39.py"])
    for k in ALL:
        yield job("fit_"+k,["dual_data39.py","fit",k],cpaths(k),deps=[k],pool="gpu")
    yield job("split",["dual_data39.py","split"],[D/"input/split.json"],deps=["fit_"+k for k in ALL])


if __name__=="__main__":
    name=sys.argv[1]
    if name=="queue":
        run("dualsplit",graph(),dict(cpu=5,gpu=1),reserve=10000,check="--check"in sys.argv)
    elif name=="fit":
        calibrate(sys.argv[2])
    elif name=="split":
        split()
    else:
        generate(name)
