"""Offline substitutions on DX82. Inspect lost opportunities while keeping actions and simulator scoring paired."""
from mx_jxbridge import *
from dx_pressfast import exact_motor,snapshot
from dx_replan import adapted_shift
from dx_multinoise import NOISE
from dx_hnoise import with_noise
from jx_control import candidates,offer
from itertools import product
from dx_switch import PilotSwitch
from dx_temporal import LoadDependent
from dx_jointmodel import drive_switch
PARTS=tuple(product((0,1),repeat=3))
KEYS=tuple("p%dm%dx%d"%k for k in PARTS)+("known_pre_noise","exact_plant_dx82")
P_FILES=tuple(dict.fromkeys(BR_FILES+("mx_jxbridge.py",DIR/"jxbridge/summary/done.json")))

def exposed(sample,models):
    tr,z,j,sign=sample
    env=LoadDependent(tr,drive_switch(tr,0.),2)
    agent=PilotSwitch(tr["d"]["q"],tr["geo"],tr["tape"],z,j,models[0],False,"positive",False)
    prefix=[]
    try:
        for n in range(20):
            y=env.sensed(n)
            if not n:agent.start_step(y,tr["d"]["m0"],sign)
            u,_,_,_=agent.step(n,y);prefix.append(u)
            env.advance(n,u)
        measured=snapshot(tr["sim"]).copy()
        params=exact_motor(tr["sim"]).copy()
    finally:env.reset_parameters()
    return params,tr["real"][0,2:9].copy(),measured,np.stack(prefix)

def prepare(i,out):
    models,fn,slope=direction_programs()
    sample=sw_sample(MN_SEED,i)
    origin,off,adj,common=control_origin(sample,models[0],"positive")
    actual,plane,state,prefix=exposed(sample,models)
    np.testing.assert_array_equal(prefix,common)
    rows=[];times=[];gain=JOINT_FACTORS[i//12]
    reference=np.load(verify(DIR/"jxbridge"/f"d{i}")/"planned.npz")["bank"][i//12,2]
    for a,b,c in PARTS:
        args=list(origin["inputs"])
        if a:args[0]=actual
        if b:args[1]=plane
        if c:args[-1]=state
        m=dict(origin,inputs=tuple(args))
        worlds=candidates((m,off,adj),fn,slope,gain)
        acts,info=offer(worlds,("stack",))
        rows.append(acts["stack"]);times.append(info["stack"])
    np.testing.assert_array_equal(rows[0],reference)
    # Last factorial cell already has privileged parameters. Give only the pre-edit packet noise
    # and exactly the same design perturbations as DX82 to diagnose residual inner-loop mismatch.
    equal=adapted_shift(m,off,adj,fn,gain,slope)
    scenes=worlds_mn(MN_SEED,i,False)
    worlds=[with_noise(equal,w[0]["noise"][20:64])for w in scenes]
    acts,info=offer(worlds,("stack",))
    rows.append(acts["stack"]);times.append(info["stack"])
    rows.append(np.load(verify(DIR/"dxmultinoise"/f"d{i}")/"decision.npz")["edit"][5])
    assert not np.any(np.stack(rows)[:,:5])
    save(out/"menu.npz",choices=np.stack(rows),details=np.array(times))
    result(dict(i=i,models=len(rows),known_gain=True))

def measure(i,out):
    m=direction_programs()[0]
    menu=np.load(dep(f"d{i}")/"menu.npz")["choices"]
    archived=np.load(verify(DIR/"dxmultinoise"/f"t{i}")/"scores.npz")["y"]
    results=[];calls=0;gap=[]
    for k,w in enumerate(worlds_mn(MN_SEED,i,True)):
        for j,sub in enumerate((2,4)):
            r=[];memo={};gain=JOINT_FACTORS[i//12]
            base,pre,_=run_mn(w,m,gain,np.zeros((44,6)),sub)
            gap.append(abs(base-archived[k,j,0]).max());calls+=1
            for edit in menu:
                token=edit.tobytes()
                if abs(edit).max()<=1.e-10:r.append(base.copy());continue
                if token not in memo:
                    v,wire,_=run_mn(w,m,gain,edit,sub);calls+=1
                    np.testing.assert_array_equal(pre,wire);memo[token]=v
                r.append(memo[token])
            gap.append(abs(r[-1]-archived[k,j,6]).max())
            results.append([base,*r])
    assert max(gap)<1.e-10
    save(out/"feedback.npz",y=np.array(results).reshape(2,2,len(menu)+1,40))
    result(dict(i=i,calls=calls,parity=float(max(gap))))
def finish_parts(out):
    data=np.stack([np.load(dep(f"v{i}")/"feedback.npz")["y"]for i in range(MN_N)])
    base=data[:,:,:,0];report=[];overall=[];tests=[];comparisons=[]
    for j,k in enumerate(KEYS):
        y=data[:,:,:,1+j];delta=y-base
        flags=joint_contact(y,base)
        task=flags["task"].all(2);passes=flags["joint"].all(2)
        over=flags["burden"].any(2);gross=flags["over5"].any(2)
        report.append(dict(method=k,n=len(y),conditions=passes.size,task=int(task.sum()),joint=int(passes.sum()),
               repeat=int(passes.all(1).sum()),large=int((passes&(delta[...,1]<-.01).all(2)).sum()),
               burden=int(over.sum()),over5=int(gross.sum()),slide_gain_N=-delta[...,1].mean()))
        overall.append(np.column_stack((task.mean(1),passes.mean(1),passes.all(1),over.mean(1),delta[...,1].mean((1,2)))))
    assert report[0]["joint"]==1 and report[-1]["joint"]==40
    v=np.stack(overall)
    for j,key in enumerate(("motor","material","initial")):
        mask=np.array(PARTS)[:,j]==1
        tests.append((key,v[:8][mask].mean(0)-v[:8][~mask].mean(0)))
    for k,j in ((8,7),(9,8),(9,7),(7,0)):tests.append((KEYS[k]+"_vs_"+KEYS[j],v[k]-v[j]))
    for key,d in tests:
        for m,col in enumerate(("task","joint","repeat","burden","slide_N")):
            x=d[:,m]
            e=student.ppf(1.-.025/(5*len(tests)),len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
            comparisons.append(dict(difference=key,metric=col,n=len(x),delta=x.mean(),lo=x.mean()-e,hi=x.mean()+e))
    export(out/"scores.csv",report);export(out/"effects.csv",comparisons)
    meta=[json.loads((dep(f"v{i}")/"result.json").read_text())for i in range(MN_N)]
    result(dict(n=MN_N,seed=MN_SEED,diagnostic=True,tests=len(comparisons),trials=sum(t["calls"]for t in meta),
        max_error=max(t["parity"]for t in meta)))
def plan():
    verify_graph("jxbridge",True)
    jobs={f"d{i}":Task("mx_jxparts.py",("design",i),files=P_FILES+
                      (DIR/"jxbridge"/f"d{i}"/"done.json",DIR/"dxmultinoise"/f"d{i}"/"done.json"))for i in range(MN_N)}
    for i in range(MN_N):jobs[f"v{i}"]=Task("mx_jxparts.py",("verify",i),(f"d{i}",),
                         files=(DIR/"dxmultinoise"/f"t{i}"/"done.json",))
    jobs["summary"]=Task("mx_jxparts.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":finish_parts(out)
    elif key=="design":prepare(int(sys.argv[2]),out)
    else:measure(int(sys.argv[2]),out)
