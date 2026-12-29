"""Prequential matched information and two-world physical controls, on new development roots."""
import json
from scipy.stats import t as student
from dx_active import *
ROOT_A=4015201
A_N=96
A_GROUP=2
CANDIDATES=EVAL_SHAPES[:4]

def lock_a(first,out):
    W=nets(verify(DIR/"dxguard2/weights"))
    runs=[]
    for i in range(first,first+A_GROUP):
        for arm in VISIBLE:
            probe=int(arm!="natural")
            shared=common(ROOT_A,i,probe)
            for f in CANDIDATES:
                d,*_=prefix9(ROOT_A,i,f,probe,shared)
                geo=shared[0];co=compile_geo(d)
                proposal=options_a(d,geo,co,W,arm=="mute")
                runs.append(proposal)
            # switch and memory have identical histories by construction. Use the same action for both.
            runs.append(runs[-4])
        plant.robot.cache_clear()
        print(i,len(runs),flush=True)
    a=pack(runs)
    for k,v in a.items():assert np.isfinite(v).all()
    save(out/"planned.npz",**{k:v.reshape(A_GROUP,3,5,*v.shape[1:])for k,v in a.items()})
    result(dict(first=first,parents=A_GROUP,arms=VISIBLE,same_before_change=True,methods=TRACK))

def execute_a(first,out):
    actions=np.load(dep(f"p{first}")/"planned.npz")["action"]
    records=[];initial=[]
    for i in range(first,first+A_GROUP):
        for j,arm in enumerate(VISIBLE):
            p=int(arm!="natural")
            shared=common(ROOT_A,i,p)
            for k,f in enumerate(EVAL_SHAPES):
                ctx=prefix9(ROOT_A,i,f,p,shared)
                if k==0:memory=ctx[0]
                if f=="switch":
                    for a,b in memory.items():np.testing.assert_array_equal(b,ctx[0][a])
                a=np.concatenate([EMPTY[None],actions[i-first,j,k]])
                value=response_views(*ctx,a)
                records.append(value)
                initial.append(tail_metrics(ctx[3][:500],ctx[0]["prepare_goal"][:500]))
        plant.robot.cache_clear()
    y=np.stack(records).reshape(A_GROUP,3,5,2,len(TRACK)+1,4,25)
    # Mute and pulse share the exact closed-loop prefix and untouched baseline.
    np.testing.assert_array_equal(y[:,1,:,:,0],y[:,2,:,:,0])
    assert np.isfinite(y).all()
    save(out/"outcomes.npz",real=y,pre=np.stack(initial).reshape(A_GROUP,3,5,25))
    result(dict(first=first,n=len(records)))

def paired_rows(y):
    # y [i,probe,program,density,policy,window,value]
    pairs=[]
    def add(name,case,lhs,rhs,key):
        if key=="win":
            diff=lambda x:admissible(x-x[:,:,:1]).all(1).astype(float)
        elif key=="risk":
            diff=lambda x:((x-x[:,:,:1])[...,1:]>EPS).any((1,3,4)).astype(float)
        else:raise ValueError(key)
        l=diff(y[:,lhs[0],case])[:,TRACK.index(lhs[1])+1]
        r=diff(y[:,rhs[0],case])[:,TRACK.index(rhs[1])+1]
        pairs.append((name,case,key,l-r))
    for c in range(5):
        for key in ("win","risk"):
            for p in (0,1):
                for left,right in (("mixed2","physics2"),("mixed3","physics2"),("mixed2","sensor2"),
                                   ("mixed2","paired"),("mixed2","hard"),("early2","mixed2")):
                    add(f"{VISIBLE[p]}_{left}_minus_{right}",c,(p,left),(p,right),key)
            for left,right in ((1,0),(1,2)):
                add(f"{VISIBLE[left]}_minus_{VISIBLE[right]}_mixed2",c,(left,"mixed2"),(right,"mixed2"),key)
    rows=[]
    for name,c,key,d in pairs:
        r=student.ppf(1.-.025/len(pairs),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        rows.append(dict(contrast=name,law=EVAL_SHAPES[c],metric=key,parents=len(d),estimate=d.mean(),
                         lo=d.mean()-r,hi=d.mean()+r,plus=int(sum(d>0)),minus=int(sum(d<0))))
    return rows

def summarize_a(out):
    arrays=[dict(np.load(dep(f"x{i}")/"outcomes.npz"))for i in range(0,A_N,A_GROUP)]
    v=np.concatenate([a["real"]for a in arrays])
    pre=np.concatenate([a["pre"]for a in arrays])
    result_table=[]
    for j,name in enumerate(VISIBLE):
        lines=scores(v[:,j],TRACK)
        result_table.extend([dict(arm=name,**r)for r in lines])
    export(out/"controls.csv",result_table)
    # Probe cost and final admission relative to the unexcited baseline, including the 450ms preparation.
    table=[]
    for k,f in enumerate(EVAL_SHAPES):
        prep=pre[:,1,k]-pre[:,0,k]
        for arm in (0,1):
            for j,method in enumerate(("base",)+TRACK):
                actual0=v[:,arm,k,:,j]
                base0=v[:,0,k,:,0]
                delta=actual0-base0
                fair=admissible(delta).all(1)
                tail=-delta[:,:,2,0].mean()
                risk=(delta[...,1:]>EPS).any((1,2,3))
                table.append(dict(arm=VISIBLE[arm],law=f,method=method,n=A_N,all_vs_natural=int(fair.sum()),
                       burden_vs_natural=int(risk.sum()),gain_tail_mm=tail,gain_all_mm=-delta[:,:,3,0].mean(),
                       pulse_pre_task_delta_mm=prep[:,0].mean(),pulse_pre_current_peak_up=int((prep[:,13:19]>EPS).any(1).sum()),
                       pulse_pre_shaft_peak_up=int((prep[:,19:25]>EPS).any(1).sum())))
    export(out/"preparation.csv",table)
    contrast=paired_rows(v)
    export(out/"pairs.csv",contrast)
    result(dict(seed=ROOT_A,n=A_N,programs=EVAL_SHAPES,arms=VISIBLE,controls=TRACK,pairs=len(contrast),
                masking_ms=[250,300,350,400],density=[2,4],training=40401))

def plan():
    verify_graph("dxguard2",True)
    jobs={f"v{i}":Task("mx_dxactive.py",("check",i),files=ACTIVEFILES)for i in range(4)}
    tests=tuple(jobs)
    for i in range(0,A_N,A_GROUP):
        jobs[f"p{i}"]=Task("mx_dxactive.py",("lock",i),tests)
        jobs[f"x{i}"]=Task("mx_dxactive.py",("execute",i),(f"p{i}",))
    jobs["summary"]=Task("mx_dxactive.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    arg=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if arg=="check":result(dict(check=check_mute(4015200,int(sys.argv[2]),nets(verify(DIR/"dxguard2/weights")))))
    elif arg=="lock":lock_a(int(sys.argv[2]),out)
    elif arg=="execute":execute_a(int(sys.argv[2]),out)
    else:summarize_a(out)
