"""Pilot: keep 48 dimension, change temporal support and near-peak treatment.
Every policy is registered before any continuation is executed.
"""
import json
from dx_spline import *

S_C=4013101
PILOT_N=48
BATCH_C=2
ENVIRON=("catalog",)+HELD
DESIGN=("base","early_single","early_peaks","dots","linear","hinge","wide","hinge_single",
        "hinge_guard","hinge_low","hinge_margin","hinge_strict")
WT=(1.,1.,1.)
def init_wave(seed,i,setting,probe,shared):
    f=MODES[i%4] if setting=="catalog"else setting
    return init(seed,i,f,probe,shared=shared)

def test_gradient(i):
    seed=4013100
    d,*_=init(seed,i,"memory",i%2)
    z,m=aligned(seed,i,"memory")
    co=compile_geo(d);p,s,_=branch(d,co,z,m)
    y,J,h=peak_bundle(d,co,p,s)
    ans=expansion_plan(d,co,p,s,basis("early"))
    for a,b in zip((y,J,h),ans):np.testing.assert_allclose(a,b,rtol=1.e-9,atol=1.e-10)
    v=np.random.default_rng([seed,i]).uniform(-1.,1.,(8,6))
    errors=[]
    for name in BASES:
        B=basis(name)
        y,J,h=expansion_plan(d,co,p,s,B)
        ff=lambda step:simulate(p,co[P:],next_law(d,step*B@v),1,s,d["xyz"],refresh=5)["score"]
        r=(ff(1.e-7)-ff(-1.e-7))*5.e6
        errors.append(float(np.linalg.norm(r-J@v.ravel())/(1.e-9+np.linalg.norm(r))))
    return errors

def candidate(d,co,p,s,arm,cache):
    family=arm.split("_")[0]
    if family not in cache:cache[family]=expansion_plan(d,co,p,s,basis(family))
    multi=not arm.endswith("_single")
    guard=1. if arm in ("hinge_guard","hinge_strict")else 0.
    weight=None if arm in ("hinge_margin","hinge_strict")else WT
    steps=STRIDE[1:] if arm=="hinge_low"else STRIDE
    o=propose(d,co,p,s,family,multi,guard,weight,steps,feature=cache[family])
    return o

def lock(i,out):
    reports=[]
    for first in range(i,i+BATCH_C):
        probe=(first//4)%2
        shared=common(S_C,first,probe)
        for kind in ENVIRON:
            d,*_=init_wave(S_C,first,kind,probe,shared)
            co=compile_geo(d)
            obs=stream(d,co)
            z,j=best_fit(obs)
            p,w,_=branch(d,co,z,j)
            cache={}
            solutions=[candidate(d,co,p,w,name,cache) for name in DESIGN[1:]]
            r=pack(solutions)
            reports.append(dict(**r,mode=np.asarray(j),probe=np.asarray(probe)))
        plant.robot.cache_clear()
    data=pack(reports)
    for x in data.values():assert np.isfinite(x).all()
    assert data["action"].shape==(len(reports),len(DESIGN)-1,L,6)
    assert np.all(data["action"][:,:,-6:]==0.)
    save(out/"policy.npz",**data)
    result(dict(first=i,n=len(reports)))

def run(i,out):
    folder=dep(f"lock{i}")
    with np.load(folder/"policy.npz")as p:actions=p["action"]
    results=[]
    for first in range(i,i+BATCH_C):
        probe=(first//4)%2
        shared=common(S_C,first,probe)
        for j,kind in enumerate(ENVIRON):
            d,o,s,past,e,eta=init_wave(S_C,first,kind,probe,shared)
            u=np.vstack([EMPTY[None],actions[(first-i)*4+j]])
            distinct,inverse=np.unique(u,axis=0,return_inverse=True)
            measures=score_real(d,o,s,past,e,eta,distinct)
            results.append(measures[:,inverse])
        plant.robot.cache_clear()
    x=np.stack(results)
    assert x.shape==(BATCH_C*len(ENVIRON),2,len(DESIGN),4,25)and np.isfinite(x).all()
    save(out/"real.npz",real=x)
    result(dict(first=i,n=len(results)))

def chart(real,act,names=DESIGN):
    shape=real.shape
    assert len(shape)==6 and shape[2]==2
    x=real-real[:,:,:,:1]
    rows=[]
    for k,env in enumerate(ENVIRON):
        delta=x[:,k]
        good=admissible(delta).all(1)
        harmful=(delta[...,1:]>EPS).any((1,3,4))
        pct=(real[:,k,:,:,:,1:]>1.05*real[:,k,:,:1,:,1:]+EPS).any((1,3,4))
        changed=np.any(abs(delta)>1e-12,axis=(1,3,4))
        gain=-delta[...,0].mean((0,1))
        attempted=(abs(act[:,k])>0).any((2,3))
        for j,a in enumerate(names[1:],1):
            rows.append(dict(family=env,method=a,n=shape[0],attempted=int(attempted[:,j-1].sum()),
                changed=int(changed[:,j].sum()),joint=int(good[:,j].sum()),harm=int(harmful[:,j].sum()),
                above5=int(pct[:,j].sum()),gain200_mm=gain[j,0],gain550_mm=gain[j,1],
                gain_tail_mm=gain[j,2],gain_all_mm=gain[j,3]))
    return rows

def finish(out):
    actions=[];real=[]
    for i in range(0,PILOT_N,BATCH_C):
        actions.append(np.load(dep(f"lock{i}")/"policy.npz")["action"])
        real.append(np.load(dep(f"run{i}")/"real.npz")["real"])
    a,r=[np.concatenate(v).reshape(PILOT_N,4,*v[0].shape[1:])for v in (actions,real)]
    table=chart(r,a)
    export(out/"pilot.csv",table)
    result(dict(n=PILOT_N,seed=S_C,programs=ENVIRON,methods=DESIGN,repeat_densities=(2,4),
                max_pilot_error=json.loads((dep("gate")/"result.json").read_text())["max_derivative"]))

def plan():
    verify_graph("dxteach",True)
    files=SCODE+(DIR/"dxteach/summary/done.json",)
    jobs={"gate":Task("mx_dxcpilot.py",("gate",),files=files)}
    for i in range(0,PILOT_N,BATCH_C):
        jobs[f"lock{i}"]=Task("mx_dxcpilot.py",("lock",i),("gate",))
        jobs[f"run{i}"]=Task("mx_dxcpilot.py",("run",i),(f"lock{i}",))
    jobs["summary"]=Task("mx_dxcpilot.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    arg=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if arg=="gate":
        d=np.stack([test_gradient(i)for i in range(12)])
        assert np.isfinite(d).all()
        result(dict(n=len(d),bases=BASES,max_derivative=d.max(0).tolist()))
    elif arg=="lock":lock(int(sys.argv[2]),out)
    elif arg=="run":run(int(sys.argv[2]),out)
    else:finish(out)
