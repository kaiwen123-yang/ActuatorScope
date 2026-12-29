"""C3 pilot. Estimate and lock every recommendation before executing the descendant branches."""
import json
from dx_guard import *
GP_SEED=4015111
GP_N=48
GC=2
GNET=("route","telemetry","paired","privileged")
GNAME=("memory","smooth","hard",*GNET,"two","three","start12","start13","last1","known")
GF=GUARDFILES+("mx_dxlearnrate.py","dx_learnrate.py","dx_fit.py","dx_belief.py","mx_dxdata.py",
    "mx_dxmixture.py",DIR/"dxlearnrate/summary/done.json")

def known(seed,i,f):
    # Privileged code check only. Never available to observer or to the primary controller.
    z=np.zeros(67)
    z[:49]=aligned(seed,i,"memory")[0]
    if f=="rate"or f=="play":
        p,shift=program(seed,i,f)
        z[49:55]=(p[5]-1.4)/1.15
        if f=="play":z[55:61]=p[6]/.0009-1.;z[61:67]=p[7]/.40
    return z,{"rate":1,"play":2}.get(f,0),True

def netdump(out):
    src=verify(DIR/"dxmixture/train0",False)
    with np.load(src/"input.npz")as f:
        obs=[at(f,k)for k in range(16)]
    err=[]
    for k in GNET:
        W=table_weights(k)
        err.append(float(weights_ok(W,k,obs)))
        save(out/(k+".npz"),**W)
    result(dict(seed=40401,max_diff=max(err),n=len(obs)))

def nets(folder):
    return {k:dict(np.load(folder/(k+".npz")))for k in GNET}

def lock(first,out):
    weights=nets(dep("weights"))
    rows=[]
    for i in range(first,first+GC):
        shared=common(GP_SEED,i,i%2)
        for f in EVAL_SHAPES:
            d,*_=prefix9(GP_SEED,i,f,i%2,shared)
            geo=shared[0];co=compile_geo(d)
            m,c,a,b=reset_estimator(d,geo,co,weights)
            vals=option_paths(d,geo,co,m,c,a)
            # No matched code exists for reversal; placeholder is excluded from all summaries.
            vals["known"]=approve(d,co,[scenario(d,geo,co,*known(GP_SEED,i,f))])if f!="reversal"else (EMPTY,0.,0)
            assert tuple(vals)==GNAME
            x=dict(action=np.stack([u[0]for u in vals.values()]),margins=np.array([u[1]for u in vals.values()]),
                   counts=np.array([u[2]for u in vals.values()]),z=np.stack([v[0]for v in m.values()]),
                   mode=np.array([v[1]for v in m.values()]),errors=np.array([v["agreement"]for v in c.values()]))
            rows.append(x)
        np.testing.assert_array_equal(rows[-5]["action"],rows[-1]["action"])
        plant.robot.cache_clear()
        print(i,len(rows),flush=True)
    data=pack(rows)
    assert np.all(data["action"][:,:,-10:]==0.)and np.max(abs(data["action"]))<.001001
    save(out/"locked.npz",**data)
    result(dict(first=first,n=len(rows),names=GNAME))

def actual_guard(first,out):
    p=dep(f"lock{first}")
    data=np.load(p/"locked.npz")["action"]
    records=[]
    for i in range(first,first+GC):
        shared=common(GP_SEED,i,i%2)
        for j,f in enumerate(EVAL_SHAPES):
            ctx=prefix9(GP_SEED,i,f,i%2,shared)
            a=data[5*(i-first)+j]
            y=response_views(*ctx,np.concatenate((EMPTY[None],a),0))
            records.append(y)
        plant.robot.cache_clear()
    save(out/"executed.npz",v=np.stack(records))
    result(dict(first=first,n=len(records)))

def scores(real,keys,cases=EVAL_SHAPES):
    # [parent, program, density, controller incl. baseline, four windows, 25 outputs]
    out=[]
    for j,law in enumerate(cases):
        y=real[:,j]
        delta=y-y[:,:,:1]
        ok=admissible(delta).all(1)
        harm=(delta[...,1:]>EPS).any((1,3,4))
        tolerance=(y[...,1:]>1.05*y[:,:,:1,:,1:]+EPS).any((1,3,4))
        moved=(abs(delta)>1.e-12).any((1,3,4))
        gain=-delta[...,0].mean((0,1))
        for i,name in enumerate(keys,1):
            if name=="known"and law=="reversal":continue
            c=delta[:,:,i]
            out.append(dict(family=law,controller=name,parents=len(y),changed=int(moved[:,i].sum()),
                pass_all=int(ok[:,i].sum()),burden=int(harm[:,i].sum()),above5=int(tolerance[:,i].sum()),
                gain200_mm=gain[i,0],gain550_mm=gain[i,1],gain_tail_mm=gain[i,2],gain_all_mm=gain[i,3],
                worst_current_A=c[:,:, :,np.r_[1:7,13:19]].max(),worst_shaft_Nm=c[:,:,:,np.r_[7:13,19:25]].max()))
    return out

def assemble(out):
    v=[np.load(dep(f"run{i}")/"executed.npz")["v"]for i in range(0,GP_N,GC)]
    real=np.concatenate(v).reshape(GP_N,len(EVAL_SHAPES),2,1+len(GNAME),4,25)
    rows=scores(real,GNAME)
    export(out/"pilot.csv",rows)
    result(dict(seed=GP_SEED,parents=GP_N,programs=EVAL_SHAPES,controllers=GNAME,feedback=.18,prep_packets=9,
                code_check="known excludes reversal; switch only sees pre-change gains"))

def plan():
    verify_graph("dxlearnrate",True)
    jobs={"weights":Task("mx_dxguard.py",("weights",),files=GF)}
    for i in range(0,GP_N,GC):
        jobs[f"lock{i}"]=Task("mx_dxguard.py",("lock",i),("weights",))
        jobs[f"run{i}"]=Task("mx_dxguard.py",("run",i),(f"lock{i}",))
    jobs["summary"]=Task("mx_dxguard.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    arg=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if arg=="weights":netdump(out)
    elif arg=="summary":assemble(out)
    elif arg=="lock":lock(int(sys.argv[2]),out)
    else:actual_guard(int(sys.argv[2]),out)
