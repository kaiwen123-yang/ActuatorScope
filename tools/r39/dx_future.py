"""Causal reservation of future command slots for a delayed planning result.
The planner accepts a numerical model made only from already available observations.
"""
from concurrent.futures import ThreadPoolExecutor
from mx_dxsurfplan import *
from mx_dxsurfacecpu import SP_FILES
FUT_FILES=SP_FILES+("dx_surfacefold.py","mx_dxsurfacecpu.py","mx_dxhnoise.py","mx_dxsurfplan.py","dx_future.py",
                 DIR/"dxsurfacecpu/weights/done.json",DIR/"dxsurfplan/summary/done.json")
FUT_ORIGIN=20
FUT_LENGTH=LC-FUT_ORIGIN

def reserved_basis(lag):
    # Coefficients remain 8 x 6. No command can change in the first lag rows.
    assert lag in (0,2,3,5,7,9)
    if not lag:return temporal_basis(FUT_ORIGIN)
    first=FUT_ORIGIN+lag
    edges=[first,first+2,first+5,first+9,first+13,first+17,first+21,first+25,59]
    assert min(np.diff(edges))>0
    out=np.column_stack([np.interp(np.arange(FUT_ORIGIN,LC),edges,b,left=0.)for b in np.eye(9)[:8]])
    assert not out[:lag].any()and np.linalg.matrix_rank(out)==8
    return np.ascontiguousarray(out)

def spatial_guess(model,change):
    # Preserve stiffness at the start. Only the continuation along a commanded path is uncertain.
    p,q,u,co,target,last,x=model["inputs"]
    sx=float(np.sign(target[-1,0]-target[0,0]))
    xc=target[0,0]+sx*.006;rate=330.*sx
    point=float(target[0,0])
    eq=1.+change*np.tanh((point-xc)*rate)
    surface=np.r_[q[0],q[1]/eq,q[2:4],change,xc,rate]
    assert abs(surface[1]*(1.+change*np.tanh((point-xc)*rate))-q[1])<1.e-8
    return dict(model,inputs=(p,surface,u,co,target,last,x))

def forecast_set(m,lag,mode,n):
    assert n in (1,3,9)
    core=dict(m,basis=reserved_basis(lag))
    no=draw_scenarios(FUT_LENGTH,count=4)
    if mode=="plain":return [with_noise(core,x)for x in no[:n]]
    assert mode in ("spatial","small")and n==9
    a=.26 if mode=="spatial"else .10
    return [with_noise(spatial_guess(core,s),x)for s in (0.,a,-a)for x in no[:3]]

def map_order(pool,f,records):
    if pool is None:return [f(q)for q in records]
    return list(pool.map(f,records))

def project_future(models,pool=None):
    t0=time.perf_counter()
    windows=map_order(pool,linearise,models)
    t1=time.perf_counter()
    action,rows=candidate_plan(windows)
    t2=time.perf_counter()
    chosen=np.zeros_like(action);calls=0;minimum=0.;amp=0.
    magnitude=float(abs(action).max())
    if magnitude>1.e-10:
        for alpha in SCALES_H:
            trial=alpha*action
            def check(row):
                f=replay_horizon(row["estimate"],trial)["y"]
                return float(min(row["output"][:2]-f[:2]))if qualifies(f,row["output"])else None
            first=check(windows[0])
            calls+=1
            if first is None:continue
            gains=[first]
            if pool is not None:
                gains+=map_order(pool,check,windows[1:])
                calls+=len(windows)-1
            else:
                for w in windows[1:]:
                    a=check(w);calls+=1;gains.append(a)
                    if a is None:break
            if any(g is None for g in gains):continue
            assert len(gains)==len(windows)
            chosen=trial;minimum=min(gains);amp=alpha
            break
    t3=time.perf_counter()
    return chosen,np.r_[len(models),rows,calls,amp,minimum,abs(chosen).max(),
               1.e3*np.diff([t0,t1,t2,t3]),1.e3*(t3-t0)]

def advice(m,lag,mode,n,pool=None):
    candidates=forecast_set(m,lag,mode,n)
    a,d=project_future(candidates,pool)
    assert not np.any(a[:lag])
    return a,d

def read_fut():
    root=verify(DIR/"dxsurfacecpu/weights")
    nets={name:dict(np.load(root/f"{name}.npz"))for name in TP_SENSORS}
    weights=dict(np.load(verify(DIR/"dxphasecal/weights")/"smooth.npz"))
    return weights,nets
