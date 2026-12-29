"""A: the absolute-current calibration ambiguity. Synthetic fixed-geometry stress only."""
from mx_dxdirection import *
SCALES=(1.,.90,1.10)
UNIT_N=80
UNIT_BLOCK=5
UNIT_FILES=DFILES_T+("mx_dxdirection.py",DIR/"dxdirection/summary/done.json")
def compare_scale(d,t,factor,sub):
    a=t["actual"]
    h=d["policy"];x0=t["initial"]
    par=a.args[0]
    orig=par.copy();a.restore(x0)
    h.restore(t["policy"]);a.sub=sub
    # Preserve effective torque and back-emf in the observed coordinate.
    par[24:30]*=factor;par[48:54]/=factor
    a.x[24:30]/=factor
    readings=[];trajectory=[];commands=[]
    path,terms=run_path(h,h.q)
    try:
        for k,time in enumerate(range(EARLIEST,END,50)):
            sensed=a.x[OBS].copy();sensed[6:]*=factor
            sensed+=t["noise"][time//50]
            u,_,_=h.step(sensed,time,path[k],terms[k])
            trajectory.append(a.step(u,t["env"][time:time+50]))
            commands.append(u);readings.append(sensed)
    finally:
        par[:]=orig;a.restore(x0);h.restore(t["policy"])
    v=np.vstack(trajectory)
    peaks=v[:BREAK-EARLIEST,59:65].max(0)/(plant.CAP/plant.KT)
    mech=v[:,np.r_[0:24,32:38,44:51,65:71,75:87]]
    return np.stack(readings),np.stack(commands),mech,v[:,24:30],peaks

def original(i):
    p=verify(DIR/"dxdirection"/f"b{i//B_DIR*B_DIR}",False)
    with np.load(p/f"real{i}.npz")as a:return a["prepeak"][:,0,0].copy()

def example(i):
    d,t,meta=condition(DIR_SEED,i)
    ref=original(i)
    rows=[]
    for k,sub in enumerate((2,4)):
        a=compare_scale(d,t,1.,sub)
        parity=abs(a[-1]-ref[k]).max()
        assert parity<1.e-9,parity
        for factor in SCALES[1:]:
            s=compare_scale(d,t,factor,sub)
            delta=[abs(a[j]-s[j]).max()for j in range(3)]
            delta.extend([abs(a[j]-s[j]*factor).max()for j in (3,4)])
            assert max(delta)<1.e-7,delta
            rows.append([parity,*delta,abs(a[3]-s[3]).max()])
    plant.robot.cache_clear()
    return np.array(rows)

def simulate(first,out):
    records=[]
    for i in range(first,first+UNIT_BLOCK):
        records.append(example(i))
        print(i,flush=True)
    save(out/"residuals.npz",x=np.stack(records))
    result(dict(first=first,n=UNIT_BLOCK))

def summary_units(out):
    r=np.concatenate([np.load(dep(f"p{i}")/"residuals.npz")["x"]for i in range(0,UNIT_N,UNIT_BLOCK)])
    assert r.shape==(UNIT_N,4,7)
    x=np.stack([original(i)for i in range(N_DIR)])
    peak=x.max(-1)
    rows=[]
    for width in (0.,.01,.025,.05,.10,.15):
        low=peak/(1.+width);high=peak/(1.-width)
        definite=(low>=LEVEL).all(1)
        clear=(high<LEVEL).all(1)
        mixed=(low<LEVEL).all(1)&(high>=LEVEL).all(1)
        uncertain=~(definite|clear|mixed)
        assert np.all((definite.astype(int)+clear+mixed+uncertain)==1)
        rows.append(dict(n=N_DIR,relative=width,certain_event=int(definite.sum()),
                         certain_clear=int(clear.sum()),opposite_events=int(mixed.sum()),
                         numerical_unresolved=int(uncertain.sum()),
                         ideal_binary_floor=mixed.mean()*.5,ideal_peak_mae_floor=((high-low)*.5).mean()))
    export(out/"bounds.csv",rows)
    result(dict(seed=DIR_SEED,n=N_DIR,tolerance=LEVEL,signed_replays=UNIT_N,scales=SCALES,sub=[2,4],
         start_ms=EARLIEST,simulation_ms=END-EARLIEST,scored_until_ms=BREAK,
         replayed=UNIT_N*len(SCALES)*2,
         nominal_peak_gap=float(r[:,:,0].max()),packet_gap=float(r[:,:,1].max()),
         command_gap=float(r[:,:,2].max()),motion_force_gap=float(r[:,:,3].max()),
         rescaled_current_gap=float(r[:,:,4].max()),rescaled_load_gap=float(r[:,:,5].max()),
         min_peak_current_difference_A=float(r[:,:,6].min()),max_peak_current_difference_A=float(r[:,:,6].max())))

def plan():
    verify_graph("dxdirection",True)
    jobs={f"p{i}":Task("mx_dxunits.py",(i,),files=UNIT_FILES)for i in range(0,UNIT_N,UNIT_BLOCK)}
    jobs["summary"]=Task("mx_dxunits.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":summary_units(out)
    else:simulate(int(k),out)
