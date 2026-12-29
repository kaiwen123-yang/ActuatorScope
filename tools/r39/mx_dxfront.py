"""Pay for task-directed tangential preview and estimate where information about the surface first appears."""
from dx_front import *
from scipy.stats import t as student
import json
FR_SEED=4019390
FR_N=96
FR_B=2
FR_FIELDS=("first_crossing_ms","late_tracking_N","max_slide_N","min_slide_N",
           "largest_late_error_N","max_extra_depth_mm","neural_slide_N")
FR_PAIRS=((0,1),(3,0),(4,0),(5,0),(7,6),(6,0),(7,3),(6,8),(7,9),(6,10),(6,11),
          (12,0),(13,3),(6,12),(7,13),(7,0),(3,2))
def one(first,out):
    models=read_models(verify(DIR/"dxphasecal/weights"))
    folder=verify(DIR/"dxsurfacecpu/weights")
    nets={k:dict(np.load(folder/f"{k}.npz"))for k in ("packet_curve","grid_curve")}
    values=[];verified=[]
    for i in range(first,first+FR_B):
        tr,z,j,hidden=front_setup(FR_SEED,i)
        methods=[]
        for option in FRONT_STUDY:
            views=[]
            for sub in (2,4):
                y=[run_front(tr,z,j,hidden,scene,option,models,nets,sub,True)for scene in FRONT_MODES]
                if option[1]!="oracle":
                    onset=min(int(q[0][40])for q in y)
                    stop=max(0,onset-1)
                    for q in y[1:]:
                        # The state and controls from before the hidden change must be identical.
                        np.testing.assert_array_equal(q[1][0][:stop],y[0][1][0][:stop])
                        a=min(LC,(stop//50)+1)
                        np.testing.assert_array_equal(q[1][4][:a],y[0][1][4][:a])
                    verified.append(stop)
                views.append(np.stack([q[0]for q in y]))
            methods.append(np.stack(views))
        values.append(np.stack(methods))
        print(i,len(verified),flush=True);plant.robot.cache_clear()
    a=np.stack(values).transpose(0,3,2,1,4)
    assert a.shape==(FR_B,3,2,len(FRONT_STUDY),47)and np.isfinite(a).all()
    save(out/"paired.npz",scores=a)
    result(dict(first=first,paired_exposures=len(verified),min_identical_ms=int(min(verified)),
             trials=int(np.prod(a.shape[:-1]))))

def review(out):
    folders=[dep(f"p{i}")for i in range(0,FR_N,FR_B)]
    values=np.concatenate([np.load(p/"paired.npz")["scores"]for p in folders])
    checks=[json.loads((p/"result.json").read_text())for p in folders]
    rows=[];pairs=[];tests=[]
    for s,label in enumerate((*FRONT_MODES,"all","changed_material")):
        a=values[:,s:s+1]if s<3 else values if s==3 else values[:,1:]
        ref=a[:,:,:,0,:40]
        for idx,name in enumerate(FRONT_METHOD):
            v=a[:,:,:,idx]
            stats=joint_contact(v[...,:40],ref)
            ok={k:int(t.any(2).sum())if k in ("burden","over5")else int(t.all(2).sum())for k,t in stats.items()}
            means=v.mean((0,1,2))
            rows.append(dict(method=name,group=label,n=len(v),conditions=int(v.shape[1]*len(v)),**ok,
                     privileged=int(FRONT_STUDY[idx][1]=="oracle"),**dict(zip(NAMES_C,means[:16])),
                     **dict(zip(FR_FIELDS,means[40:])),cost=preference(v).mean(),
                     never_crossed=int((v[...,40]>=MSEC).any(2).sum()),worst_peak=v[...,4].max()))
        for lhs,rhs in FR_PAIRS:
            d=(a[:,:,:,lhs]-a[:,:,:,rhs]).mean((1,2))
            for m in (0,1,3,4,40,41,46):
                key=NAMES_C[m]if m<16 else FR_FIELDS[m-40]
                tests.append((dict(group=label,method=FRONT_METHOD[lhs],reference=FRONT_METHOD[rhs],metric=key),d[:,m]))
    for tag,d in tests:
        r=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        pairs.append(dict(**tag,n=len(d),delta=d.mean(),lo=d.mean()-r,hi=d.mean()+r,lower=int((d<0).sum())))
    export(out/"scores.csv",rows);export(out/"pairs.csv",pairs)
    result(dict(seed=FR_SEED,n=FR_N,variants=FRONT_METHOD,profiles=FRONT_MODES,tests=len(pairs),
         runs=sum(m["trials"]for m in checks),min_identical_ms=min(m["min_identical_ms"]for m in checks),
         comparisons=sum(m["paired_exposures"]for m in checks)))

def plan():
    verify_graph("dxphasecal",True);verify_graph("dxsurfacecpu",True)
    files=FRONT_FILES+(DIR/"dxphasecal/weights/done.json",)
    jobs={f"p{i}":Task("mx_dxfront.py",(i,),files=files)for i in range(0,FR_N,FR_B)}
    jobs["summary"]=Task("mx_dxfront.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="summary":review(out)
    else:one(int(op),out)
