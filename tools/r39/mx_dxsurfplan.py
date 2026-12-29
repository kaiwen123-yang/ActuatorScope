"""Does predicting a pressure-depth curve change the outcome of an admissible six-joint plan?"""
from dx_surfacefold import *
from mx_dxhnoise import eval_futures
from scipy.stats import t as student
import json
SCTRL_N=96
SCTRL_STEP=2
SCTRL_SEED=4019361
SCTRL_OPTIONS=(*TP_SET,"known_after")
def surface_plan(i,w,readouts):
    profile=C_MATERIALS[(i//4)%3]
    tr=trial(SCTRL_SEED,i,C_DRIVER[i%4],profile)
    z,j=calibrate(tr)
    p,receipt,labels,cost=contact_input(tr,z,j,w,readouts)
    forecasts=draw_scenarios(44,count=4)
    planned={};actions=[];diagnostics=[];offsets=[]
    for k in SCTRL_OPTIONS:
        if k=="known_after":
            # Privileged diagnostic: keep the curve-based initial state and unmask only the subsequent surface law.
            m=estimate_law(p,labels["curve_950"])
            params=list(m["inputs"]);params[1]=tr["real"][0,2:9].copy()
            example=dict(m,inputs=tuple(params))
            a,d=screen_plan([linearise(with_noise(example,e))for e in forecasts])
        else:a,d=estimated_action(p,labels,k,planned,forecasts)
        actions.append(a);diagnostics.append(d)
        if k in labels:
            h,stiff,damper,beta=labels[k]
            predicted=h-2.*(2./stiff)/(1.+np.sqrt(1.+4.*beta*2./(.003*stiff)))
            offsets.append(predicted)
        else:offsets.append(0.)
    del planned
    # A diagnostic label at the reference origin. The command optimizer never reads it.
    surface=tr["real"][0]
    x=tr["ref"]["center"][0]
    stiff=surface[3]*(1.+surface[6]*np.tanh((x-surface[7])*surface[8]))
    true_z=surface[2]-2.*(2./stiff)/(1.+np.sqrt(1.+4.*surface[5]*2./(.003*stiff)))
    accuracy=1.e3*abs(np.array(offsets)-true_z)
    values=[]
    for trial0 in eval_futures(tr,i,SCTRL_SEED,20)[:3]:
        pair=[]
        for sub in (2,4):
            a=[]
            for move in actions:
                y,history=apply_horizon(trial0,p,receipt,move,sub)
                np.testing.assert_array_equal(history[-1][:20],receipt["commands"])
                a.append(y)
            pair.append(a)
        values.append(pair)
    return dict(metrics=np.array(values),actions=np.stack(actions),cost=np.array(cost),diagnostics=np.stack(diagnostics),
                 accuracy=accuracy,real_z=np.asarray(true_z))

def batch(first,out):
    path=verify(DIR/"dxsurfacecpu/weights")
    nets={name:dict(np.load(path/f"{name}.npz"))for name in TP_SENSORS}
    weights=dict(np.load(verify(DIR/"dxphasecal/weights")/"smooth.npz"))
    rows=[]
    for i in range(first,first+SCTRL_STEP):
        q=surface_plan(i,weights,nets);rows.append(q)
        print(i,flush=True);plant.robot.cache_clear()
    v=pack(rows)
    assert np.isfinite(v["metrics"]).all()
    save(out/"closed.npz",**v)
    result(dict(first=first,n=SCTRL_STEP,executions=int(np.prod(v["metrics"].shape[:-1]))))

def grade(out):
    folders=[dep(f"p{k}")for k in range(0,SCTRL_N,SCTRL_STEP)]
    rows=[dict(np.load(p/"closed.npz"))for p in folders]
    joint=lambda k:np.concatenate([v[k]for v in rows])
    data=joint("metrics");settings=joint("diagnostics");accuracy=joint("accuracy")
    indices=np.arange(SCTRL_N)
    assert data.shape==(SCTRL_N,3,2,len(SCTRL_OPTIONS),40)
    table=[];tests=[];details=[]
    for name,subset in [("all",indices>=0),("novel",indices%4>=2),*((p,(indices//4)%3==j)for j,p in enumerate(C_MATERIALS))]:
        summaries=[]
        v=data[subset];base=v[:,:,:,0]
        for j,k in enumerate(SCTRL_OPTIONS):
            change=settings[subset,j,5]>1.e-10
            a=v[:,:,:,j];d=a-base
            marks=joint_contact(a,base)
            q=marks["joint"].all(2)
            status={field:int(t.any(2).sum())if field in ("burden","over5")else int(t.all(2).sum())for field,t in marks.items()}
            usable=k not in ("no_edit","combined","known_after")
            delta=accuracy[subset,j]if usable else np.zeros(len(a))
            table.append(dict(group=name,method=k,privileged=int(k=="known_after"),n=len(a),conditions=q.size,
                    changed=int(change.sum()),**status,repeat=int(q.all(1).sum()),
                    large=int((q&(d[...,1]<-.01).all(2)).sum()),target_mm=delta.mean()if usable else "",
                    gain_force_N=-d[...,0].mean(),gain_slide_N=-d[...,1].mean(),
                    max_increase_A=d[...,28:34].max(),max_increase_Nm=d[...,34:40].max()))
            summaries.append(np.column_stack((q.mean(1),q.all(1),marks["task"].all(2).mean(1),
                              marks["burden"].any(2).mean(1),d[...,1].mean((1,2)),delta)))
        for ref in ("mean_700","mean_950","mode_950","packet_response","grid_parameters",
                   "observed_parameters","curve_700","known_after","combined"):
            q=summaries[SCTRL_OPTIONS.index("curve_950")]-summaries[SCTRL_OPTIONS.index(ref)]
            for j,measure in enumerate(("joint","repeat","task","burden","slide_N","target_mm")):
                if j==5 and ref in ("known_after","combined"):continue
                tests.append((dict(group=name,reference=ref,measure=measure),q[:,j]))
    for code,d in tests:
        pad=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        details.append(dict(**code,n=len(d),delta=d.mean(),lo=d.mean()-pad,hi=d.mean()+pad))
    export(out/"results.csv",table);export(out/"comparisons.csv",details)
    result(dict(seed=SCTRL_SEED,n=SCTRL_N,arms=SCTRL_OPTIONS,tests=len(tests),
       runs=int(np.prod(data.shape[:-1])),sensing_interval_ms=[700,950],first_change_ms=1000))

def plan():
    from mx_dxsurfacecpu import SP_FILES
    verify_graph("dxsurfacecpu",True);verify_graph("dxphasecal",True)
    files=SP_FILES+("dx_surfacefold.py","mx_dxsurfacecpu.py","mx_dxhnoise.py",DIR/"dxsurfacecpu/weights/done.json")
    jobs={f"p{i}":Task("mx_dxsurfplan.py",(i,),files=files)for i in range(0,SCTRL_N,SCTRL_STEP)}
    jobs["summary"]=Task("mx_dxsurfplan.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":grade(out)
    else:batch(int(k),out)
