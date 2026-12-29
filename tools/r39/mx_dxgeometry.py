"""Where do the all-joint constraints bite? Diagnostic resources only; no oracle offered to a controller."""
from dx_geometry import *

def extract(first,out):
    with np.load(verify(DIR/f"dxservotune/p{first}")/"full.npz")as tape:prior=tape["v"]
    tables=[];diff=[]
    for i in range(first,first+C_BLOCK):
        frames,z,j=common_task(C_SEED,i,C_DRIVER[i%2],C_MATERIALS[:2])
        for m,tr in enumerate(frames):
            records=[]
            for k,idx in BASE_MODES:
                value,rec=integrate_servo(tr,z,j,{},k,SETTINGS[idx],save_all=True)
                diff.append(abs(value-prior[i-first,m,MODELS_S.index(k),idx]).max())
                records.append(geometry_diagnostic(tr,rec))
            tables.append(records)
        plant.robot.cache_clear()
    values=np.asarray(tables)
    assert max(diff)<1.e-10 and np.isfinite(values).all()
    save(out/"geometry.npz",results=values)
    result(dict(first=first,conditions=len(values),parity=max(diff)))

def menu_analysis(data):
    rows=[]
    for owner,index in (("static",4),*BASE_MODES):
        b=data[:,MODELS_S.index(owner),index]
        x=data.reshape(len(b),-1,40)
        reports=joint_contact(x,b[:,None,:])
        t=reports["task"]
        j=reports["joint"]
        force=reports["force"];e=b[:,None,1]-x[:,:,1]
        high=x[:,:,16:]>b[:,None,16:]+DRY
        passed=t&~reports["over5"]
        axes=high.reshape(*high.shape[:2],4,6).any(-2).sum(-1)
        tol=1.e-2
        for tag,mask in (("force",force),("motion",reports["kinematic"]),("task",t),
                      ("joint",j),("within_5pct",passed),("at_most_1_axis",t&(axes<=1)),
                      ("at_most_2_axes",t&(axes<=2)),("no_higher_I",t&~high[:,:,[*range(6),*range(12,18)]].any(-1)),
                      ("no_higher_T",t&~high[:,:,[*range(6,12),*range(18,24)]].any(-1))):
            gap=np.max(np.where(mask,e,0.),axis=1)
            rows.append(dict(reference=owner,index=index,gate=tag,n=len(b),choices=x.shape[1],
                accepted=int(mask.sum()),opportunities=int(mask.any(1).sum()),
                gain_gt_001=int((gap>tol).sum()),mean_available_N=gap.mean(),best_N=gap.max()))
    return rows

def finish_geometry(out):
    ids=list(range(0,C_N,C_BLOCK))
    values=np.concatenate([np.load(dep(f"p{i}")/"geometry.npz")["results"]for i in ids])
    old=np.concatenate([np.load(verify(DIR/f"dxservotune/p{i}")/"full.npz")["v"]for i in ids])
    allrows=[];summary=[]
    for j,(name,num)in enumerate(BASE_MODES):
        x=values[:,j]
        for title,id0 in (("projection",1),("upper",2),("align_target",5),("center",6),("no_limits",7)):
            d=x[:,id0]
            per=d.reshape(C_N,2).mean(1)
            pad=student.ppf(1.-.025/10,C_N-1)*per.std(ddof=1)/np.sqrt(C_N)
            allrows.append(dict(reference=name,index=num,approach=title,n=C_N,conditions=len(x),
                  initial_N=x[:,0].mean(),mean_N=per.mean(),lower=per.mean()-pad,upper=per.mean()+pad,
                  quantile50_N=np.median(d),quantile90_N=np.quantile(d,.9),maximum_N=d.max(),
                  positive=int((d>DRY).sum()),gt_001=int((d>.01).sum())))
        summary.append(dict(owner=name,index=num,conditions=len(x),samples=len(x)*1300,
           conflicting=int(np.rint(x[:,4].sum()*1300)),all_conflict=int((x[:,4]==1.).sum()),
           dual_gap_max_N=x[:,3].max(),gap_over_1e5=int((x[:,3]>1.e-5).sum()),mean_edits=x[:,12].mean(),
           solver_status_ok=int(x[:,10].sum()),max_multiplier=x[:,11].max(),
           peak_increment_Nm=x[:,9].max(),energy_increment_Nm2=x[:,8].max()))
    choices=menu_analysis(old.reshape(-1,len(MODELS_S),len(SETTINGS),40))
    export(out/"bounds.csv",allrows)
    export(out/"statistics.csv",summary)
    export(out/"menu.csv",choices)
    result(dict(n=C_N,seed=C_SEED,holds=26,indices=BASE_MODES,
        max_parity=max(json.loads((dep(f"p{i}")/"result.json").read_text())["parity"]for i in ids),
        geometry_trials=len(values)*len(BASE_MODES),earlier_runs=int(np.prod(old.shape[:-1]))))

def plan():
    verify_graph("dxservotune",True)
    jobs={f"p{i}":Task("mx_dxgeometry.py",(i,),files=G_FILES)for i in range(0,C_N,C_BLOCK)}
    jobs["summary"]=Task("mx_dxgeometry.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="summary":finish_geometry(out)
    else:extract(int(op),out)
