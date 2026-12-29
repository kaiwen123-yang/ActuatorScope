"""Separate unavailable directions, wrong directions and over-large steps in a fixed basis."""
from dx_directional import *

def record_fd(first,out):
    programs=direction_programs()
    group=[]
    for i in range(first,first+FD_STEP):
        q=fd_parent(FD_SEED,i,programs)
        print(i,q["diagnostic"],q["runs"],flush=True);group.append(q)
    a=pack(group)
    assert all(np.isfinite(v).all()for v in a.values())
    save(out/"record.npz",**a)
    result(dict(first=first,runs=int(a["runs"].sum()),checks=int(a["prefix"].sum())))

def grade_fd(out):
    jobs=[dict(np.load(dep("p"+str(i))/"record.npz"))for i in range(0,FD_N,FD_STEP)]
    get=lambda k:np.concatenate([v[k]for v in jobs])
    diag=get("diagnostic");comp=get("comp");rate=get("rate");scores=get("scores")
    assert scores.shape==(FD_N,2,2,25,40)and comp.shape==(FD_N,2,30,4)
    target=scores[:,:,:,0:1]
    rows=[];limits=[];cos=[];steps=[];trials=[];tests=[]
    for i,key in enumerate(FD_METHOD):
        if i<2:
            for j,name in enumerate(FD_METRICS):
                a=comp[:,i,j]
                values=a[a[:,0]>0.,1]
                cos.append(dict(source=key,metric=name,n=len(a),valid=len(values),
                      mean=float(values.mean())if len(values)else "",median=float(np.median(values))if len(values)else "",
                      nonpositive=int((values<=0.).sum()),missing_prediction=int(((a[:,2]<=1.e-10)&(a[:,3]>1.e-10)).sum())))
        d=rate[:,i].sum(0).astype(int)
        sl=slice(1+8*i,1+8*(i+1))
        v=scores[:,:,:,sl]
        marks=joint_contact(v,target)
        p=marks["joint"].all(2);gain=target[...,1]-v[...,1]
        success=p&(gain>.01).all(2)
        for k,alpha in enumerate(FD_RATIOS):
            w=v[:,:,:,k]
            steps.append(dict(source=key,scale=alpha,n=FD_N,same=int(p[:,0,k].sum()),fresh=int(p[:,1,k].sum()),
                   both=int(p[:,:,k].all(1).sum()),large_both=int(success[:,:,k].all(1).sum()),
                   mean_slide_gain_N=gain[:,:,:,k].mean(),max_added_current_A=(w[...,28:34]-target[:,:,:,0,28:34]).max(),
                   max_added_shaft_Nm=(w[...,34:40]-target[:,:,:,0,34:40]).max()))
        limits.append(dict(source=key,n=FD_N,direction=d[0],force_descent=d[1],motion_descent=d[2],all_descent=d[3],
                   any_same=int(p[:,0].any(1).sum()),any_new=int(p[:,1].any(1).sum()),
                   same_scale_both=int(p.all(1).any(1).sum()),
                   large_same=int(success[:,0].any(1).sum()),large_new=int(success[:,1].any(1).sum()),
                   large_both=int(success.all(1).any(1).sum())))
        passing=p[:,0]
        # Retrospective scaling on the first history. Reapply this single scaling on fresh observations.
        val=np.where(passing,gain[:,0].min(1),-np.inf)
        ids=val.argmax(1);used=passing.any(1)
        chosen=v[np.arange(FD_N),:,:,ids].copy()
        chosen[~used]=target[~used,:,:,0]
        q=joint_contact(chosen,target[:,:,:,0])
        benefit=target[:,:,:,0,1]-chosen[...,1]
        effective=q["joint"].all(2)
        for j,code in enumerate(("matched","new_noise")):
            rows.append(dict(source=key,noise=code,n=FD_N,admitted=int(used.sum()),
                      task=int(q["task"][:,j].all(1).sum()),joint=int(effective[:,j].sum()),
                      over=int(q["burden"][:,j].any(1).sum()),over5=int(q["over5"][:,j].any(1).sum()),
                      large=int((effective[:,j]&(benefit[:,j]>.01).all(1)).sum()),
                      mean_gain_N=benefit[:,j].mean(),
                      mean_success_N=benefit[:,j][effective[:,j]].mean()if effective[:,j].any()else ""))
        trials.append(np.column_stack([p[:,0].any(1),p[:,1].any(1),p.all(1).any(1),effective[:,1],
                   success.all(1).any(1),benefit[:,1].mean(1)]).astype(float))
    checks=[]
    for a,b in ((2,0),(2,1),(1,0)):
        for j,name in enumerate(("possible_matched","possible_new","possible_both","transfer","large_both","transfer_gain_N")):
            tests.append((dict(method=FD_METHOD[a],reference=FD_METHOD[b],metric=name),trials[a][:,j]-trials[b][:,j]))
    for meta,z in tests:
        e=student.ppf(1.-.025/len(tests),len(z)-1)*z.std(ddof=1)/np.sqrt(len(z))
        checks.append(dict(**meta,n=len(z),delta=z.mean(),lo=z.mean()-e,hi=z.mean()+e))
    for file,table in (("transfer",rows),("sweep",steps),("direction",cos),("limits",limits),("pairs",checks)):
        export(out/(file+".csv"),table)
    result(dict(seed=FD_SEED,n=FD_N,step=FD_EPS,choices=FD_RATIOS,diagnostic_rows=["task","remaining"],
      median_error=np.median(diag,0).tolist(),p95_error=np.quantile(diag,.95,axis=0).tolist(),max_error=diag.max(0).tolist(),
      over01=(diag>.01).sum(0).tolist(),identified=int(get("correct").sum()),runs=int(get("runs").sum()),
      prefix_checks=int(get("prefix").sum()),comparisons=len(checks)))

def plan():
    verify_graph("dxreplan",True)
    tasks={f"p{i}":Task("mx_dxdirectional.py",(i,),files=FD_FILES)for i in range(0,FD_N,FD_STEP)}
    tasks["summary"]=Task("mx_dxdirectional.py",("summary",),tuple(tasks))
    return tasks

if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":grade_fd(out)
    else:record_fd(int(k),out)
