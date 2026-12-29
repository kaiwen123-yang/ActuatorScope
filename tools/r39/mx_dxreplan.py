"""Identical prefix, plan around an existing strong feedback law without replacing that law."""
from dx_replan import *
RC_COMPARE=(("read","mask"),("known","mask"),("read","fixed_read"),("known","fixed_known"),
            ("read","adaptive_robust"),("read","stay"),("mask","stay"),("robust","stay"),
            ("adaptive_robust","robust"),("fixed_read","stay"))
def calibrate_rc(out):
    setup(41910)
    weights,gain,taps=refit_feedback()
    kernel=[new_kernel(tuple(c))for c in weights]
    save(out/"models.npz",weights=weights,gain=np.array(gain))
    result(dict(feedback=weights.tolist(),gain=gain,taps=taps.tolist(),training=512,programme=288,
                train_force=FA_GRIDS["fit"][0],train_gain=SW_TRAIN))

def batch_rc(first,out):
    models=bank_models()
    d=dict(np.load(dep("calibrate")/"models.npz"))
    functions=[new_kernel(tuple(c))for c in d["weights"]]
    batch=[]
    for i in range(first,first+RC_B):
        r=centre_trial(i,RC_SEED,models,functions,float(d["gain"]))
        batch.append(r);print(i,r["runs"],r["checks"],flush=True)
    a=pack(batch)
    assert all(np.isfinite(v).all()for v in a.values())
    save(out/"data.npz",**a)
    result(dict(first=first,n=RC_B,runs=int(a["runs"].sum()),checks=int(a["checks"].sum())))

def gather_rc(out):
    jobs=[dict(np.load(dep(f"p{i}")/"data.npz"))for i in range(0,RC_N,RC_B)]
    merge=lambda k:np.concatenate([t[k]for t in jobs])
    allscores=merge("raw").transpose(0,2,1,3,4,5)
    choices=merge("choice").transpose(0,2,1,3)
    diag=merge("diagnostics")
    assert allscores.shape==(RC_N,3,2,2,8,40)
    table=[];action=[];info=[];tests=[];comparisons=[];upper=[]
    for i,role in enumerate(RC_ROLES):
        raw=allscores[:,:,:,i]
        sample=choices[:,:,:,i]
        truth=np.broadcast_to(np.arange(3)[None,:,None],sample.shape)
        def pick(label,moving):
            lookup=np.array([1,5,6]if moving else [1,2,3])
            return np.take_along_axis(raw,lookup[label][...,None,None],axis=3)[:,:,:,0,:]
        policies=(raw[:,:,:,0],raw[:,:,:,1],raw[:,:,:,4],pick(sample,False),pick(truth,False),
                  raw[:,:,:,7],pick(sample,True),pick(truth,True))
        base=policies[0]
        info.append(dict(controller=role,n=RC_N,conditions=RC_N*3,
                   correct=int((sample==truth).all(2).sum()),error_steady=int((sample[:,0]!=0).any(1).sum()),
                   density_disagreement=int((sample[:,:,0]!=sample[:,:,1]).sum())))
        for j,name in enumerate(RC_PLAN):
            a=diag[:,i,j]
            action.append(dict(controller=role,plan=name,n=RC_N,edited=int((a[:,5]>1.e-10).sum()),
                    mean_amp_rad=a[:,5].mean(),median_ms=np.median(a[:,-1]),p95_ms=np.quantile(a[:,-1],.95)))
        for b,other in enumerate(RC_ROLES):
            baseline=allscores[:,:,:,b,0]
            row={}
            for k,v in zip(RC_POLICY,policies):
                marks=joint_contact(v,baseline);delta=v-baseline
                q=marks["joint"].all(2)
                stats={a:int(f.any(2).sum())if a in ("burden","over5")else int(f.all(2).sum())for a,f in marks.items()}
                table.append(dict(controller=role,reference=other,selection=k,privileged=int("known"in k),
                      n=RC_N,conditions=q.size,**stats,all_three=int(q.all(1).sum()),
                      large=int((q&(delta[...,1]<-.01).all(2)).sum()),changed=int((abs(delta).max((2,3))>1.e-7).sum()),
                      force_N=v[...,0].mean(),slide_N=v[...,1].mean(),xy_mm=v[...,3].mean(),peak_N=v[...,4].mean(),
                      gain_N=-delta[...,0].mean(),gain_slide_N=-delta[...,1].mean(),
                      max_added_A=delta[...,28:34].max(),max_added_Nm=delta[...,34:40].max()))
                row[k]=np.column_stack((q.mean(1),marks["task"].all(2).mean(1),marks["burden"].any(2).mean(1),
                         delta[...,0].mean((1,2)),delta[...,1].mean((1,2)),delta[...,4].mean((1,2))))
            for ids in ((1,2,3),(1,5,6),(1,2,3,4,5,6,7)):
                v=raw[:,:,:,ids,:]
                flags=joint_contact(v,baseline[:,:,:,None])
                feasible=flags["joint"].all(2)
                large=feasible&((v-baseline[:,:,:,None])[...,1]<-.01).all(2)
                upper.append(dict(controller=role,reference=other,n=RC_N,conditions=RC_N*3,
                     indices="_".join(map(str,ids)),force=int(flags["force"].all(2).any(2).sum()),
                     motion=int(flags["kinematic"].all(2).any(2).sum()),task=int(flags["task"].all(2).any(2).sum()),
                     joint=int(feasible.any(2).sum()),best_fixed=int(feasible.sum(1).max(1).sum()),
                     all_three=int(feasible.all(1).any(1).sum()),large=int(large.any(2).sum())))
            if i!=b:continue
            for a,k in RC_COMPARE:
                for pos,field in enumerate(("joint","task","burden","force_N","slide_N","peak_N")):
                    tests.append((dict(controller=role,method=a,reference=k,metric=field),(row[a]-row[k])[:,pos]))
    for key,d in tests:
        h=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        comparisons.append(dict(**key,n=len(d),delta=d.mean(),lo=d.mean()-h,hi=d.mean()+h,lower=int((d<0).sum())))
    for name,records in (("control",table),("options",action),("detector",info),("pairs",comparisons),("limits",upper)):
        export(out/(name+".csv"),records)
    result(dict(seed=RC_SEED,n=RC_N,roles=RC_ROLES,plans=RC_PLAN,tests=len(tests),runs=int(merge("runs").sum()),
         checks=int(merge("checks").sum()),logical=int(np.prod(allscores.shape[:-1])),
         calibration=json.loads((dep("calibrate")/"result.json").read_text())))

def plan():
    verify_graph("dxprefixbarrier",True);verify_graph("dxsurrogate",True)
    jobs={"calibrate":Task("mx_dxreplan.py",("calibrate",),files=RC_FILES)}
    for i in range(0,RC_N,RC_B):jobs[f"p{i}"]=Task("mx_dxreplan.py",(i,),("calibrate",))
    jobs["summary"]=Task("mx_dxreplan.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    arg=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if arg=="calibrate":calibrate_rc(out)
    elif arg=="summary":gather_rc(out)
    else:batch_rc(int(arg),out)
