"""Only the fixed edits from the design nodes are permitted in the two fresh replay branches."""
from dx_multinoise import *

def design_one(i,out):
    d=design_mn(MN_SEED,i,*direction_programs())
    assert all(np.isfinite(x).all()for x in d.values())
    save(out/"decision.npz",**d)
    result(dict(i=i,count=d["runs"],active=int((d["ratio"]>0.).sum())))

def check_one(i,out):
    options=np.load(dep(f"d{i}")/"decision.npz")["edit"]
    assert options.shape==(6,44,6)and not options[:,:5].any()
    models=bank_models();count=0
    shift=JOINT_FACTORS[i//12%3]
    table=[];records=[]
    for tr in worlds_mn(MN_SEED,i,True):
        for sub in (2,4):
            q,p,r=run_mn(tr,models,shift,np.zeros((44,6)),sub)
            count+=1;records.append(p)
            outcomes=[q];memo={}
            for a in options:
                if not np.any(a):outcomes.append(q.copy());continue
                if a.tobytes()not in memo:
                    y,path,_=run_mn(tr,models,shift,a,sub)
                    np.testing.assert_array_equal(path,p)
                    memo[a.tobytes()]=y;count+=1
                outcomes.append(memo[a.tobytes()])
            table.append(outcomes)
    for j in (0,1):np.testing.assert_array_equal(records[j],records[j+2])
    values=np.array(table).reshape(2,2,7,40)
    assert np.isfinite(values).all()
    save(out/"scores.npz",y=values)
    result(dict(i=i,count=count))

def grade_mn(out):
    data=np.stack([np.load(dep(f"t{i}")/"scores.npz")["y"]for i in range(MN_N)])
    records=[dict(np.load(dep(f"d{i}")/"decision.npz"))for i in range(MN_N)]
    join=lambda key:np.stack([r[key]for r in records])
    selected=join("ratio")>0.
    stats=[];tests=[];pairs=[];scores=[]
    base=data[:,:,:,0]
    for j,method in enumerate(MN_NAMES):
        other=data[:,:,:,j+1]
        d=other-base
        flags=joint_contact(other,base)
        q=flags["joint"].all(2)
        task=flags["task"].all(2)
        over=flags["burden"].any(2)
        large=q&(d[...,1]<-.01).all(2)
        assert not q[~selected[:,j]].any()
        stats.append(dict(method=method,n=MN_N,conditions=MN_N*2,proposed=int(join("direction")[:,j//2].sum()),
                    shared_direction=int(join("negative")[:,j//2].sum()),admitted=int(selected[:,j].sum()),
                    mean_ratio=join("ratio")[:,j].mean(),mean_design_gain_N=join("predicted")[:,j].mean(),
                    task=int(task.sum()),joint=int(q.sum()),lost=int(over.sum()),over5=int(flags["over5"].any(2).sum()),
                    repeated=int(q.all(1).sum()),above01=int(large.sum()),repeated_above01=int(large.all(1).sum()),
                    mean_full_gain_N=-d[...,0].mean(),mean_slide_gain_N=-d[...,1].mean(),mean_peak_delta_N=d[...,4].mean(),
                    max_added_A=d[...,28:34].max(),max_added_Nm=d[...,34:40].max()))
        scores.append(np.column_stack((q.mean(1),q.all(1),task.mean(1),over.mean(1),d[...,1].mean((1,2)))))
    for a,b in ((1,0),(2,0),(3,2),(4,0),(5,4),(5,0),(5,1),(5,3)):
        for m,field in enumerate(("joint","repeat","task","burden","slide_N")):
            tests.append((dict(method=MN_NAMES[a],reference=MN_NAMES[b],metric=field),(scores[a]-scores[b])[:,m]))
    for meta,q in tests:
        h=student.ppf(1.-.025/len(tests),len(q)-1)*q.std(ddof=1)/np.sqrt(len(q))
        pairs.append(dict(**meta,n=MN_N,delta=q.mean(),lo=q.mean()-h,hi=q.mean()+h))
    export(out/"transfer.csv",stats);export(out/"pairs.csv",pairs)
    result(dict(seed=MN_SEED,n=MN_N,policies=MN_NAMES,tests=len(tests),
                design_runs=int(join("runs").sum()),test_runs=sum(json.loads((dep(f"t{i}")/"result.json").read_text())["count"]for i in range(MN_N)),
                logical_test=int(np.prod(data.shape[:-1])),step=FD_EPS))

def plan():
    verify_graph("dxdirectional",True)
    jobs={f"d{i}":Task("mx_dxmultinoise.py",("design",i),files=MN_FILES)for i in range(MN_N)}
    for i in range(MN_N):jobs[f"t{i}"]=Task("mx_dxmultinoise.py",("check",i),(f"d{i}",))
    jobs["summary"]=Task("mx_dxmultinoise.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":grade_mn(out)
    elif key=="design":design_one(int(sys.argv[2]),out)
    else:check_one(int(sys.argv[2]),out)
