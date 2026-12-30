"""Confirm the fixed common direction and its per-motor variants on two additional independent batches."""
from nr_direction import *
from mx_flow import verify_graph
REFERENCE="joint"
PAIRS=(("joint","smooth"),("joint","free"),("reweighted","joint"),("guided","all9"),
       ("all9","joint"),("all9_free","free"),("shield","joint"),("rank","joint"),("physical","joint"))
def generate(root,i,out):
    s=sw_sample(root,i);m=load_control(["fuse"]);w=weigh()
    plans=pack([advice(s,m,w[j][0],root,i,j)for j in range(3)])
    assert np.isfinite(plans["weight"]).all()
    save(out/"plans.npz",**plans)
    result(dict(root=root,parent=i))
def evaluate(root,i,out):
    plans=dict(np.load(dep(job(root,i,"d"))/"plans.npz"))
    s=sw_sample(root,i);m=load_control(["fuse"]);w=weigh()
    rows=[];calls=0
    for j in range(3):
        seq=[]
        for r in (0,1):
            for sub in (2,4):
                memo={};vals=[];actual=[]
                for v in plans["moves"][j]:
                    token=v.tobytes()
                    if token not in memo:
                        a=capture(s,m,w[j][0],root,i,v,r,sub);calls+=1
                        if not memo:
                            base=a
                            if sub==2:np.testing.assert_array_equal(a["cmd"][:25],plans["cmd"][j])
                        paired(base,a)
                        memo[token]=(a["scores"],abs(a["cmd"]-base["cmd"]).max())
                    value,edit=memo[token];vals.append(value);actual.append(edit)
                idx=np.r_[np.arange(len(vals)),plans["picks"][j]]
                seq.append(dict(y=np.stack(vals)[idx],applied=np.array(actual)[idx]))
        rows.append({k:t.reshape(2,2,*t.shape[1:])for k,t in pack(seq).items()})
    v=pack(rows);assert np.isfinite(v["y"]).all()
    save(out/"actual.npz",**v)
    result(dict(root=root,i=i,calls=calls))
def close_confirm(out):
    rows=[];seeds=[];witness=[];pairs=[];tests=[];bound=[];meta={}
    for root in FOLLOW:
        q=[dep(job(root,i,"t"))for i in range(N)]
        a=pack([dict(np.load(v/"actual.npz"))for v in q])
        d=pack([dict(np.load(dep(job(root,i,"d"))/"plans.npz"))for i in range(N)])
        y=a["y"][...,:40];b=y[...,:1,:]
        flags=joint_contact(y,b)
        ok={k:v.all(3)for k,v in flags.items()if k in ("joint","force","task")}
        ok["large"]=ok["joint"]&((y[...,1]-b[...,1])<-.01).all(3)
        peak_bad=flags["over5"].any(3)
        meta[str(root)]=dict(n=N,runs=sum(json.loads((p/"result.json").read_text())["calls"]for p in q),
                         logical=N*3*4*len(CONTROL))
        for k,z in ok.items():
            for w,end in (("single_gain",4),("common",7),("extended",10)):
                valid=z[...,1:end]
                bound.append(dict(root=root,stage=w,metric=k,n=N,per_condition=int(valid.any(-1).sum()),
                     upper=int(valid.all(2).any(-1).all(1).sum()),same_slot=int(valid.all((1,2)).any(-1).sum())))
        for j,k in enumerate(RULES_C):
            z=y[...,j,:]
            counters={key:int(state[...,j].all((1,2)).sum())for key,state in ok.items()}
            rows.append(dict(root=root,method=k,n=N,issued=int((a["applied"][...,j]>1.e-10).all((1,2,3)).sum()),
                 **counters,ever=int(ok["joint"][...,j].any((1,2)).sum()),over5=int(peak_bad[...,j].any((1,2)).sum()),
                 full_N=z[...,0].mean(),slide_N=z[...,1].mean(),peak_N=z[...,4].mean(),xy_mm=z[...,3].mean()))
            for l in range(3):
                counts={key:int(t[:,l,:,j].sum())for key,t in ok.items()}
                seeds.append(dict(root=root,method=k,n=N,futures=N*2,seed=SEEDS[l],**counts,
                    burden=int(flags["burden"][:,l,:,:,j].any(2).sum()),both=int(ok["joint"][:,l,:,j].all(1).sum())))
            for i in np.flatnonzero(ok["joint"][...,j].all((1,2))):
                delta=z[i]-b[i,...,0,:]
                ids=d["picks"][i,:,j-len(CONTROL)]if j>=len(CONTROL)else np.full(3,j)
                witness.append(dict(root=root,parent=i,method=k,slots=" ".join(map(str,ids)),
                     smallest_full_drop_N=-delta[...,0].max(),smallest_slide_drop_N=-delta[...,1].max(),
                     mean_slide_drop_N=-delta[...,1].mean(),minimum_edit_rad=a["applied"][i,...,j].min()))
        for method,ref in PAIRS:
            j,k=map(RULES_C.index,(method,ref))
            for name,v in (("task",ok["task"]),("joint",ok["joint"]),("large",ok["large"])):
                z=v.all((1,2)).astype(float)
                tests.append((dict(root=root,method=method,reference=ref,metric=name),z[:,j]-z[:,k]))
            for name,loc in (("full_N",0),("slide_N",1),("peak_N",4)):
                tests.append((dict(root=root,method=method,reference=ref,metric=name),
                    (y[...,j,loc]-y[...,k,loc]).mean((1,2,3))))
    for row,t in tests:
        h=student.ppf(1.-.025/len(tests),len(t)-1)*t.std(ddof=1)/np.sqrt(len(t))
        pairs.append(dict(**row,n=len(t),delta=t.mean(),lo=t.mean()-h,hi=t.mean()+h,lower=int((t<0.).sum())))
    for name,values in (("strict",rows),("seeds",seeds),("cases",witness),("ceiling",bound),("pairs",pairs)):
        if values:export(out/(name+".csv"),values)
    result(dict(roots=meta,reference=REFERENCE,tests=len(tests),witnesses=len(witness)))
def plan():
    verify_graph("nrresult",True)
    jobs={job(r,i,"d"):Task("mx_nrconfirm.py",("d",r,i),files=ARM_FILES)for i in range(N)for r in FOLLOW}
    for i in range(N):
        for r in FOLLOW:jobs[job(r,i,"t")]=Task("mx_nrconfirm.py",("t",r,i),(job(r,i,"d"),))
    jobs["summary"]=Task("mx_nrconfirm.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":close_confirm(out)
    elif key=="d":generate(int(sys.argv[2]),int(sys.argv[3]),out)
    else:evaluate(int(sys.argv[2]),int(sys.argv[3]),out)
