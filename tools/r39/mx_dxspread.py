"""Do independent joint maps reduce loading, shift it, or remove tracking gains?"""
from dx_spread import *
ALLOC_N=96
ALLOC_SEED=4018341
BLOCK=2
AXES=("irms_A","trms_Nm","imax_A","tmax_Nm")
VALID_FIELDS=tuple([*range(7),9,10,11,13,14,15])
def simulate(first,out):
    W,cfg=weights(verify(DIR/"dxlawctl/models"))
    records=[];chosen=[]
    errors=[]
    for i in range(first,first+BLOCK):
        h=common(ALLOC_SEED,i,0)
        for s,profile in enumerate(PHASES):
            tr=trial(ALLOC_SEED,i,C_DRIVER[i%4],profile,shared=h)
            if not s:z,j=calibrate(tr)
            J=maps(tr)
            for sub in (2,4):
                tr["sim"].sub=sub
                v=[];actions=[]
                for k in CONTROLS_X:
                    score,a,u=spread_episode(tr,z,j,k,W,J)
                    if k=="base":prefix=u[:8]
                    np.testing.assert_allclose(u[:8],prefix,atol=1.e-12,rtol=0.)
                    assert np.max(abs(np.diff(u,axis=0)))<=.025000001
                    if i<4 and sub==2 and not s and k in ("base","boost","physical","neural"):
                        name={"base":"fixed","boost":"boost","physical":"physical","neural":"rollout_joint"}[k]
                        r,_=full_policy(tr,z,j,name,W,cfg["gate"])
                        diff=abs(r[-1]-u).max()
                        assert diff<2.e-9,(i,k,diff)
                        errors.append(diff)
                    v.append(score);actions.append(a)
                records.append(v);chosen.append(actions)
        plant.robot.cache_clear()
        print(i,len(records),flush=True)
    shape=(BLOCK,len(PHASES),2,len(CONTROLS_X))
    y=np.asarray(records).reshape(*shape,40)
    a=np.asarray(chosen).reshape(*shape,len(FORK_TICKS),2)
    save(out/"cases.npz",y=y,a=a)
    result(dict(first=first,n=BLOCK,checks=len(errors),maxerr=max(errors,default=0.),runs=int(np.prod(shape))))

def evaluate(out):
    folders=[dep(f"p{i}")for i in range(0,ALLOC_N,BLOCK)]
    trials=[dict(np.load(p/"cases.npz"))for p in folders]
    records=[json.loads((p/"result.json").read_text())for p in folders]
    y=np.concatenate([r["y"]for r in trials])
    a=np.concatenate([r["a"]for r in trials])
    assert np.isfinite(y).all()
    summary=[];axes=[];freq=[]
    for group,v in series(y):
        b=v[:,:,:,0]
        for k,name in enumerate(CONTROLS_X):
            x=v[:,:,:,k]
            d=x[...,16:]-b[...,16:]
            c=joint_contact(x,b)
            high=(x[...,16:]>1.05*b[...,16:]+DRY).reshape(*d.shape[:-1],4,6).any((2,3))
            j1=high[...,0];other=high[...,1:].any(-1)
            ct={q:int(s.any(2).sum())if q in ("burden","over5")else int(s.all(2).sum())for q,s in c.items()}
            assert ct["over5"]==(j1|other).sum()
            means=x.mean((0,1,2))
            summary.append(dict(method=name,group=group,parents=len(x),conditions=j1.size,**ct,
                joint5=int((c["task"]&~c["over5"]).all(2).sum()),only1=int((j1&~other).sum()),
                plus1=int((j1&other).sum()),except1=int((~j1&other).sum()),
                **{NAMES_C[q]:means[q]for q in VALID_FIELDS},worst_release=x[...,5].max(),
                worst_peak=x[...,4].max()))
            if group!="all":continue
            for m in range(24):
                delta=d[...,m].mean(2)
                axes.append(dict(method=name,axis=m%6+1,quantity=AXES[m//6],base=b[...,16+m].mean(),
                           level=x[...,16+m].mean(),delta=delta.mean(),median=np.median(delta),max=d[...,m].max(),
                           higher=int((d[...,m]>DRY).any(2).sum()),conditions=delta.size))
            choices=a[:,:,:,k]
            code=choices[...,0]
            for j,mapping in enumerate(("default","yaw","ends","weighted")):
                freq.append(dict(method=name,mapping=mapping,boost=int(((code>=5)&(choices[...,1]==j)).sum()),
                             no_boost_total=int((code<5).sum()),decisions=code.size))
    export(out/"full.csv",summary)
    export(out/"axes.csv",axes)
    export(out/"actions.csv",freq)
    contrasts=[("yaw","boost"),("ends","boost"),("weighted","boost"),("physical_yaw","physical"),
          ("physical_all","physical"),("neural_all","neural"),("neural_all","physical_all"),
          ("neural_limit","neural_all"),("neural_cost","neural_all"),("normal_only","physical"),
          ("neural","physical"),("physical_all","base"),("neural_all","base"),("normal_only","base")]
    tests=[]
    for lhs,rhs in contrasts:
        diff=(y[:,:,:,CONTROLS_X.index(lhs)]-y[:,:,:,CONTROLS_X.index(rhs)]).mean((1,2))
        for m in (0,1,2,3,4,5,6,9,*range(16,40)):
            q=NAMES_C[m]if m<16 else f"{AXES[(m-16)//6]}_J{(m-16)%6+1}"
            tests.append((dict(method=lhs,baseline=rhs,metric=q),diff[:,m]))
    tab=[]
    for line,d in tests:
        r=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        tab.append(dict(**line,n=len(d),delta=d.mean(),lo=d.mean()-r,hi=d.mean()+r,lower=int(sum(d<0))))
    export(out/"pairs.csv",tab)
    result(dict(seed=ALLOC_SEED,n=ALLOC_N,programs=C_DRIVER,profiles=PHASES,checks=sum(t["checks"]for t in records),
            maxerr=max(t["maxerr"]for t in records),decisions=int(a[:,:,0,...,0].size),
            flips=int((a[:,:,0]!=a[:,:,1]).any(-1).sum()),comparisons=len(tests),runs=sum(t["runs"]for t in records)))

def plan():
    verify_graph("dxlawctl",True)
    jobs={f"p{i}":Task("mx_dxspread.py",(i,),files=EXTRA_FILES)for i in range(0,ALLOC_N,BLOCK)}
    jobs["summary"]=Task("mx_dxspread.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);tag=sys.argv[1]
    if tag=="summary":evaluate(out)
    else:simulate(int(tag),out)
