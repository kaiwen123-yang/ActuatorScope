"""Confirmatory simulation split. Freeze the smooth direction before running any trials in either cohort."""
from mx_lhgrid import *
from dx_hnoise import with_noise
ROOTS=(4040051,4040052)
FROZEN=("stay","margin","wide","free","smooth")
RANKS=FROZEN+("physical","row","robust")
SIGNATURE=MULTI+("mx_lhgrid.py",DIR/"lhgrid/summary/done.json")
def sufficient(packet,m,h):
    worlds=candidates(packet[0],m[1]["fuse"],m[3],HYPOTHESES[h])
    eye=np.ascontiguousarray(np.eye(44)[:,4:44]);info=[]
    for v in worlds:
        items=[linearise(dict(v,basis=np.ascontiguousarray(eye[:,j:j+8])))for j in range(0,40,8)]
        info.append(dict(items[0],G=np.concatenate([z["G"]for z in items],-1)))
    return info

def proposal(s,m,w,seed,i,j):
    packet,_,h,latest,cmd=origin(s,m,w,seed,i)
    prefix=packet[1]
    info=sufficient(packet,m,h)
    vals=[];moves=[];gain=[]
    for k in FROZEN:
        if k=="stay":a=np.zeros((44,6));v=0.
        else:
            ray=solve_grid(info,prefix,"old"if k in ("margin","wide")else k,.75 if k=="wide"else 0.)
            a,v=evaluate_ray(info,prefix,ray)
        tr,y=virtual(info[0]["estimate"],a)
        moves.append(a);gain.append(v);vals.append((intervals(tr),extend(y,prefix)))
    d=dict(moves=np.stack(moves),gain=np.array(gain),trace=np.stack([z[0]for z in vals]),values=np.stack([z[1]for z in vals]),
           obs=latest[0],hidden=latest[1],hyp=h,prior=prefix[0],past=prefix[1],cmd=cmd)
    ids,probs,quality,g=decisions({k:np.asarray([x])for k,x in d.items()},read_models(j))
    picks=np.array([ids[0,RULES.index(v)]for v in ("expanded","row","robust")])
    return dict(**d,picks=picks,risks=probs[0],effect=g[0])
def design_one(seed,i,out):
    m=load_control(["fuse"]);w=weigh();s=sw_sample(seed,i)
    d=pack([proposal(s,m,x[0],seed,i,j)for j,x in enumerate(w)])
    assert np.isfinite(d["effect"]).all()
    save(out/"plans.npz",**d)
    result(dict(parent=i,root=seed))
def identity(k,seed,i):return f"{k}{seed}_{i}"
def run_one(seed,i,out):
    d=dict(np.load(dep(identity("d",seed,i))/"plans.npz"))
    m=load_control(["fuse"]);w=weigh();s=sw_sample(seed,i)
    a=[];count=0
    for j,b in enumerate(w):
        seq=[]
        for rep in (0,1):
            for sub in (2,4):
                memo={};r=[];used=[]
                for k,v in enumerate(d["moves"][j]):
                    code=v.tobytes()
                    if code not in memo:
                        z=episode(s,m,b[0],seed,i,rep,sub,forced=v)
                        if not k:
                            base=z
                            if sub==2:np.testing.assert_array_equal(base["cmd"][:25],d["cmd"][j])
                        np.testing.assert_array_equal(base["cmd"][:25],z["cmd"][:25])
                        np.testing.assert_array_equal(base["proof"],z["proof"])
                        memo[code]=(z["y"],float(abs(base["cmd"]-z["cmd"]).max()))
                        count+=1
                    q,u=memo[code];r.append(q);used.append(u)
                ids=np.r_[np.arange(len(FROZEN)),d["picks"][j]]
                seq.append(dict(y=np.stack(r)[ids],edit=np.array(used)[ids]))
        a.append({k:v.reshape(2,2,*v.shape[1:])for k,v in pack(seq).items()})
    values=pack(a);assert np.isfinite(values["y"]).all()
    save(out/"eval.npz",**values)
    result(dict(root=seed,i=i,runs=count))
def grade_new(out):
    per=[];report=[];tests=[];pairs=[];witness=[];motors=[];labels=[];meta={}
    for seed in ROOTS:
        roots=[dep(identity("t",seed,i))for i in range(L)]
        d=pack([dict(np.load(r/"eval.npz"))for r in roots])
        sig=pack([dict(np.load(dep(identity("d",seed,i))/"plans.npz"))for i in range(L)])
        y=d["y"];base=y[...,:1,:40]
        flags=joint_contact(y[...,:40],base)
        assert y.shape==(L,3,2,2,len(RANKS),41)
        true=flags["joint"].all(3)
        taskok=flags["task"].all(3)
        force=flags["force"].all(3)
        large=true&((y[...,1]-base[...,1])<-.01).all(3)
        allowed=true[...,1:5].all(2).any(2).all(1)
        meta[str(seed)]=dict(n=L,upper=int(allowed.sum()),runs=sum(json.loads((r/"result.json").read_text())["runs"]for r in roots))
        for j,name in enumerate(RANKS):
            z=y[:,:,:,:,j,:40];diff=z-y[:,:,:,:,0,:40]
            use=d["edit"][...,j]>1.e-10
            win=true[...,j].all((1,2))
            assert not (win&~allowed).any()
            report.append(dict(cohort=seed,method=name,n=L,issued=int(use.all((1,2,3)).sum()),force=int(force[...,j].all((1,2)).sum()),
                 task=int(taskok[...,j].all((1,2)).sum()),joint=int(win.sum()),large=int(large[...,j].all((1,2)).sum()),
                 any_joint=int(true[...,j].any((1,2)).sum()),over5=int(flags["over5"][...,j].any((1,2,3)).sum()),
                 full_N=z[...,0].mean(),slide_N=z[...,1].mean(),xy_mm=z[...,3].mean(),peak_N=z[...,4].mean()))
            for ix in np.flatnonzero(win):
                delta=diff[ix]
                witness.append(dict(cohort=seed,method=name,parent=int(ix),family=int(ix%4),min_full_drop_N=-delta[...,0].max(),
                         min_slide_drop_N=-delta[...,1].max(),mean_slide_drop_N=-delta[...,1].mean(),
                         worst_rms_A=delta[...,16:22].max(),worst_rms_Nm=delta[...,22:28].max(),
                         worst_peak_A=delta[...,28:34].max(),worst_peak_Nm=delta[...,34:40].max(),
                         smallest_edit_rad=d["edit"][ix,...,j].min()))
            for s in range(3):
                per.append(dict(cohort=seed,method=name,seed=43201+s,n=L,futures=2*L,task=int(taskok[:,s,:,j].sum()),
                     joint=int(true[:,s,:,j].sum()),both=int(true[:,s,:,j].all(1).sum()),large=int(large[:,s,:,j].sum())))
            if name in ("smooth","margin","robust","row"):
                for k in range(24):
                    r=diff[...,16+k].max(3)
                    motors.append(dict(cohort=seed,method=name,axis=1+k%6,quantity=("rms_A","rms_Nm","peak_A","peak_Nm")[k//6],
                              increases=int((r>DRY).sum()),conditions=r.size,maximum=r.max()))
        for name in ("margin","wide","free","stay","robust","row"):
            a=RANKS.index("smooth");b=RANKS.index(name)
            for col,k in ((0,"full_N"),(1,"slide_N"),(3,"xy_mm"),(4,"peak_N")):
                tests.append((dict(root=seed,reference=name,metric=k),(y[...,a,col]-y[...,b,col]).mean((1,2,3))))
        # Independent motor-sign transfer test, scored in the actual new feedback loop.
        real=y[:,:,:,:,1:5,16:40]-base[...,16:40]
        active=sig["gain"][:,:,None,None,1:5,None]>0.
        up=real>DRY
        for name,score in (("signed",sig["effect"][:,:,1:5,4:28]>DRY),
                    ("aware",sig["risks"][:,:,1:5]>.32)):
            hit=score[:,:,None,None]
            for k in range(24):
                pos=up[...,k];p=hit[...,k];mask=active[...,0]
                labels.append(dict(cohort=seed,method=name,axis=k%6+1,quantity=("rms_A","rms_Nm","peak_A","peak_Nm")[k//6],
                    positive=int((pos&mask).sum()),miss=int((pos&~p&mask).sum()),
                    other=int((~pos&mask).sum()),alarm=int((~pos&p&mask).sum())))
    for r,v in tests:
        h=student.ppf(1.-.025/len(tests),L-1)*v.std(ddof=1)/np.sqrt(L)
        pairs.append(dict(**r,n=L,delta=v.mean(),lo=v.mean()-h,hi=v.mean()+h))
    for k,t in (("strict",report),("seeds",per),("axes",motors),("exceptions",witness),("pairs",pairs),("signs",labels)):
        if t:export(out/(k+".csv"),t)
    result(dict(roots=meta,primary="smooth",witnesses=len(witness),tests=len(tests)))
def plan():
    verify_graph("lhgrid",True)
    tasks={}
    for i in range(L):
        for s in ROOTS:
            tasks[identity("d",s,i)]=Task("mx_lhconfirm.py",("d",s,i),files=SIGNATURE)
    for i in range(L):
        for s in ROOTS:tasks[identity("t",s,i)]=Task("mx_lhconfirm.py",("t",s,i),(identity("d",s,i),))
    tasks["summary"]=Task("mx_lhconfirm.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":grade_new(out)
    elif key=="d":design_one(int(sys.argv[2]),int(sys.argv[3]),out)
    else:run_one(int(sys.argv[2]),int(sys.argv[3]),out)
