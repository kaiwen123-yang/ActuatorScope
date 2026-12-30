"""Fixed rankings on an identical menu. A proposal is chosen once per seed before seeing either future."""
from lh_select import *
from mx_lhmulti import COHORTS,TRIAL_FILES,N,tag
from scipy.stats import t as student
JFILES=tuple(dict.fromkeys(CHOICE_FILES+TRIAL_FILES+("lh_select.py","mx_lhmulti.py",DIR/"lhmulti/summary/done.json")))
def banks(section):
    rows=[dict(np.load(verify(DIR/"lhmulti"/tag(section,i,"d"))/"legal.npz"))for i in range(N)]
    return {k:np.stack([d[k]for d in rows])for k in rows[0]if k!="cmd"}
def outcomes(section):
    return np.stack([np.load(verify(DIR/"lhmulti"/tag(section,i,"t"))/"actual.npz")["y"]for i in range(N)])
def decide(section,out):
    setup(44100);d=banks(section);records=[]
    for j in range(3):
        tx={key:v[:,j]for key,v in d.items()}
        models=read_models(j)
        ids,p,t,g=decisions(tx,models)
        np.testing.assert_array_equal(ids[:,RULES.index(PRIMARY)],decisions(tx,models,True))
        assert ((ids==0)|(np.take_along_axis(tx["gain"],ids,axis=1)>0)).all()
        records.append(dict(ids=ids,p=p,quality=t,delta=g))
    save(out/"choices.npz",**{k:np.stack([q[k]for q in records],1)for k in records[0]})
    result(dict(section=section,methods=RULES,primary=PRIMARY))
def chosen(y,ids):
    index=ids[:,:,None,None,:,None]
    return np.take_along_axis(y,index,axis=4)
def describe(section,y,ids,names,reference,metrics,perseed,curves,tests):
    all_y=chosen(y,ids)
    z=y[...,:1,:40]
    flags=joint_contact(all_y[...,:40],z)
    signs={k:v.all(3)for k,v in flags.items()if k in ("force","kinematic","task","joint")}
    signs["large"]=signs["joint"]&((all_y[...,1]-z[...,1])<-.01).all(3)
    signs["burden"]=flags["burden"].any(3);signs["over5"]=flags["over5"].any(3)
    for group,idx in (("all",np.arange(N)),("unseen",np.flatnonzero(np.arange(N)%4>=2))):
        for j,name in enumerate(names):
            v=all_y[idx,:,:,:,j,:]
            each={k:mask[idx,:,:,j]for k,mask in signs.items()}
            r=dict(cohort=section,group=group,method=name,n=len(idx))
            metrics.append(dict(**r,issued_all=int((ids[idx,:,j]>0).all(1).sum()),
                  **{k:int(q.all((1,2)).sum())for k,q in each.items()if k not in ("burden","over5")},
                  any_joint=int(each["joint"].any((1,2)).sum()),
                  burden_any=int(each["burden"].any((1,2)).sum()),over5_any=int(each["over5"].any((1,2)).sum()),
                  full_N=v[...,0].mean(),slide_N=v[...,1].mean(),peak_N=v[...,4].mean(),xy_mm=v[...,3].mean(),
                  instant_N=v[...,40].mean()))
            for s,seed in enumerate(SEEDS):
                perseed.append(dict(**r,seed=seed,conditions=len(v)*2,**{k:int(q[:,s].sum())for k,q in each.items()},
                           twice=int(each["joint"][:,s].all(1).sum())))
            if name==reference:continue
            a=names.index(reference)
            for label,mask in signs.items():
                if label not in ("task","joint","burden","large"):continue
                q=mask[idx].all((1,2))if label!="burden"else mask[idx].any((1,2))
                tests.append((dict(cohort=section,group=group,method=reference,reference=name,metric=label),
                                q[:,a].astype(float)-q[:,j].astype(float)))
            for col,metric in ((0,"full_N"),(1,"slide_N"),(4,"peak_N")):
                tests.append((dict(cohort=section,group=group,method=reference,reference=name,metric=metric),
                              (all_y[idx,:,:,:,a,col]-v[...,col]).mean((1,2,3))))
        for j,key in enumerate(MENU):
            ix=names.index(reference)
            b=ids[idx,:,ix]==j
            curves.append(dict(cohort=section,group=group,slot=key,n=len(idx),active_seeds=int(b.sum()),
                 chosen_every=int(b.all(1).sum()),joint_every=int((b.all(1)&signs["joint"][idx,:,:,ix].all((1,2))).sum())))
def finish(out):
    rows=[];seeds=[];curves=[];tests=[];pairs=[]
    for section in COHORTS:
        y=outcomes(section)
        ids=np.load(dep(section)/"choices.npz")["ids"]
        assert ids.shape==(N,3,len(RULES))
        describe(section,y,ids,RULES,PRIMARY,rows,seeds,curves,tests)
    for r,d in tests:
        h=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        pairs.append(dict(**r,n=len(d),delta=d.mean(),lo=d.mean()-h,hi=d.mean()+h,lower=int((d<0).sum())))
    for k,tab in (("strict",rows),("conditions",seeds),("slots",curves),("pairs",pairs)):export(out/(k+".csv"),tab)
    result(dict(cohorts=COHORTS,n=N,tests=len(tests),primary=PRIMARY,rules=RULES,seeds=SEEDS))
def plan():
    for g in ("lhmulti","lhrisk"):verify_graph(g,True)
    jobs={k:Task("mx_lhjudge.py",(k,),files=JFILES)for k in COHORTS}
    jobs["summary"]=Task("mx_lhjudge.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":finish(out)
    else:decide(key,out)
