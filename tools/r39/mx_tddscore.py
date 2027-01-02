from mx_tddplan import (F,DIR,Task,verify,dep,result,export,Path,np,json,os,sys,POP,GROUP,job,METHODS)
from tdd_wave import assess,TYPE,LABELS,CMP
from tc_score import paired,holm
def plan():
    f=F+(DIR/"tddplan/summary/done.json",)
    q={job(r,i):Task("mx_tddscore.py",(r,i),files=f+(DIR/"tddplan"/job(r,i)/"done.json",))for r,i in POP[::GROUP]}
    q["summary"]=Task("mx_tddscore.py",("summary",),tuple(q));return q
def run(r,i,d,s="dev"):
    q=[];w=[];gap=0.;err=0.
    for j in range(len(d["y"])):
        a,b,c=assess(r,i+j,s,{k:x[j]for k,x in d.items()})
        q.append(a["results"]);w.append(a["policy_mrad"])
        gap=max(gap,b);err=max(err,c)
    return dict(metrics=np.stack(q),wire=np.stack(w)),dict(root=r,index=i,gap=gap,impulse_N=err)
def tables(a,wire,pop=POP):
    assert a.shape==(len(pop),2,len(METHODS),3,8)and np.isfinite(a).all()
    rows=[];pairs=[];parents=[];primary=[]
    roots=np.asarray(pop)[:,0]
    for j,method in enumerate(METHODS):
        for h,name in enumerate(("P1","P2")):
            u=a[:,h,j]
            for t,k in enumerate(TYPE):
                rows.append(dict(controller=name,method=method,outcome=k,n=len(pop),cmd_mrad=wire[:,j].mean()if h else 0.,
                         **dict(zip(LABELS,u[:,t].mean(0)))))
            if method in ("initial","transfer","levels","cross","classic4","raw_transfer"):
                for l,(r,i)in enumerate(pop):
                    parents.append(dict(root=r,parent=i,controller=name,method=method,shaft_mNm=u[l,0,3],
                            shaft_change_mNm=u[l,1,3],load_change_N=u[l,1,4],shaft_interaction_mNm=u[l,2,3]))
    for h,name in enumerate(("P1","P2")):
        for l,r in CMP:
            for t,k in enumerate(TYPE):
                for col in ("shaft_mNm","load_N","speed_mrad_s","normalized"):
                    c=LABELS.index(col)
                    v=a[:,h,METHODS.index(r),t,c]-a[:,h,METHODS.index(l),t,c]
                    row=dict(controller=name,left=l,right=r,outcome=k,metric=col,
                         **paired(v,np.arange(len(v)),roots,True))
                    pairs.append(row)
                    if (l,r)in CMP[:2]and t==1 and col=="shaft_mNm":primary.append(row)
    assert len(primary)==4
    holm(primary)
    return dict(scores=rows,tests=pairs,parents=parents)
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        Y=[];U=[];meta=[]
        for r,i in POP[::GROUP]:
            p=dep(job(r,i))
            with np.load(p/"score.npz")as f:Y.append(f["metrics"]);U.append(f["wire"])
            meta.append(json.loads((p/"result.json").read_text()))
        for k,t in tables(np.concatenate(Y),np.concatenate(U)).items():export(out/(k+".csv"),t)
        result(dict(n=len(POP),branches=len(POP)*10,closed_prefix_runs=len(POP)*4,
                max_gap=max(v["gap"]for v in meta),max_impulse_N=max(v["impulse_N"]for v in meta)))
    else:
        r,i=map(int,sys.argv[1:])
        with np.load(verify(DIR/"tddplan"/job(r,i))/"plans.npz")as f:d=dict(f)
        y,c=run(r,i,d);np.savez(out/"score.npz",**y);result(c)
