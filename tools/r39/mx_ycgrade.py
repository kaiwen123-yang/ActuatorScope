"""Parent-wise scores for the actual causal run, registered reference controls and offline ceilings."""
from mx_ycexec import *
from mx_ycscene import tables,adjust,ROOTS
from qx_stats import panels,compare
from mx_qxscore import scorevals
from dx_contactctl import joint_contact
from scipy.stats import binomtest
TAGS=tuple(["c"+str(t)+"_"+name for t in ARMS for name in policies(t)])
ALL=(*LABELS,*TAGS)
MAIN="c0_joint"
BASE=("a0_wa","a0_short","a0_wide","a0_fraction","c0_physics")
def cell(r,i,t):
    p=verify(DIR/"ycexec"/task(r,i,t))
    with np.load(p/"closed.npz")as q:return q["y"],q["errors"]
def panels441():
    for g,ids in panels():
        yield dict(r31="4410031",r32="4410032").get(g,g),ids
def data():
    vals=[];errs=[]
    for r,i in POP:
        y,_=teacher(r,i);extra=[];measures=[]
        for t in ARMS:
            v,d=cell(r,i,t);extra.append(v);measures.append(d)
        vals.append(np.concatenate((y,*extra),2));errs.append(np.concatenate(measures,2))
    return np.stack(vals),np.stack(errs)
def key_pairs():
    a=[(MAIN,b)for b in BASE]
    a.extend([("c0_aligned_joint","c0_aligned_physics"),("c0_joint_equal","c0_joint"),("c0_physical_learned","c0_physics")])
    return a
def contrast():
    p=key_pairs()+[(MAIN,k)for k in TAGS if k not in (*BASE,MAIN)]
    p+= [("c0_oracle","c0_oracle_physics"),("a0_wa","a0_short")]
    for t in (2,3):
        a,b="c"+str(t),"a"+str(t)
        for f,g,r in ((a,"joint","c0_joint"),(b,"wa","a0_wa")):
            p.extend([(f+"_"+g,f+"_frozen"),(f+"_frozen",r),(f+"_"+g,r)])
    return list(dict.fromkeys(p))
def btest(s,out):
    rows=[]
    for a,b in key_pairs():
        for g,I in panels441():
            for f in ("joint","task","over5"):
                left=s[f][I,ALL.index(a)];right=s[f][I,ALL.index(b)]
                w=int((left&~right).sum());l=int((right&~left).sum())
                test=binomtest(w,l+w).pvalue if l+w else 1.
                rows.append(dict(method=a,reference=b,group=g,metric=f,n=len(I),yes_no=w,no_yes=l,p=test,holm=""))
    subset=[r for r in rows if r["group"]=="all"and r["metric"]=="joint"and r["method"]==MAIN and r["reference"]in BASE]
    assert len(subset)==len(BASE)
    p=np.array([r["p"]for r in subset]);order=p.argsort()
    adj=np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)).clip(0.,1.)
    for j,h in zip(order,adj):subset[j]["holm"]=h
    export(out/"paired.csv",rows)
def stage(y,out):
    parts={};paths=[];rows=[]
    for t in (2,3):
        for f,g in (("a","wa"),("c","joint")):
            natural=y[:,:,:,ALL.index(f+"0_"+g)]
            fixed=y[:,:,:,ALL.index(f+str(t)+"_frozen")]
            combined=y[:,:,:,ALL.index(f+str(t)+"_"+g)]
            h=y[:,:,:,ALL.index("a"+str(t)+"_hold")]
            origin=y[:,:,:,0]
            avg=lambda z:z.mean((1,2))
            within=scorevals(combined[:,:,:,None,:],h[:,:,:,None,:])
            before=scorevals(fixed[:,:,:,None,:],h[:,:,:,None,:])
            for g0,ids in panels441():
                rows.append(dict(policy=g,tap=t,group=g0,n=len(ids),within_task=int(within["task"][ids].sum()),
                      within_joint=int(within["joint"][ids].sum()),frozen_within=int(before["joint"][ids].sum()),
                      overall_joint=int(scorevals(combined[ids,:,:,None,:],origin[ids,:,:,None,:])["joint"].sum())))
            for name,j in (("slide",1),("full",0)):
                a=avg(natural[...,j]-fixed[...,j]);b=avg(fixed[...,j]-combined[...,j])
                c=avg(natural[...,j]-combined[...,j]);w=avg(origin[...,j]-h[...,j])
                assert abs(a+b-c).max()<1.e-12
                for label,arr in (("earlier",a),("new_plan",b),("end_to_end",c),("probe_only",w)):
                    for g0,ids in panels441():
                        v=arr[ids]*1.e3
                        rng=np.random.default_rng(65851);n=len(v)
                        chunks=[]
                        for block in (ids<72,ids>=72):
                            if block.sum():chunks.append(rng.choice(v[block],size=(10000,int(block.sum())),replace=True))
                        q=np.quantile(np.hstack(chunks).mean(1),[.025,.975])
                        paths.append(dict(policy=g,tap=t,group=g0,target=name,effect=label,n=n,
                            gain_mN=float(v.mean()),lo_mN=q[0],hi_mN=q[1],positive=int((v>1.e-7).sum()),negative=int((v< -1.e-7).sum())))
    export(out/"acquire.csv",paths);export(out/"within.csv",rows)
def burden(y,s,out):
    r=[]
    z=y[...,16:]-y[:,:,:,:1,16:]
    x=(z>1.e-7).any((1,2));causes=x.sum(-1);total=s["task"]&~s["joint"]
    assert np.array_equal(total,s["task"]&(causes>0))
    for g,I in panels441():
        for name in ("a0_short","a0_wa","a0_wide","c0_physics",MAIN,"c0_joint_pressure","c0_joint_equal","c0_oracle"):
            j=ALL.index(name);f=I[total[I,j]]
            for v in range(24):
                r.append(dict(method=name,group=g,channel=("I","T","Imax","Tmax")[v//6]+str(v%6+1),
                      n=len(I),task_fail_impacted=len(f),failed=int(x[f,j,v].sum()),
                      sole=int((x[f,j,v]&(causes[f,j]==1)).sum()),any_risk=int(x[I,j,v].sum())))
    export(out/"burden.csv",r)
def check_fit(y,z,s,out):
    cols=("command","realized","deviation","shadow","limit")
    units=[];groups=[]
    for g,I in panels441():
        for h,name in enumerate(TAGS):
            j=ALL.index(name);d=z[I,:,:,h]*1000.
            v=joint_contact(y[I,:,:,j],y[I,:,:,0])["joint"]
            units.append(dict(group=g,method=name,n=len(I),**{k+"_mrad":float(x)for k,x in zip(cols,d.mean((0,1,2)))},
                 max_actual_mrad=float(d[...,1].max()),p95_shadow_mrad=float(np.quantile(d[...,3],.95)),limit_cases=int((d[...,4]>1.e-7).sum()),
                 any=int(v.any((1,2)).sum()),first=int(v[:,0,0].sum()),each=int(v.sum()),joint=int(v.all((1,2)).sum())))
    export(out/"realized.csv",units)
def runall(out):
    y,e=data()
    assert np.array_equal(y[:,:,:,0],y[:,:,:,ALL.index("c0_zero")])
    ids=lambda ks:[ALL.index(k)for k in ks]
    original=ids(("a0_short","a0_wide","a0_wa","a0_fraction"))
    use=[ALL.index("c0_"+q)for q in acts(0)]
    key=dict(reference=original,direct=use,union=use+original,main=original+ids((MAIN,)),primary=ids((MAIN,"c0_physics")))
    s=tables(out,"all",y,ALL,contrast(),key)
    btest(s,out);stage(y,out);check_fit(y,e,s,out);burden(y,s,out);adjust(out,"441003")
    witness=[]
    for j,k in enumerate(ALL):
        for i in np.flatnonzero(s["joint"][:,j]):
            witness.append(dict(root=POP[i][0],parent=POP[i][1],method=k,min_slide_N=s["min_slide_N"][i,j],large=int(s["large"][i,j])))
    if witness:export(out/"passed.csv",witness)
    result(dict(n=len(y),methods=len(ALL),conditions=len(y)*12*len(ALL),proofs=len(witness),
           groups=ROOTS,primary=MAIN,novel=int(s["joint"][np.arange(144)%4>=2,ALL.index(MAIN)].sum()),
           full=int(s["joint"][:,ALL.index(MAIN)].sum())))
def plan():
    f=F+("mx_ycgrade.py","qx_stats.py","mx_qxscore.py","mx_zkcontrol.py","dx_contactctl.py",DIR/"ycexec/summary/done.json")
    f+=tuple(DIR/"ycexec"/task(r,i,t)/"done.json"for t in ARMS for r,i in POP)+tuple(DIR/"ycbench"/tag(r,i)/"done.json"for r,i in POP)
    return {"summary":Task("mx_ycgrade.py",files=f)}
if __name__=="__main__":runall(Path(os.environ["MX_OUT"]))
