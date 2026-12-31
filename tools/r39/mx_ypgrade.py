"""A frozen control, evaluation on four new roots, and a separate re-aggregation with old development panels."""
from mx_ypact import *
from mx_yigrade import BACKENDS,ROUTES,OPTIONS,evaluate,parent_metrics,GROUP,ROOTS as TWO,FIRST
from scipy.stats import binomtest
GF=F0+("mx_ypgrade.py","mx_yigrade.py","mx_wlgrade.py","mx_wfgrade.py",DIR/"ypact/summary/done.json",
       DIR/"yigrade/summary/done.json")
BEFORE=(*FIRST,*TWO)
GROUPS=("primary","extra","interior","endpoints","shift")
FIELDS=("joint","within","burden","over5","loss_mrad","gain_mrad","min_mrad")
def summarize(y,gate,starts):
    data={}
    for g in GROUPS:
        index=GROUP[g]
        s=parent_metrics(y,index)
        for k in FIELDS:data[g+"_"+k]=s[k]
        v=gate.reshape(len(y),32,8,len(ROUTES))[:,index]
        t=starts.reshape(len(y),32,8,3,3)[:,index]//49
        count=v.sum((1,2))
        data[g+"_activation"]=np.column_stack([count,(t[:,:,:,1,1]!=t[:,:,:,1,2]).sum((1,2)),
                       (t[:,:,:,1,1]!=t[:,:,:,1,0]).sum((1,2))])
    return data
def work(r,j,out):
    setup(67319);p=verify(DIR/"ypact"/which(r,j));records=json.loads((p/"result.json").read_text())["stamps"]
    vals=[];total=0
    for num,h in enumerate(range(j,j+4*STEP,STEP)):
        d,m=prepare(r,j,h);x=dict(np.load(p/(which(r,h)+".npz")))
        y=evaluate(d,m,x,r,h,records[num])
        total+=int(np.prod(y.shape[:-1]))
        vals.append(summarize(y,x["gate"],x["first"]))
    np.savez(out/"scores.npz",**{k:np.concatenate([a[k]for a in vals])for k in vals[0]})
    result(dict(n=4*STEP,root=r,j=j,logical=total,hashes=5*len(records)))
def contrasts():
    for model in BACKENDS:
        m="n64_"+model+"_"
        for label,a,b in (("channel",m+"AA",m+"NN"),("gate",model+"_r010",m+"NN"),
         ("replan",m+"NN",m+"DD"),("read_A",m+"AA",m+"AN"),("read_N",m+"NA",m+"NN"),
         ("coarse_nodes","n16_"+model+"_AA","n16_"+model+"_NN"),
         ("old","late_"+model+"_AA",model+"_look_seven"),("commit",m+"AA","n64_fixed_A")):
            yield model,label,a,b
def combine(roots):
    parts=[]
    for r in roots:
        for j in range(0,COUNT,4*STEP):
            if r in BEFORE:
                with np.load(verify(DIR/"yigrade"/which(r,j))/"values.npz")as a:parts.append(summarize(a["y"],a["gate"],a["first"]))
            else:parts.append(dict(np.load(dep(which(r,j))/"scores.npz")))
    return {k:np.concatenate([p[k]for p in parts])for k in parts[0]}
def intervals(x,seed):
    rng=np.random.default_rng(seed);m=len(x)//COUNT
    assert m*COUNT==len(x)
    samples=np.zeros((16000,x.shape[1]))
    for k in range(0,len(x),COUNT):
        for j in range(0,16000,500):
            q=rng.multinomial(COUNT,np.ones(COUNT)/COUNT,size=500)
            samples[j:j+500]+=q@x[k:k+COUNT]
    return np.quantile(samples/len(x),[.0125,.025,.975,.9875],0)
def report(out):
    X=combine(ROOTS);Z=combine(BEFORE)
    pooled={k:np.concatenate((X[k],Z[k]))for k in X}
    scores=[];pairs=[];by=[];alerts=[]
    tests=list(contrasts())
    for panel,data,roots in (("unseen",X,ROOTS),("pooled",pooled,(*ROOTS,*BEFORE))):
        for ig,g in enumerate(GROUPS):
            n=COUNT*len(roots);acts=data[g+"_activation"]
            def col(k):return data[g+"_"+k]
            for method in ("static","joint_look_seven","physics_look_seven","n64_fixed_D","n64_fixed_N","n64_fixed_A",
                    *(m+q for m in ("n64_physics_","n64_joint_")for q in ("DD","NN","AA")),
                    "physics_r010","joint_r010","late_physics_AA","late_joint_AA"):
                j=OPTIONS.index(method)
                scores.append(dict(panel=panel,group=g,method=method,n=n,**{k:float(col(k)[:,j].mean())
                   if col(k).dtype!=bool else int(col(k)[:,j].sum())for k in FIELDS}))
            for j,label in enumerate((*ROUTES,"A","N")):
                alerts.append(dict(panel=panel,group=g,method=label,n=n,instances=n*len(GROUP[g])*8,
                         changed=int(acts[:,j].sum()),parents=int((acts[:,j]>0).sum())))
            v=col("gain_mrad")
            diff=np.stack([v[:,OPTIONS.index(a)]-v[:,OPTIONS.index(b)]for _,_,a,b in tests],1)
            ci=intervals(diff,67378+ig)
            for j,(model,term,a,b)in enumerate(tests):
                z=diff[:,j];p=int((z>1.e-10).sum());l=int((z< -1.e-10).sum())
                pairs.append(dict(panel=panel,group=g,posterior=model,effect=term,method=a,reference=b,n=n,
                     mrad=z.mean(),low975=ci[0,j],high975=ci[3,j],low95=ci[1,j],high95=ci[2,j],median=np.median(z),
                     worst=z.min(),best=z.max(),improved=p,worse=l,p=binomtest(p,p+l).pvalue if p+l else 1.))
                if panel=="pooled"and g=="primary":
                    for h,r in enumerate(roots):
                        u=z[h*COUNT:h*COUNT+COUNT]
                        by.append(dict(root=r,role="old"if r in BEFORE else "new",posterior=model,term=term,n=COUNT,
                           mrad=u.mean(),better=int((u>1.e-10).sum()),worse=int((u< -1.e-10).sum())))
    for k,v in (("control",scores),("by_root",by),("contrast",pairs),("decisions",alerts)):export(out/(k+".csv"),v)
    a=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in pieces()]
    result(dict(n=sum(v["n"]for v in a),roots=ROOTS,pooled=len(pooled["primary_joint"]),methods=len(OPTIONS),
                logical=sum(v["logical"]for v in a),stamps=sum(v["hashes"]for v in a)))
def plan():
    q={which(r,j):Task("mx_ypgrade.py",(r,j),files=GF+assets(r,j)+(DIR/"ypact"/which(r,j)/"done.json",),
                         gpu=7000)for r,j in pieces()}
    older=tuple(DIR/"yigrade"/which(r,j)/"done.json"for r in BEFORE for j in range(0,COUNT,4*STEP))
    q["summary"]=Task("mx_ypgrade.py",("summary",),tuple(q),files=older)
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
