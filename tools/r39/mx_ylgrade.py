"""Two-panel paired confirmation with direction/learning factorial interactions at equal constraints."""
from mx_ylexec import *
from mx_qxscore import scorevals
from dx_contactctl import joint_contact
from scipy.stats import binomtest
from qx_stats import export
TEST="coarse";PRIMARY="ref_wa"
SECONDARY=((TEST,"no_model"),(TEST,"no_metric"),(TEST,"ref_short"),(TEST,"ref_wide"),
            (TEST,"joint"),("match_model","match_physics"))
PAIRS=((TEST,PRIMARY),*SECONDARY,("no_metric","both_off"),("no_model","both_off"),
     *tuple((TEST,v)for v in ("both_off","anchor_off","slope_off","peak_off","equal","physics","robust","conservative","combined","small","blind","old_meter")))
def groups(P):
    n=len(P);a=np.arange(n)
    for k,s in (("all",a),("new_family",a[a%4>=2]),("fit_family",a[a%4<2])):
        yield k,s
    for t in range(0,n,144):
        yield "batch"+str(t//144+1),a[t:t+144]
        yield "novel_batch"+str(t//144+1),a[t:t+144][a[t:t+144]%4>=2]
    for t in range(0,n,72):yield str(P[t][0]),a[t:t+72]
    for d,g in enumerate(("memory","rate","play","reversal")):yield g,a[a%4==d]
def read_panel():
    y=[];errors=[]
    for r,i in POP:
        with np.load(verify(DIR/"ylexec"/tag(r,i))/"control.npz")as q:
            y.append(q["y"]);errors.append(q["errors"])
    return np.stack(y),np.stack(errors)
def bootstrap(data,I,seed):
    rng=np.random.default_rng(seed)
    U=np.array([i//72 for i in I])
    count=np.zeros((16000,data.shape[1]))
    for root in np.unique(U):
        H=I[U==root];n=len(H)
        count+=rng.multinomial(n,np.full(n,1./n),size=len(count))@data[H]
    return np.quantile(count/len(I),[.025,.975],axis=0)
def paired(P,y,L,pairs,secondary,cols,seed=66851):
    s=scorevals(y,y[:,:,:,:1])
    rows=[];interval=[];lookup={}
    fields=("task","joint","large","over5","slide_N","full_N","min_slide_N")
    names=[];effects=[]
    for a,b in pairs:
        for f in fields:
            v=s[f].astype(float)
            names.append((a,b,f));effects.append(v[:,L.index(a)]-v[:,L.index(b)])
    if cols:
        plus,offB,offC,offall=map(L.index,cols)
        for f in fields:
            v=s[f].astype(float)
            names.append(("BC_interaction","joint_minus_parts",f))
            effects.append(v[:,plus]-v[:,offB]-v[:,offC]+v[:,offall])
    D=np.stack(effects,1)
    for seq,(g,I)in enumerate(groups(P)):
        for j,k in enumerate(L):
            rows.append(dict(group=g,method=k,n=len(I),**{f:int(u[I,j].sum())if u.dtype==bool else float(u[I,j].mean())for f,u in s.items()}))
        if g not in ("all","new_family","fit_family","batch1","batch2","novel_batch1","novel_batch2"):continue
        ci=bootstrap(D,I,seed+seq)
        for j,(a,b,f)in enumerate(names):
            v=D[I,j];w=int((v>1.e-10).sum());l=int((v< -1.e-10).sum())
            exact=f in fields[:4] and a!="BC_interaction"
            p=binomtest(w,w+l).pvalue if w+l and exact else 1. if exact else ""
            r=dict(group=g,method=a,reference=b,metric=f,n=len(I),delta=v.mean(),low=ci[0,j],high=ci[1,j],
                   higher=w,lower=l,p=p,holm="")
            interval.append(r)
            if f=="joint"and g=="all"and (a,b)in secondary:lookup[(a,b)]=r
    assert len(lookup)==len(secondary)
    p0=0.
    for j,x in enumerate(sorted(lookup.values(),key=lambda a:a["p"])):
        p0=max(p0,min(1.,x["p"]*(len(secondary)-j)));x["holm"]=p0
    return s,rows,interval
def diagnostics(P,L,y,e,methods,s):
    report=[];coverage=[];proofs=[];events=[]
    z=joint_contact(y,y[:,:,:,:1]);burden=y[...,16:]-y[:,:,:,:1,16:]>1.e-7
    policy=[L.index(a)for a in methods if a not in ("blind","zero","old_meter")]
    for g,I in groups(P):
        for k in ("task","joint","force"):
            hits=z[k][I][:,:,:,policy]
            a=hits.all((1,2)).any(-1);b=hits.all(2).any(-1).all(1);c=hits.any(-1).all((1,2))
            coverage.append(dict(group=g,item=k,n=len(I),same=int(a.sum()),history=int(b.sum()),future=int(c.sum())))
        for k in methods:
            j=L.index(k);a=e[I,:,:,methods.index(k)]*1000.
            record=z["joint"][I,:,:,j]
            v=burden[I,:,:,j].any((1,2));lost=s["task"][I,j]&~s["joint"][I,j]
            report.append(dict(group=g,method=k,n=len(I),**dict(zip(("planned","actual","deviation","shadow","limited"),a.mean((0,1,2)))),
                 max_actual=a[...,1].max(),any=int(record.any((1,2)).sum()),single=int(record.sum()),
                 failed_after_task=int(lost.sum()),multi=int(((v.sum(-1)>1)&lost).sum())))
    for j,k in enumerate(L):
        for i in np.flatnonzero(s["joint"][:,j]):proofs.append(dict(root=P[i][0],parent=P[i][1],method=k,min_mN=1000.*s["min_slide_N"][i,j]))
        for i in np.flatnonzero(s["over5"][:,j]):
            base=y[i,:,:,0,16:];actual=y[i,:,:,j,16:];test=actual>1.05*base+1.e-7
            x=(actual-base)/np.maximum(1.e-12,base)
            h,m,v=np.unravel_index(np.where(test,x,-1.).argmax(),test.shape)
            events.append(dict(root=P[i][0],parent=P[i][1],method=k,history=h,rep=m//2,density=(2,4)[m%2],
                   axis=v%6+1,kind=("I","T","Ipeak","Tpeak")[v//6],base=base[h,m,v],actual=actual[h,m,v],
                   increase_percent=100.*x[h,m,v],delta=actual[h,m,v]-base[h,m,v]))
    return dict(behavior=report,coverage=coverage,success=proofs,severe=events)
def all_results(out):
    y,e=read_panel();assert np.array_equal(y[:,:,:,0],y[:,:,:,LABELS.index("zero")])
    s,a,b=paired(POP,y,LABELS,PAIRS,SECONDARY,("coarse","no_model","no_metric","both_off"))
    docs=dict(scores=a,contrasts=b,**diagnostics(POP,LABELS,y,e,POL,s))
    for k,v in docs.items():
        if v:export(out/(k+".csv"),v)
    j=LABELS.index(TEST)
    result(dict(roots=ROOTS,n=len(y),methods=len(LABELS),logical=int(np.prod(y.shape[:-1])),
       primary=TEST,comparator=PRIMARY,complete=int(s["joint"][:,j].sum()),
       novel=int(s["joint"][np.arange(len(y))%4>=2,j].sum()),severe=int(s["over5"][:,j].sum())))
def plan():
    f=SOURCE+("mx_ylgrade.py","mx_qxscore.py","qx_stats.py",DIR/"ylexec/summary/done.json")
    f+=tuple(DIR/"ylexec"/tag(r,i)/"done.json"for r,i in POP)
    return {"summary":Task("mx_ylgrade.py",files=f)}
if __name__=="__main__":all_results(Path(os.environ["MX_OUT"]))
