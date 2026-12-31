"""Primary comparison in the new development panel, with the full 12-condition requirement."""
from mx_yhexec import *
from mx_qxscore import tables,scorevals
from mx_zkcontrol import adjust
from dx_contactctl import joint_contact
from scipy.stats import binomtest
from qx_stats import compare,panels
PRIOR=["ref_"+k for k in REFS]
MAIN="robust"
CORE=("ref_wa","ref_short","ref_wide","physics","joint")
LABELS=tuple(PRIOR)+POL
def read_one(r,i):
    b,wire=original(r,i)
    with np.load(verify(DIR/"yhexec"/tag(r,i))/"closed.npz")as t:
        return np.concatenate((b,t["y"]),2),t["errors"]
def read_all():return tuple(map(np.stack,zip(*(read_one(r,i)for r,i in POP))))
def samples():
    for g,i in panels():yield {"r31":str(ROOTS[0]),"r32":str(ROOTS[1])}.get(g,g),i
    for i,g in enumerate(("memory","rate","play","reversal")):yield g,np.flatnonzero(np.arange(144)%4==i)
def exact(out,L,s,main,core,extra):
    rows=[]
    for a,b in [(main,k)for k in core]+extra:
        for g,I in samples():
            for k in ("joint","task","over5"):
                m=s[k][I,L.index(a)];v=s[k][I,L.index(b)]
                win=int((m&~v).sum());loss=int((v&~m).sum())
                p=binomtest(win,win+loss).pvalue if win+loss else 1.
                rows.append(dict(method=a,reference=b,group=g,metric=k,n=len(I),left=int(m.sum()),right=int(v.sum()),recovered=win,
                           lost=loss,p=p,adjusted=""))
    keep=[x for x in rows if x["group"]=="all"and x["metric"]=="joint"and x["method"]==main and x["reference"]in core]
    assert len(keep)==len(core)
    low=0.
    for j,x in enumerate(sorted(keep,key=lambda v:v["p"])):
        low=max(low,min(1.,x["p"]*(len(core)-j)));x["adjusted"]=low
    export(out/"exact.csv",rows)
def evidence(out,L,y,method_names,errors,s):
    rows=[];channels=[];proofs=[]
    fail=(y[...,16:]-y[:,:,:,:1,16:]>1.e-7).any((1,2))
    stats=joint_contact(y,y[:,:,:,:1])
    force=stats["force"].all((1,2));pose=stats["kinematic"].all((1,2));task=s["task"];passed=s["joint"]
    for g,I in samples():
        for j,k in enumerate(L):
            t=dict(group=g,method=k,n=len(I),force=int(force[I,j].sum()),pose=int(pose[I,j].sum()),
                 task=int(task[I,j].sum()),joint=int(passed[I,j].sum()),large=int(s["large"][I,j].sum()),
                 over5=int(s["over5"][I,j].sum()),multi=int((task[I,j]&(fail[I,j].sum(-1)>1)).sum()),
                 slide_mN=s["slide_N"][I,j].mean()*1000.,min_mN=s["min_slide_N"][I,j].mean()*1000.,
                 logical=int(stats["joint"][I,:,:,j].sum()),any=int(stats["joint"][I,:,:,j].any((1,2)).sum()),
                 dose_mrad="",realized_mrad="",deviation_mrad="",correction_mrad="",limited_mrad="")
            if k in method_names:
                z=errors[I,:,:,method_names.index(k)]*1000.
                t.update(dict(zip(("dose_mrad","realized_mrad","deviation_mrad","correction_mrad","limited_mrad"),z.mean((0,1,2)))))
            rows.append(t)
            if g in ("all","new_family"):
                ids=I[task[I,j]&~passed[I,j]]
                for p in range(24):
                    f=fail[ids,j,p]
                    channels.append(dict(group=g,method=k,channel=("I","T","Ipeak","Tpeak")[p//6]+str(p%6+1),
                             n=len(I),affected=len(ids),failed=int(f.sum()),sole=int((f&(fail[ids,j].sum(-1)==1)).sum())))
    for j,k in enumerate(L):
        for i in np.flatnonzero(passed[:,j]):
            proofs.append(dict(root=POP[i][0],parent=POP[i][1],method=k,min_mN=1000.*s["min_slide_N"][i,j],large=int(s["large"][i,j])))
    export(out/"stages.csv",rows);export(out/"load.csv",channels)
    if proofs:export(out/"success.csv",proofs)
def runall(out):
    y,d=read_all();assert np.array_equal(y[:,:,:,0],y[:,:,:,LABELS.index("zero")])
    extra=[("match_new","match_phy"),("match_joint","match_prior"),("joint","physics"),("joint","ref_wa"),
           ("wide","joint"),("joint_firm","joint"),("robust","stress"),("robust","unguarded"),
           ("robust","ideal_hold"),("robust","physical_packet"),("robust","no_feedback")]
    L=LABELS
    pairs=list(dict.fromkeys([(MAIN,k)for k in L if k!=MAIN]+extra))
    menus=dict(ref=list(range(1,len(PRIOR))),primary=[L.index(k)for k in (*CORE,MAIN)],all_causal=[L.index(k)for k in MODES],
             union=[L.index(k)for k in (*PRIOR[1:],*MODES)])
    s=tables(out,"test",y,L,pairs,menus)
    exact(out,L,s,MAIN,CORE,extra);evidence(out,L,y,POL,d,s)
    adjust(out,"443003")
    a=L.index(MAIN)
    result(dict(roots=ROOTS,n=len(y),methods=len(L),conditions=int(np.prod(y.shape[:-1])),primary=MAIN,
       task=int(s["task"][:,a].sum()),joint=int(s["joint"][:,a].sum()),novel=int(s["joint"][np.arange(144)%4>=2,a].sum())))
def plan():
    f=F+("mx_yhgrade.py","mx_qxscore.py","mx_zkcontrol.py","qx_stats.py",DIR/"yhexec/summary/done.json")
    f+=tuple(DIR/k/tag(r,i)/"done.json"for k in ("yhexec","yhbench")for r,i in POP)
    return {"summary":Task("mx_yhgrade.py",files=f)}
if __name__=="__main__":runall(Path(os.environ["MX_OUT"]))
