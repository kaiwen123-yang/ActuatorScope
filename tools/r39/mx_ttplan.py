"""Matched delayed measurements after a common first action."""
from mx_tqplan import (F,POP,TOP,DIR,Task,SPEC,tag,verify,dep,export,result,Path,np,json,os,sys)
from tt_repair import RULES,init,branch,pack,plant,NAMES
FILES=F+("tt_repair.py","mx_ttexec.py","mx_tqexec.py","mx_ttplan.py","mx_yadirect.py","tc_score.py",
         TOP/"experiments/r39/tt_design.md",DIR/"tqplan/summary/done.json",DIR/"tqexec/summary/done.json")
def plan():
    q={tag(r,i):Task("mx_ttplan.py",(r,i),files=FILES+(DIR/"tqplan"/tag(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_ttplan.py",("summary",),tuple(q))
    return q
def run(r,i,indices=None):
    nets=init();a=[]
    with np.load(verify(DIR/"tqplan"/tag(r,i))/"choice.npz")as f:p=dict(f)
    for j,(h,rep,den)in enumerate(SPEC):
        if indices is None or j in indices:
            a.append(branch(r,i,h,rep,den,nets,{k:z[j]for k,z in p.items()}))
    plant.robot.cache_clear()
    return pack(a)
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        v=[]
        for r,i in POP:
            with np.load(dep(tag(r,i))/"update.npz")as f:v.append({k:f[k]for k in ("gap","wall","proof","steps")})
        a=pack(v);t=a["wall"]*1.e3
        rows=[]
        for j,m in enumerate(RULES):
            for s,name in enumerate(("stale","again","warm")):
                x=t[:,:,j,s,:].reshape(-1,2);active=a["proof"][:,:,j,s,2].ravel()>0.
                nums=a["steps"][:,:,j,s].reshape(-1,2)
                rows.append(dict(rule=m,stage=name,n=len(x),changed=int(active.sum()),
                    fit50=np.median(x[:,0]),act50=np.median(x[:,1]),ms50=np.median(x.sum(1)),
                    ms95=np.quantile(x.sum(1),.95),within275=int((x.sum(1)<=275).sum()),steps=int(nums.sum())))
        export(out/"times.csv",rows)
        result(dict(parents=len(v),names=NAMES,max_gap=float(a["gap"].max())))
    else:
        r,i=map(int,sys.argv[1:]);a=run(r,i);np.savez(out/"update.npz",**a)
        result(dict(root=r,parent=i,gap=float(a["gap"].max())))
