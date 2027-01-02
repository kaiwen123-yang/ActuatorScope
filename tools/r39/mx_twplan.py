"""Frozen four-way intervention on direction construction, shared by three estimators."""
from mx_tqplan import F,TOP,DIR,Task,SPEC,tag,verify,dep,export,result,Path,np,json,os,sys
from tw_control import init,choices,plant,pack,NAMES,RULES,VERSIONS
ROOTS=(4920031,4920032)
POP=tuple((r,i)for r in ROOTS for i in range(96))
FILES=F+("mx_tqexec.py","mx_ttplan.py","tt_repair.py","tt_columns.py","mx_yadirect.py","tc_score.py",
        "tw_kernel.py","tw_control.py","mx_twplan.py","mx_twexec.py",DIR/"tvpeaks/summary/done.json",
        DIR/"ttlast/summary/done.json",TOP/"experiments/r39/tw_design.md")
def run(r,i,group="dev",indices=range(len(SPEC))):
    nets=init()
    a=pack([choices(r,i,*SPEC[j],nets,group)for j in indices])
    plant.robot.cache_clear()
    assert np.isfinite(a["proof"]).all()
    assert np.array_equal(a["leader"][:,:,:38],a["delta"][:,1:,:38])
    return a
def plan():
    d={tag(r,i):Task("mx_twplan.py",(r,i),files=FILES)for r,i in POP}
    d["summary"]=Task("mx_twplan.py",("summary",),tuple(d))
    return d
def report(out):
    v=[]
    for r,i in POP:
        with np.load(dep(tag(r,i))/"choice.npz")as f:
            v.append({k:f[k]for k in ("gap","proof","wall")})
    a=pack(v);rows=[]
    for h,k in enumerate(NAMES[1:]):
        for j in (0,1):
            sec=a["wall"][:,:,h,j].ravel()*1.e3
            act=a["proof"][:,:,h,j,2].ravel()
            rows.append(dict(method=k,stage=j,n=len(act),changed=int((act>0.).sum()),scale_mean=act.mean(),
                     ms50=np.median(sec),ms95=np.quantile(sec,.95),within275=int((sec<=275.).sum())))
    export(out/"plans.csv",rows)
    result(dict(parents=len(v),methods=NAMES,parts_max=float(a["gap"].max())))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:
        r,i=map(int,sys.argv[1:]);p=run(r,i)
        np.savez(out/"choice.npz",**p)
        result(dict(root=r,parent=i,gap=float(p["gap"].max())))
