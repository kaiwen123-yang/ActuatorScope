from mx_tdc import INPUTS,TOP,DIR,Task,verify,dep,result,export,Path,np,json,os,sys
from tdd_wave import factor,forecast,machines,METHODS
from tl_plant import pack
ROOTS=(4892031,4892032);N=192
POP=tuple((r,i)for r in ROOTS for i in range(N))
GROUP=6
F=INPUTS+("mx_tdc.py","mx_tddplan.py","mx_tddscore.py","tdd_wave.py","tc_score.py",
     DIR/"tdc/summary/done.json",TOP/"experiments/r39/tdd_design.md")
def job(r,i):return "p%d_%d"%(r,i)
def plan():
    q={job(r,i):Task("mx_tddplan.py",(r,i),files=F)for r,i in POP[::GROUP]}
    q["summary"]=Task("mx_tddplan.py",("summary",),tuple(q));return q
def run(r,i,s="dev",n=GROUP,alpha=None):
    ratio=factor()if alpha is None else alpha
    nets=machines()
    data=[];gap=0.
    for j in range(i,i+n):
        pairs=[]
        for h in (0,1):
            v,g=forecast(r,j,s,nets,ratio,h);gap=max(gap,g);pairs.append(v)
        data.append(pack(pairs))
    z=pack(data)
    assert all(np.isfinite(x).all()for x in z.values())
    return z,dict(root=r,index=i,steps=n,gap=gap)
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        v=[json.loads((dep(job(r,i))/"result.json").read_text())for r,i in POP[::GROUP]]
        export(out/"predictions.csv",v)
        result(dict(n=len(POP),wire_gap=max(q["gap"]for q in v),alpha=factor(),models=METHODS,
              branches=len(POP)*10*len(METHODS)))
    else:
        x,c=run(*map(int,sys.argv[1:]));np.savez(out/"plans.npz",**x);result(c)
