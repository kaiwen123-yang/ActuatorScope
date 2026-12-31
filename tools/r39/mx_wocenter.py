"""Before any physical scoring, seal the same preparations and two comparable continuous control actions."""
from mx_wtroutes import PRE,routes
from mx_wjcontrol import (F,DIR,verify,Task,result,dep,Path,os,sys,json,np,tag,setup,sw_sample,load,
    estimator,learned,gate_model,precommit,request,system,inputs,predict,prior,step,smaller,checked,packseq)
from wj_inverse import policy
from mx_wykernel import operator
from qx_stats import export
from mx_wdtrial import plant as plant0
ROOTS=(4380031,4380032)
PEOPLE=tuple((r,i)for r in ROOTS for i in range(72))
S=tuple(dict.fromkeys(PRE+F+("mx_wocenter.py","mx_wtroutes.py","mx_wjcontrol.py","wj_inverse.py",
    DIR.parents[1]/"work/experiments/r39/wo_center.md",DIR/"woservo/summary/done.json")))
N=3
def groups():return list(range(0,len(PEOPLE),N))
def label(j):return "t"+str(j)
def components():
    return (*setup(),load("joint"),estimator("joint"),estimator("recurrent"),learned("joint"),gate_model())
def planone(s,r,i,m,w,n,read,B,C,field,H,R,new,gate):
    tap=int(precommit(s,m,w,r,i,gate)[0][-1])*2
    ctx,L,b,c,obs=system(s,m,w,r,i,tap,n,read,B,C)
    assert tap==int(request(obs,gate)[0][-1])*2
    A,d,e,z=prior(ctx,b,c)
    q=predict(inputs(ctx[-1]),field)[0,0]
    old=smaller(ctx,step(ctx,b,c,A,d,q)[0],.65)
    x=ctx[-1]
    ray,proof=policy(x,operator(ctx[0][0]),new)
    learnedZ=smaller(ctx,checked(ctx,ray[0],b),.65)
    values=packseq([routes(ctx,u,H,R)for u in (old,learnedZ)])
    return dict(tap=tap,cmd=obs["cmd"],proof=e,invalid=proof["invalid"],**values)
def work(j,out):
    m,ws,*args=components();rows=[]
    for r,i in PEOPLE[j:j+N]:
        s=sw_sample(r,i)
        rows.append(packseq([planone(s,r,i,m,w[0],*args)for w in ws]))
        plant0.robot.cache_clear()
    d=packseq(rows)
    np.savez(out/"plans.npz",**d)
    result(dict(n=N,start=j,invalid=int(d["invalid"].sum()),probes=int(d["tap"].sum()/2),
        gap=float(max(d["proof"].max(),d["gap"].max())),causal=float(d["causal"].max())))
def plan():
    q={label(j):Task("mx_wocenter.py",(j,),files=S)for j in groups()}
    q["summary"]=Task("mx_wocenter.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        v=[json.loads((dep(label(j))/"result.json").read_text())for j in groups()]
        result(dict(n=sum(t["n"]for t in v),probes=sum(t["probes"]for t in v),maxgap=max(t["gap"]for t in v),
                  causal=max(t["causal"]for t in v),invalid=sum(t["invalid"]for t in v)))
    else:work(int(sys.argv[1]),out)
