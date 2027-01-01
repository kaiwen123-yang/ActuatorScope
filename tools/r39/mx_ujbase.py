"""Reproduce frozen reference plans on 476. No scored trajectory is loaded."""
from mx_ylbank import (S,setup,load_all,loadnets,generate,packseq,collect,record,sw_sample,plant,DIR,TOP,
    Task,verify,dep,result,tag,np,Path,os,json,sys)
from yl_policy import fields,T,envs,backtrack
ROOTS=(4760031,4760032)
POP=tuple((r,i)for r in ROOTS for i in range(144)if i%4>=2)
F=tuple(dict.fromkeys(S+("mx_ylbank.py","mx_ylplan.py","yl_policy.py","yh_policy.py","yc_solve.py","wa_solver.py",
   "zu_core.py","zk_solve.py","dx_activeqp.cpp","vc_queue.py","zk_pool.py","mx_tmux.sh","mx_vcbase.py","mx_vnbase.py","mx_udbase.py",TOP/"experiments/r39/uj_plan.md",DIR/"uegrade/summary/done.json",DIR/"vngrade/summary/done.json",DIR/"vigrade/summary/done.json",DIR/"yyclosed/summary/done.json")))
def make(r,i,nets,models):
    d,b=generate(r,i,nets,models);m,weights,n,*_=models;s=sw_sample(r,i);plans=[]
    for j,w in enumerate(weights):
        a,h=collect(s,m,w[0],r,i,0)
        np.testing.assert_array_equal(h["cmd"],d["cmd"][j])
        v,c,p,geo,*_=record(a,h,n);x={k:q[j]for k,q in d.items()}
        z=envs(v,x);rows=[]
        for k in ("coarse","no_model"):
            direction,proof=fields(x,geo,k)
            u,meta=backtrack(z,p,direction)
            rows.append(u)
        plans.append(rows)
    alpha=np.array(plans);assert abs(alpha@T.T).max()<=.00080001
    plant.robot.cache_clear()
    return dict(d,alpha=alpha),b
def chunk(j):return "g"+str(j)
def group(r,i):return chunk(POP.index((r,i))//3*3)
def read(r,i):
    with np.load(verify(DIR/"ujbase"/group(r,i))/(tag(r,i)+".npz"))as f:return dict(f)
def plan():
    q={chunk(j):Task("mx_ujbase.py",(j,),files=F)for j in range(0,len(POP),3)}
    q["summary"]=Task("mx_ujbase.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(chunk(j))/"result.json").read_text())for j in range(0,len(POP),3)]
        result(dict(n=sum(q["n"]for q in a),gap=max(q["gap"]for q in a),roots=ROOTS))
    else:
        j=int(sys.argv[1]);setup(66742);m=load_all();nets=loadnets();g=[]
        for r,i in POP[j:j+3]:
            d,b=make(r,i,nets,m);np.savez(out/(tag(r,i)+".npz"),**d);g.append(b["gap"])
        result(dict(n=len(g),gap=max(g)))
