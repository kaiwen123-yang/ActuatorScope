"""One-way, history-locked policy registration. Physical outcome files are not inputs."""
from mx_ycforecast import (reader,read,entry,combos,SOURCE,ROOTS,POP,ARMS,task,tag,packseq,
          DIR,verify,dep,Task,Path,result,os,np,json,sys,export)
from mx_ycscene import FIELDS
from yc_solve import solve,FAMILY,T
from zp_move import record,collect,load_control,weigh,sw_sample,plant,ensemble
from mx_ybfit import F
Q0=tuple(dict.fromkeys(SOURCE+F+("mx_ycforecast.py","mx_ycplan.py","yc_solve.py","zu_core.py","wa_solver.py","zk_forecast.py",
          DIR/"ycforecast/summary/done.json",DIR/"ycscene/summary/done.json",
          *(DIR/"ycforecast"/entry(k,t)/"done.json"for k,t in combos()))))
def methods(t):return FAMILY if not t else ("physics","joint","direct")
SUFFIX=("aligned_physics","aligned_joint","small")
def acts(t):return (*methods(t),*SUFFIX)
def prepare(r,i,t):
    data=reader(r,i,t,(*FIELDS,"DG","cmd"))
    maps={k:read(k,t,r,i,("G","prob","votes"))for k,a in combos()if a==t}
    return data,maps
def initialize():return load_control(["fuse"]),weigh(),ensemble("joint")
def decision(r,i,t,models):
    m,weights,n=models;s=sw_sample(r,i);data,pred=prepare(r,i,t)
    rows=[]
    for j,w in enumerate(weights):
        a,d=collect(s,m,w[0],r,i,t)
        np.testing.assert_array_equal(d["cmd"],data["cmd"][j])
        v,c,p,geo,*_=record(a,d,n)
        x={k:data[k][j]for k in FIELDS}
        np.testing.assert_array_equal(p,x["past"])
        np.testing.assert_array_equal(c["past"],x["h"][:,72:])
        q={k:{n:z[j]for n,z in b.items()}for k,b in pred.items()}
        rows.append(solve(geo,x,data["DG"][j],q,v,methods(t)))
    plant.robot.cache_clear()
    return packseq(rows)
def plan():
    q={task(r,i,t):Task("mx_ycplan.py",(r,i,t),files=Q0+(DIR/"ycscene"/task(r,i,t)/"done.json",))
         for t in ARMS for r,i in POP}
    q["summary"]=Task("mx_ycplan.py",("summary",),tuple(q));return q
def report(out):
    rows=[]
    for t in ARMS:
        x=packseq([dict(np.load(dep(task(r,i,t))/"choice.npz"))for r,i in POP])
        z=x["alpha"];A=x["diagnostics"]
        size=abs(z@T.T).max(-1)*1.e3
        assert abs(size[:,:,-3]-size[:,:,-2]).max()<1.e-10
        for j,k in enumerate(acts(t)):
            use=size[:,:,j]>1.e-8
            rows.append(dict(tap=t,method=k,total=use.size,
                         candidate=int(A[:,:,j,0].sum())if j<len(methods(t))else "",
                         solved=int(A[:,:,j,1].sum())if j<len(methods(t))else "",
                         mean_mrad=float(size[:,:,j].mean()),max_mrad=float(size[:,:,j].max()),
                         active=int(use.sum()),parents=int(use.all(1).sum()),aligned=int((x["aligned"]>1.e-8).sum())))
    export(out/"policies.csv",rows)
    result(dict(parents=len(POP),histories=len(POP)*9,methods=len(rows),total=sum(x["total"]for x in rows),
                active=sum(x["active"]for x in rows),peak=max(x["max_mrad"]for x in rows)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:
        r,i,t=map(int,sys.argv[1:])
        z=decision(r,i,t,initialize());np.savez(out/"choice.npz",**z)
        result(dict(root=r,i=i,t=t,aligned=int((z["aligned"]>1.e-8).sum())))
