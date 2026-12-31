"""The same conditional slope and geometry with independent choices of packet transport and competing peaks."""
from mx_yqbank import *
from mx_yhseries import initialize,collect,record,plant,packseq
from yl_policy import fields
from yc_solve import envs,backtrack,recheck,T
from yo_policy import guard
from mx_ycscene import REFS
MAIN="hybrid"
BASIC=("coarse","peaks","meter","hybrid")
POL=(*BASIC,*("small_"+k for k in BASIC),"guard","guard_original","no_model","blind","zero")
F=S+("mx_yqplan.py","mx_yqbank.py","mx_yhseries.py","mx_ycscene.py","mx_ylplan.py","yh_policy.py","yc_solve.py",
    "wa_solver.py","zx_joint.py","yl_policy.py","yo_policy.py","zk_solve.py","dx_activeqp.cpp",DIR/"yqbank/summary/done.json")
def local(v,x,geo):
    s=envs(v,x);q={}
    audit=[]
    for name,mode in (("coarse","coarse"),("peaks","peak_off"),("no_model","no_model")):
        d,h=fields(x,geo,mode)
        q[name]=backtrack(s,x["past"],d)[0];audit.append(h)
    q["meter"]=q["coarse"];q["hybrid"]=q["peaks"]
    for k in BASIC:
        a=q[k]*.36
        q["small_"+k]=a if not a.any()or recheck(s,x["past"],(T@a).reshape(39,6))[0]else q[k]
    g=[]
    for k,m in (("guard","hybrid"),("guard_original","coarse")):
        r,t,w=guard(x,s,q[m]);q[k]=r;g.append([t,w])
    q.update(blind=q["hybrid"],zero=q["hybrid"]*0.)
    a=np.stack([q[k]for k in POL]);assert abs(a@T.T).max()<=.00080001
    return dict(alpha=a,checks=np.stack(audit),protection=np.array(g))
def policy(d,a):
    items={}
    for j,k in enumerate(POL):
        z=a[:,j];use=k in ("meter","hybrid","small_meter","small_hybrid","guard","no_model","blind")
        m=d["K"][:,: ,49:]if use else d["joint_M"]
        items[k]=((z@T.T).reshape(3,39,6),np.einsum("hqxa,ha->hqx",m.astype(float),z),"blind"if k=="blind"else "full")
    return d["cmd"],d["raw"].astype(float),items
def solve(r,i,models):
    m,weights,n=models;s=sw_sample(r,i);d=read(r,i);rows=[]
    for h,w in enumerate(weights):
        a,b=collect(s,m,w[0],r,i,0)
        np.testing.assert_array_equal(b["cmd"],d["cmd"][h])
        v,c,p,geo,*_=record(a,b,n)
        rows.append(local(v,{k:z[h]for k,z in d.items()},geo))
    plant.robot.cache_clear()
    return packseq(rows)
STRIDE=3
def indices():return range(0,len(POP),STRIDE)
def label(j):return "u"+str(j)
def dest(r,i):return DIR/"yqplan"/label(POP.index((r,i))//STRIDE*STRIDE)
def plan():
    q={label(j):Task("mx_yqplan.py",(j,),files=F+tuple(asset(r,i)for r,i in POP[j:j+STRIDE]))for j in indices()}
    q["summary"]=Task("mx_yqplan.py",("summary",),tuple(q));return q
def report(out):
    d=packseq([dict(np.load(dep(label(j//STRIDE*STRIDE))/(tag(r,i)+".npz")))for j,(r,i)in enumerate(POP)])
    a=d["alpha"];z=abs(a@T.T).max(-1)*1000.
    for h in (0,4):
        np.testing.assert_array_equal(a[:,:,h:h+2],a[:,:,h+2:h+4])
    p=d["checks"];g=d["protection"]
    result(dict(n=len(POP),methods=len(POL),qp=int(p[...,1].size),solved=int(p[...,1].sum()),target=float(z.max()),
       aligned=4*len(POP)*3,protected=(g[...,0]<1.).sum((0,1)).tolist(),held=(g[...,0]==0.).sum((0,1)).tolist()))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:
        setup(67510);m=initialize();j=int(sys.argv[1])
        for r,i in POP[j:j+STRIDE]:np.savez(out/(tag(r,i)+".npz"),**solve(r,i,m))
        result(dict(j=j,n=STRIDE))
