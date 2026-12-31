"""Paired exploratory cones on known QY systems; only first plant model for screening."""
from zk_solve import *
from mx_qymenu import GRID,name
from qx_stats import export
from mx_flow import verify
KEYS=("hold","nr","prior","shift","correct","noisy","band","pose","lever","peaks","margin","broad","tail","pose_only","task_only","material")
def plan_one(r,i,m,w,nets):
    s=sw_sample(r,i);a,d=prep(s,m,w,r,i);base=support(a,d)
    oldfile=verify(DIR/"qymenu"/name(r,i))/"legal.npz"
    with np.load(oldfile)as q:
        np.testing.assert_array_equal(q["cmd"][0],d["cmd"])
        nr=q["moves"][0,1,5:];gain=q["gain"][0,1]
    B=spline();b=[derive(q,B,extra=(j==1))for j,q in enumerate(designs(a,d,m,nets))]
    settings=[([0],{}),([1],{}),([2],{}),([1,3,4],{}),([1,3,4,5,6],{}),([1],dict(null=3.)),
        ([1],dict(bias=4.,width=2.)),([1],dict(alt=True)),([1,3,4],dict(bias=2.,effort=.35)),
        ([1],dict(axis=.45,width=5.)),([1],dict(window=np.r_[np.ones(20),np.repeat(2.,19)])),
        ([1],dict(task=0.)),([1],dict(null=0.)),([7],{})]
    z=[np.zeros_like(nr),nr];gain=[0.,gain];diag=[]
    for indices,params in settings:
        pack0=[b[j]for j in indices]
        u=direction(pack0,base,a.geom,a.ref["qr"][25:],**params)
        v,g,k,n=screen(pack0,u,base)
        z.append(v);gain.append(g);diag.append((k,n,abs(u).max()))
    assert len(z)==len(KEYS)
    plant.robot.cache_clear()
    return dict(z=np.stack(z),gain=np.array(gain),diagnostics=np.array(diag))
def build(r,i,out):
    m=load_control(["fuse"]);w=weigh()[0][0];nets=ensemble("joint")
    d=pack([plan_one(r,j,m,w,nets)for j in (i,i+1)])
    save(out/"legal.npz",**d)
    result(dict(first=i,root=r,nonzero=int((d["gain"]>0).sum())))
def execute(r,i,out):
    m=load_control(["fuse"]);w=weigh()[0][0]
    with np.load(dep(name(r,i))/"legal.npz")as f:z=f["z"]
    rows=[];calls=0
    for j,v in enumerate(z):
        s=sw_sample(r,i+j);records=[]
        for rep in (0,1):
            q=[];memo={}
            for u in v:
                k=u.tobytes()
                if k not in memo:memo[k]=simulated(s,m,w,r,i+j,u,rep);calls+=1
                q.append(memo[k])
            records.append(q)
        rows.append(records);plant.robot.cache_clear()
    y=np.array(rows);assert np.isfinite(y).all()
    save(out/"truth.npz",y=y);result(dict(root=r,first=i,calls=calls))
def grade(out):
    nodes=[name(r,i)for r,i in GRID if i%2==0]
    y=np.concatenate([np.load(dep("act"+k)/"truth.npz")["y"]for k in nodes])
    g=np.concatenate([np.load(dep(k)/"legal.npz")["gain"]for k in nodes])
    flags=joint_contact(y,y[:,:,:1]);v=y[:,:,:1,1]-y[...,1]
    tests=dict(force=flags["force"].all(1),task=flags["task"].all(1),joint=flags["joint"].all(1),
       large=(flags["joint"]&(v>.01)).all(1),big=(v>.01).all(1),over5=flags["over5"].any(1))
    rows=[]
    for j,k in enumerate(KEYS):
        rows.append(dict(method=k,n=len(y),active=int((g[:,j]>0).sum()),pred_N=g[:,j].mean(),
                real_N=v[:,:,j].mean(),**{key:int(f[:,j].sum())for key,f in tests.items()}))
    rows.append(dict(method="any",n=len(y),active=int((g>0).any(1).sum()),pred_N=g.max(-1).mean(),
        real_N=v.mean(1).max(1).mean(),**{key:int(f.any(1).sum())for key,f in tests.items()}))
    export(out/"cone.csv",rows);result(dict(n=len(y),calls=sum(json.loads((dep("act"+k)/"result.json").read_text())["calls"]for k in nodes)))
def plan():
    f=SOLVE+("mx_qymenu.py","qx_stats.py")
    jobs={}
    for r,i in GRID:
        if i%2:continue
        k=name(r,i)
        jobs[k]=Task("mx_zkcone.py",("pre",r,i),files=f+tuple(DIR/"qymenu"/name(r,j)/"done.json" for j in (i,i+1)))
        jobs["act"+k]=Task("mx_zkcone.py",("act",r,i),(k,))
    jobs["summary"]=Task("mx_zkcone.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:dict(pre=build,act=execute)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
