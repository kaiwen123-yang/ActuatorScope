"""Pre-screen controls and policy proposals, with three shared-noise counterfactual executions."""
from nr_actions import *
BLOCK=3
def index(part,j):return 4*(j//2)+j%2 if part!="dev"else j
def batches(part):return [part+str(i)for i in range(0,DATA[part][1],BLOCK)]
def sample(part,j,m,w):
    root=DATA[part][0];i=index(part,j)
    s=sw_sample(root,i)
    q=design(s,m,w,root,i)
    cmd=q.pop("cmd")
    lab=[];calls=0;errors=[]
    for r in range(3):
        memo={};d=[];a=[]
        for k,z in enumerate(q["moves"]):
            token=z.tobytes()
            if token not in memo:
                ref=capture(s,m,w,root,i,z,r)
                if not k:base=ref
                np.testing.assert_array_equal(ref["cmd"][:25],cmd)
                field,gap=paired(base,ref)
                memo[token]=(ref["scores"],field);calls+=1;errors.append(gap)
            y,b=memo[token];a.append(y);d.append(b)
        lab.append(dict(y=np.stack(a),exact=np.stack(d)))
    plant.robot.cache_clear()
    return q,dict(**pack(lab),calls=calls,parent=i,gap=np.max(errors,0))
def block(part,k,out):
    m=load_control(["fuse"]);w=bundles();x=[];y=[]
    for j in range(k,k+BLOCK):
        a,b=sample(part,j,m,w);x.append(a);y.append(b)
    x,y=pack(x),pack(y)
    assert all(np.isfinite(t).all()for t in (*x.values(),*y.values()))
    save(out/"legal.npz",**x);save(out/"truth.npz",**y)
    result(dict(part=part,i=k,ids=y["parent"].tolist(),calls=int(y["calls"].sum()),
           gap=y["gap"].max(0).tolist(),active=int((x["gain"]>0.).sum())))
def close():
    groups={}
    for part,(root,n)in DATA.items():
        rows=[json.loads((dep(k)/"result.json").read_text())for k in batches(part)]
        ids=sum([r["ids"]for r in rows],[])
        assert len(set(ids))==len(ids)==n and ids==[index(part,j)for j in range(n)]
        groups[part]=dict(n=n,seed=root,executed=sum(r["calls"]for r in rows),logical=n*3*len(NAMES),
            active=sum(r["active"]for r in rows),families=np.bincount(np.array(ids)%4,minlength=4).tolist(),
            error=np.max([r["gap"]for r in rows],0).tolist())
    result(dict(groups=groups,names=NAMES,futures=3))
def plan():
    verify_graph("lhconfirm",True)
    tasks={j:Task("mx_nrdata.py",(part,int(j[len(part):])),files=FILES)for part in DATA for j in batches(part)}
    tasks["summary"]=Task("mx_nrdata.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    if sys.argv[1]=="summary":close()
    else:block(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
