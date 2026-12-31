"""Stress the prior plans on extra internal material and apparatus scenarios before the first packet.
This is a follow-up on known apparatuses. No historical scoring branch or active cost enters this screen."""
from mx_wfread import DIR,STEP,N,ROOTS,RF,PRE,GRID,SLOT,code,nodes,Task,result,dep,verify,np,torch,os,sys,json,Path,export,bank
import time
BASE=RF+("mx_wiguard.py",)
INDEX=[SLOT.index(k)for k in ("old","D","A")]
GUARDS=("original","nine","dense","broad")
def mesh():
    a=np.linspace(.95,1.05,5)
    b=np.linspace(0.,1.,33)
    make=lambda values:np.array([(j,k,z,.12,.006)for j in a for k in a for z in values])
    q=make(b[::4]);w=make(b[np.arange(len(b))%4!=0])
    rx=np.array([(j,d,x,y,z)for j in a[::2]for d in a[::2]for x in b[::4]for y in (.09,.15)for z in (.0055,.0065)])
    assert tuple(map(len,(q,w,rx)))==(225,600,324)
    return q,w,rx
def before(r,j):
    p=verify(DIR/"wfread"/code(r,j))
    with np.load(p/"decisions.npz")as t:
        return {k:t[k][:,INDEX]if k!="params"else t[k]for k in ("params","plans","eligible","blind")}
def guard(data,step=80):
    x=data["params"];pre=PRE[data["plans"]];idx=torch.arange(len(x),device="cuda")
    ref=torch.as_tensor(data["blind"][:,0].copy(),device="cuda")
    allowed=torch.as_tensor(data["eligible"],device="cuda").clone()
    a=[allowed.clone()];nodes=0
    for worlds in mesh():
        # Track all three criteria together; the same causal first schedule is used for each suffix.
        for pos in range(0,len(worlds),160):
            group=worlds[pos:pos+160]
            y=bank(x,pre,group,step)[-1]
            old=y[idx,0,:,ref,:3]
            for h in range(3):
                allowed&=(y[...,h]<=old[:,None,:,None,h]+1.e-7).all(2)
            assert allowed[idx,0,ref].all()
            nodes+=len(group)*len(x)*3*49
        a.append(allowed.clone())
    flags=torch.stack(a,1).cpu().numpy()
    assert not (flags[:,1:]&~flags[:,:-1]).any()
    return flags,nodes
def run(r,j,out):
    start=time.perf_counter();v=before(r,j)
    a,calls=guard(v)
    np.savez(out/"protected.npz",mask=a,plans=v["plans"],params=v["params"],blind=v["blind"])
    result(dict(root=r,j=j,n=len(a),calls=calls,seconds=time.perf_counter()-start,memory_mb=torch.cuda.max_memory_allocated()/1.e6))
def report(out):
    packs=[];m=[]
    for r,j in nodes():
        v=dep(code(r,j));packs.append(np.load(v/"protected.npz")["mask"])
        m.append(json.loads((v/"result.json").read_text()))
    a=np.concatenate(packs)
    print(a.shape)
    rows=[]
    for i,name in enumerate(GUARDS):
        for j,role in enumerate(("old","direct","active")):
            v=a[:,i,j]
            rows.append(dict(guard=name,policy=role,n=len(v),permitted=int(v.sum()),empty=int((~v.any(1)).sum()),
               removed=int((a[:,0,j]&~v).sum()),changed=int((a[:,0,j]&~v).any(1).sum())))
    export(out/"screen.csv",rows)
    result(dict(grid=[len(v)for v in mesh()],calls=sum(v["calls"]for v in m),n=len(a),peak_memory_mb=max(v["memory_mb"]for v in m)))
def plan():
    q={code(r,j):Task("mx_wiguard.py",(r,j),files=BASE+(DIR/"wfread"/code(r,j)/"done.json",),gpu=6500)for r,j in nodes()}
    q["summary"]=Task("mx_wiguard.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
