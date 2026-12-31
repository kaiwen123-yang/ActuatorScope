"""Single-history CPU inference, including posterior, decision and suffix command construction.
Exclude offline schedule search, initialization, external communication and simulator scoring."""
from mx_wfread import (DIR,RF,Path,sys,os,json,KEYS,METHODS,SLOT,load,forecast,verify,result,dep,torch,
                       np,Task,bank,acquire,COUNT,REPEAT,PRE,GRID,K,code,nodes,ROOTS,checksum,export)
import time
from wf_sim import DENSE
NAMES=("active","active_physics","direct")
def command(x,h):
    _,G,B,D,v=x;t=np.arange(2,13)
    return v*.08-.145*np.minimum(t/8.,1.)+(.01+B/G)*np.where(t<=8,-.145/.16,0.)+D/G*K[h,(t>8).astype(int)]
@torch.no_grad()
def choose(tag,model,u,slot,criteria,signal,cost,valid,allowed):
    p=forecast(tag,model,u,slot,signal,criteria).double()[0,0]
    rank=(p@cost).masked_fill(~valid,torch.inf)
    ix=int(rank.argmin())
    return ix,command(allowed,ix)
def replay(r,out):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    init=time.perf_counter();model=load("joint")
    cold=time.perf_counter()-init;rows=[];gaps=[]
    for root,j in nodes():
        if r!=root:continue
        src=verify(DIR/"wfread"/code(r,j));d=dict(np.load(src/"decisions.npz"))
        data=d["params"];pre=PRE[d["plans"]]
        hx=acquire(r,j,data,pre)
        assert checksum(hx)==json.loads((src/"result.json").read_text())["digest"]
        h=hx.cpu().float()
        f,s,prior=bank(data,pre,GRID,40)
        f=f.cpu().float();prior=prior.cpu()
        u=torch.as_tensor(data,dtype=torch.float32);p=torch.as_tensor(pre,dtype=torch.float32)
        prior=prior[...,0]
        for key in NAMES:
            i=KEYS.index(key);_,z,tag=METHODS[i]
            for a in range(len(data)):
                idx=(j+a)%8
                args=(tag,model,u[a:a+1],p[a:a+1,z],f[a:a+1,z].contiguous(),h[a:a+1,z,idx,:1].contiguous(),
                     prior[a,z].contiguous(),torch.as_tensor(d["eligible"][a,z]),data[a])
                if j==0 and a==0:
                    for _ in range(5):choose(*args)
                start=time.perf_counter_ns()
                choice,v=choose(*args)
                ms=(time.perf_counter_ns()-start)*1.e-6
                locked=d["tail"][a,i,idx,0]
                gap=abs(v-command(data[a],locked)).max()
                assert d["eligible"][a,z,choice]
                rows.append([i,ms,int(choice==locked),gap])
    a=np.array(rows)
    np.savez(out/"clock.npz",rows=a)
    result(dict(root=r,n=len(a),cold_load_s=cold))
def close(out):
    a=np.vstack([np.load(dep(str(r))/"clock.npz")["rows"]for r in ROOTS])
    records=[]
    for k in NAMES:
        t=a[a[:,0]==KEYS.index(k)]
        v=t[:,1]
        records.append(dict(method=k,n=len(v),p50_ms=np.median(v),p95_ms=np.quantile(v,.95),max_ms=v.max(),
                 misses=int((v>20.).sum()),equal=int(t[:,2].sum()),max_command_rad=t[:,3].max()))
    export(out/"dispatch.csv",records)
    result(dict(n=len(a),models=NAMES,misses=int((a[:,1]>20.).sum()),equal=int(a[:,2].sum()),
        load_s=[json.loads((dep(str(r))/"result.json").read_text())["cold_load_s"]for r in ROOTS]))
def plan():
    jobs={}
    for r in ROOTS:
        f=RF+tuple(DIR/"wfread"/code(a,j)/"done.json"for a,j in nodes()if a==r)
        jobs[str(r)]=Task("mx_wfclock.py",(r,),files=f,gpu=3850)
    jobs["summary"]=Task("mx_wfclock.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:replay(int(sys.argv[1]),out)
