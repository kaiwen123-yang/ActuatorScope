"""W analytic single-actuator bound. No live device or R39 external evaluation."""
from wb_value import *
ROOTS=(4200031,4200032)
N=2048
STEP=256
REPS=32
F=FILES+("wb_value.py","mx_wbaxis.py")
NAMES=tuple(t[0]for t in MENUS)+("track","effort","own")
def labels():return [(r,k)for r in ROOTS for k in range(0,N,STEP)]
def tag(r,k):return "a"+str(r)+"_"+str(k)
def verify_forward():
    # This extra root is never used for evaluating the registered policies.
    r=62713;n=32;res=[]
    for steps in (40,80):
        inputs=params(r,n)
        y,x=simulate(inputs,steps,P[:4],K[:7])
        p,l,e,h=collect(n,r,steps)
        for v,o in ((x,p),(y[...,0],l),(y[...,1],e),(y[...,2],h)):
            res.append(float(abs(v.cpu().numpy()-o).max()))
    assert max(res)<1.e-10
    return res
def run(root,beg,out):
    x=params(root,N)[beg:beg+STEP]
    raw=np.random.default_rng([root,beg,62721]).normal(size=(STEP,2,REPS,4,2))
    parity=verify_forward()if not beg else []
    data,keys,check=batch(x,raw,full=True)
    assert tuple(keys)==NAMES
    np.savez(out/"parents.npz",**data)
    result(dict(root=root,first=beg,comparison=parity,**check))
def collect_all(out):
    entries=[];details=[]
    for r,k in labels():
        p=dep(tag(r,k));entries.append(dict(np.load(p/"parents.npz")))
        s=json.loads((p/"result.json").read_text())
        assert (s["root"],s["first"],s["n"])==(r,k,STEP)
        details.append(s)
    T={k:np.concatenate([d[k]for d in entries])for k in entries[0]}
    assert all(z.shape==(N*2,len(NAMES),len(OBS))and np.isfinite(z).all()for z in T.values())
    z=T["delta"]
    identity=abs(z-T["extra"]+T["paid"]).max()
    assert identity<1.e-9
    assert abs(z[:,:,0]).max()<1.e-9
    old=NAMES.index("old");own=NAMES.index("own")
    assert max(abs(z[:,old]).max(),abs(z[:,own]).max())<1.01e-7
    rows=[];tables=[];pairs=[];rare=[]
    for panel,p in (("all",slice(None)),("r31",slice(0,N)),("r32",slice(N,2*N))):
        for i,name in enumerate(NAMES):
            for j,(c,n)in enumerate(OBS):
                v={k:q[p,i,j]for k,q in T.items()}
                a=v["delta"];b=v["delta_fine"];total=v["total_fine"]
                q=dict(group=panel,method=name,packets=c,noise=n,n=len(a))
                rows.append(dict(**q,**{k:float(w.mean())for k,w in v.items()if k not in ("direct","selected")}))
                tables.append(dict(**q,switched=int((v["selected"]!=v["direct"]).sum()),positive=int((a>1.e-7).sum()),
                        over1=int((a>.1).sum()),fine_positive=int((b>1.e-7).sum()),fine_negative=int((b< -1.e-7).sum()),
                        fine_total=int((total>1.e-7).sum()),worst=float(b.min()),best=float(b.max()),
                        changed=int((v["changed"]>1.e-7).sum()),trial_won=int((v["first"]>1.e-7).sum()),
                        trial_lost=int((v["first"]< -1.e-7).sum())))
    # Stratified parent bootstrap. Repeated sensors, laws and time steps stay within a parent.
    rng=np.random.default_rng(62722)
    items=[];columns=[]
    for i,name in enumerate(NAMES):
        for j,(c,n)in enumerate(OBS):
            if c==0:continue
            for k in ("delta","paid","extra","delta_fine","total_fine","draw32","first"):
                items.append(dict(method=name,packets=c,noise=n,metric=k))
                columns.append(T[k][:,i,j])
    A=np.array(columns).T/float(N*2)
    records=[]
    for _ in range(32):
        w=np.hstack([rng.multinomial(N,np.full(N,1/N),size=500)for r in ROOTS])
        records.append(w@A)
    low,high=np.quantile(np.vstack(records),[.025,.975],axis=0)
    pairs=[dict(**entry,n=N*2,value=float(x.mean()),low=lo,high=hi)
       for entry,x,lo,hi in zip(items,columns,low,high)]
    for h in range(2*N):
        for j in (1,2):
            i=NAMES.index("both")
            if z[h,i,j]<=1.e-7:continue
            d,a=[int(T[k][h,i,j])for k in ("direct","selected")]
            rare.append(dict(root=ROOTS[h//N],parent=h%N,packets=OBS[j][0],
                direct="|".join(map(str,P[d])),active="|".join(map(str,P[a])),
                **{k:float(T[k][h,i,j])for k in ("extra","paid","delta","delta_fine","total_fine","first","draw32","changed","RMS","peak")}))
    export(out/"expected.csv",rows);export(out/"events.csv",tables);export(out/"intervals.csv",pairs)
    if rare:export(out/"opportunities.csv",rare)
    result(dict(roots=ROOTS,n=2*N,prefixes=len(P),tails=len(K),methods=len(NAMES),observations=len(OBS),
      checks=max(v["checks"]for v in details),counterexamples=sum(v["errors"]for v in details),
      memory_mb=max(v["memory"]for v in details),sensors=REPS,identity=float(identity),rare=len(rare),
      cpu_max=max(max(v["comparison"])for v in details if v["comparison"]),
      calls=sum(v["calls"]for v in details),bootstrap=16000))
def plan():
    tasks={tag(r,k):Task("mx_wbaxis.py",(r,k),files=F,gpu=6800)for r,k in labels()}
    tasks["summary"]=Task("mx_wbaxis.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":collect_all(out)
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
