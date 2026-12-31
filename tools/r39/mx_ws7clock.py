"""Time single-history decision work without pretending to model CAN or the low-level hardware.
Only previously committed programs can determine which readings may be supplied."""
from mx_ws7act import F,which,chunks,ROOTS,STEP,DIR,Task,dep,verify,torch,load,np,Path,sys,os,json,result,export
from ws7_grid import COUNT,triple,noise,GRID,K,PRE,REPEAT,origin,DENSE,cuda,NOISE
from ws7_policy import probability,forecast,LABELS
from scipy.special import softmax
from time import perf_counter
G=F+("ws7_grid.py","ws7_policy.py","mx_ws7act.py","mx_ws7clock.py",DIR/"ws7score/summary/done.json")
def order(x,a,i,j):
    _,G,B,D,v=x;t=np.arange(i,j+1)-4
    return v*.08-.145*np.minimum(t/8.,1.)+(.01+B/G)*np.where(t<=8,-.145/.16,0.)+D/G*(.5*a-1.5)
def update(w,y,mu):
    e=(mu-y)/np.tile(NOISE,len(y)//2)
    return softmax(np.log(np.maximum(w,1.e-200))-.5*(e*e).sum(-1))
@torch.no_grad()
def first(pre,f,weights,law,inputs,y,info,cal):
    x,m,h=inputs
    P=forecast("joint",law,x,m,y,h).double()[0,0].numpy()
    cost=(P@pre.reshape(27,343)).reshape(7,49)
    Z=f.reshape(7,49)
    v=np.where(Z,cost,np.inf).min(1)
    q=v.argmin();k=q
    if info:
        limit=v[q];best=v.copy()
        for b in np.flatnonzero(Z.any(1)):
            H=pre[:,b].reshape(27,49)[:,Z[b]]
            if P@H.min(1)>=limit-1.e-9:continue
            z=(weights[b]*P)@H
            best[b]=z.min(1).sum()
        if best[q]-best.min()>1.e-9:k=int(best.argmin())
    return P,k,order(cal,k,6,8)
def second(x,b,P,y,H,C,mask):
    post=update(P,y,H[:,b,0,8:14])
    score=post@C[:,b].reshape(27,-1)
    t=np.where(mask[b].reshape(-1),score,np.inf).argmin()//7
    return post,t,order(x,t,9,12)
def last(x,b,t,p,y,H,C,mask):
    post=update(p,y,H[:,b,t,14:])
    score=post@C[:,b,t]
    u=np.where(mask[b,t],score,np.inf).argmin()
    return u,order(x,u,13,16)
def table(r,j,h,source,nets,short=False):
    d=origin(r,j,h);x=d["params"];n=len(x);pre=PRE[d["pre"]]
    slabs=which(r,h)+".npz"
    with np.load(verify(DIR/"ws7mask"/source)/slabs)as f:M=f["mask"]
    with np.load(verify(DIR/"ws7act"/source)/slabs)as f:Z=f["program"].astype(int)
    # Hypotheses, kernels and masks do not depend on a single measured packet.
    start=perf_counter()
    h0,c0=triple(x,pre,GRID,40)
    u=h0[:,:,:,0,8:14]/cuda(np.tile(NOISE,3))
    W=torch.stack([probability(u[:,:,k],16)for k in range(7)],1).cpu().numpy()
    H=h0.cpu().numpy();V=c0[...,0].cpu().numpy()
    setup=(perf_counter()-start)*1000.
    # Simulator service. The clock for each decision starts after that packet has arrived.
    world,e=noise(r,h,n)
    truth=triple(x,pre,world,DENSE)[0].cpu().numpy();err=e.cpu().numpy()
    ids=[LABELS.index(k)for k in ("direct","look")]
    records=[];rng=np.random.default_rng([r,h,65150])
    for i in range(4 if short else n):
        tx=lambda v:torch.tensor(np.ascontiguousarray(v),dtype=torch.float32)
        args=tx(x[i:i+1]),tx(pre[i:i+1]),tx(H[i:i+1,:,0,0,:8])
        changes=np.argwhere(Z[i,ids[0],8:]//49!=Z[i,ids[1],8:]//49)
        choices=[("all",int(rng.integers(8,32)),int(rng.integers(0,8)))]
        if len(changes):
            a,b=changes[0];choices.append(("changed",int(8+a),int(b)))
        if h==0 and i==0:
            for _ in range(4):first(V[i],M[i],W[i],nets,args,tx(H[i:i+1,:1,0,0,:8]),True,x[i])
        for group,a,b in choices:
            for code in rng.permutation(2):
                packet=truth[i,a,0,0,:8]+err[i,a,b,:8]
                now=perf_counter();P,B,q0=first(V[i],M[i],W[i],nets,args,tx(packet[None,None]),code,x[i])
                t4=(perf_counter()-now)*1000.
                y=truth[i,a,B,0,8:14]+err[i,a,b,8:14]
                now=perf_counter();p,t,q1=second(x[i],B,P,y,H[i],V[i],M[i]);t7=(perf_counter()-now)*1000.
                y=truth[i,a,B,t,14:]+err[i,a,b,14:]
                now=perf_counter();z,q2=last(x[i],B,t,p,y,H[i],V[i],M[i]);t11=(perf_counter()-now)*1000.
                assert M[i,B,t,z] and np.isfinite(np.r_[q0,q1,q2]).all()
                planned=Z[i,ids[code],a,b];j0=planned//49;j1=planned//7%7;j2=planned%7
                v=np.r_[order(x[i],j0,6,8),order(x[i],j1,9,12),order(x[i],j2,13,16)]
                records.append(dict(group=group,method=LABELS[ids[code]],root=r,parent=i+h,world=a,draw=b,
                   t4=t4,t7=t7,t11=t11,same=int(planned==B*49+t*7+z),gap_rad=abs(v-np.r_[q0,q1,q2]).max()))
    return records,setup
def work(r,out):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    nets=load("joint");log=[];cost=[]
    for k,j in chunks():
        if k!=r:continue
        for h in range(j,j+4*STEP,STEP):
            desc,q=table(r,j,h,which(r,j),nets)
            log.extend(desc);cost.append(q)
    export(out/"observed.csv",log)
    result(dict(root=r,n=COUNT,samples=len(log),setup_ms=sum(cost)))
def close(out):
    import csv
    logs=[];settings=[]
    for r in ROOTS:
        p=dep(str(r));logs.extend(list(csv.DictReader(open(p/"observed.csv"))))
        settings.append(json.loads((p/"result.json").read_text()))
    rows=[]
    for g in ("all","changed"):
        for k in ("direct","look"):
            a=[v for v in logs if v["group"]==g and v["method"]==k]
            assert a and (len(a)==2048 or g=="changed")
            times=np.array([[float(r[q])for q in ("t4","t7","t11")]for r in a])
            for q,h in zip(("t4","t7","t11","worst"),(*times.T,times.max(1))):
                rows.append(dict(group=g,method=k,stage=q,n=len(a),p50_ms=np.median(h),p95_ms=np.quantile(h,.95),
                     max_ms=h.max(),over20=int((h>20.).sum()),equal=sum(int(v["same"])for v in a),max_rad=max(float(v["gap_rad"])for v in a)))
    export(out/"timing.csv",rows);export(out/"record.csv",logs)
    result(dict(n=2048,rows=len(logs),checks=len(logs)*3,equal=sum(int(v["same"])for v in logs),prepare_ms=sum(v["setup_ms"]for v in settings)))
def plan():
    q={}
    for r in ROOTS:
        pins=tuple(DIR/g/which(r,j)/"done.json"for k,j in chunks()if k==r for g in ("ws7prep","ws7act","ws7mask"))
        q[str(r)]=Task("mx_ws7clock.py",(r,),files=G+pins,gpu=5000)
    q["summary"]=Task("mx_ws7clock.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:work(int(sys.argv[1]),out)
