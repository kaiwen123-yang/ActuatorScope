"""First seal all three decisions for each actual packet stream. The simulator supplies only the next available readings."""
from mx_ws7mask import S,chunks,STEP,which,origin,ROOTS,ROOTS0,DIR,verify,Task,dep,result,setup,export,torch,np,os,sys,json,time,Path
from ws7_policy import decide,LABELS,ALL,METHODS,RULES,packets,stamp
from mx_wwissue import SRC,load,checksum
F=tuple(dict.fromkeys(S+SRC+("mx_ws7mask.py","mx_ws7act.py","ws7_policy.py",DIR/"ws7mask/summary/done.json")))
def witness(d,r,h,a):
    v,e=packets(r,h,d)
    t=torch.as_tensor(a.astype(int),device="cuda")
    return [checksum(z)for z in (stamp(v,e),stamp(v,e,t//49),stamp(v,e,t//49,t//7%7))]
def verify_stages(x):
    a=len(LABELS);assert x.shape[1]==2*a
    for i,k in enumerate(METHODS):
        z=x[:,i*a:(i+1)*a]
        assert (z[:,0]//49==z[:,0]//7%7).all()
        assert np.array_equal(z[:,0]//7,z[:,1]//7)
        for u in RULES:
            p=LABELS.index(u+"_fixed")
            q=z[:,p:p+4].astype(int)
            assert (q[:,:1]//49==q//49).all()
            assert np.array_equal(q[:,0::2]//7,q[:,1::2]//7)
def work(r,j,out):
    start=time.perf_counter();setup(64922);net=load("joint","cuda")
    p=verify(DIR/"ws7mask"/which(r,j))
    records=[];error=0.;size=0
    for h in range(j,j+STEP*4,STEP):
        d=origin(r,j,h);k=which(r,h)+".npz"
        with np.load(p/k)as f:mask=f["mask"]
        x,e=decide(d,mask,r,h,net)
        verify_stages(x["program"])
        error=max(error,e);size+=x["program"].size
        records.append(witness(d,r,h,x["program"]))
        np.savez(out/k,**x)
    result(dict(root=r,j=j,n=STEP*4,choices=size,checks=records,maxgap=float(error),
       seconds=time.perf_counter()-start,peak_mb=torch.cuda.max_memory_allocated()/1.e6))
def plan():
    q={}
    for r,j in chunks():
        z=which(r,j)
        f=tuple(DIR/g/z/"done.json"for g in ("ws7mask","wwbase"if r in ROOTS0 else"ws7prep"))
        q[z]=Task("mx_ws7act.py",(r,j),files=F+f,gpu=11000)
    q["summary"]=Task("mx_ws7act.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        q=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in chunks()]
        result(dict(n=sum(v["n"]for v in q),choices=sum(v["choices"]for v in q),methods=len(ALL),
            maxgap=max(v["maxgap"]for v in q),peak_mb=max(v["peak_mb"]for v in q)))
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
