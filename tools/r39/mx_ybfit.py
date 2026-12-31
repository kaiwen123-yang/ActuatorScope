"""Paired supervision at the wire boundary. Fit-only statistics. No measured future is a conditioning feature."""
from mx_ybbank import (SRC,DIR,verify,dep,Task,TOP,Path,result,export,os,np,json,sys,files,legal,
                        key,N,blocks,GROUP,kernel,multiply,matrix)
from yb_model import Port,KINDS,torch
from mx_ztfit import setup,optimize,tensors,time,save,encode,design
from zt_input import rms,stats
SEEDS=(65411,65412,65413)
STEPS=2600
F=tuple(dict.fromkeys(SRC+("mx_ybfit.py","yb_model.py","zt_input.py","zt_model.py","kv_learn.py",DIR/"ybbank/summary/done.json")))
def name(k,j):return k+str(j)
def pack(x,X,W):
    d=encode(x)
    assert abs(d["X"]-X[...,:49]).max()<1.e-7
    return dict(d,X=X,W=W)
def arrays(k,j):
    with np.load(verify(DIR/"yadirect"/key(k,j))/"observed.npz")as p:
        return p["X"],p["K"]
def along(vals):return np.concatenate(vals,axis=-1)
def dataset(kind,num):
    assert num%N==0
    lists=[]
    for j in range(0,num,N):
        X,_=arrays("fit",j)
        with np.load(verify(DIR/"ybbank"/key("fit",j))/"labels.npz")as f:
            a=int(kind=="wide")
            p=0 if kind=="conditional"else 1
            q=0 if kind=="direct"else 1
            U=[];T=[];G=[];M=[]
            mask=np.ones((N,2,61,48),dtype="f")
            if p:
                U.append(f["clamped"][:,:,a]);T.append(f["direct"][:,:,a]);G.append(f["G"][:,:,a]);M.append(mask.copy())
            if q:
                v=f["phone"];y=f["target"]
                U.append(v);T.append(np.concatenate((y,v[:,:,:,49:]),3));G.append(f["cost"])
                mask[:,:,49:]=0.;M.append(mask)
            lists.append(dict(X=X,W=along(U),level=f["level"],T=along(T),G=along(G),pk=f["peak"],mask=along(M)))
    y={k:np.concatenate([a[k]for a in lists])for k in lists[0]}
    x={k:v[:num]for k,v in legal("fit").items()}
    d=pack(x,y.pop("X"),y.pop("W"))
    s={}
    for k in ("h","aux","ref"):s[k+"0"],s[k+"1"]=stats(d[k])
    s["center"]=rms(y["level"]-d["X"],(0,1,2))
    s["w0"]=rms(d["W"],(0,1,2,4))
    s["w1"]=rms(y["T"]-d["W"],(0,1,2,4))
    s["g0"]=rms(y["G"],(0,1,3));s["inc"]=rms(y["G"][:,1]-y["G"][:,0],(0,2))
    for k in ("g0","inc"):s[k][5]=max(s[k][5],s[k][4])
    s["p0"]=np.maximum(s["center"][30:43],1.e-5)
    return s,design(d,s),tuple(y[k]for k in ("level","T","G","pk","mask"))
def check(net,v):
    args=tensors([q[:2]for q in v],"cpu")
    gap=lambda a,b:float((abs(a-b)/(1.+abs(a)+abs(b))).max())
    with torch.no_grad():
        y=net(*args)
        swap=[q.clone()for q in args]
        for q in swap:q[:,1]*=.8
        other=max(gap(a[:,0],b[:,0])for a,b in zip(y,net(*swap)))
        edit=[q.clone()for q in args];edit[4][:,:,19:]*=1.5
        t=net(*edit)
        before=gap(y[1][:,:,:19],t[1][:,:,:19])
        # Simultaneous telemetry is allowed to change only if the supplied derivative is tampered with.
        future=[q.clone()for q in args];future[4][:,:,19,:,:]*=1.1
        future[4][:,:,19,49:]=args[4][:,:,19,49:]
        sensor=gap(net(*future)[1][:,:,19,49:],y[1][:,:,19,49:])
        a=args[4];Q=torch.tensor(np.random.default_rng(65410).normal(size=(a.shape[-1],12))/np.sqrt(a.shape[-1]),dtype=a.dtype)
        b=net(*args[:4],a@Q,*args[5:])
        res=lambda j:float(((b[j]-y[j]@Q).square().mean()/(1.e-14+b[j].square().mean())).sqrt())
        wire=gap(y[1][:,:,:,43:49],a[:,:,:,43:49])
        impulse=float(abs(y[1][:,:,:6,49:]).max())
        ret=dict(other=other,before=before,sensor=sensor,wire=wire,impulse=impulse,
                 linear_response=res(1),linear_cost=res(2),prob=float(abs(y[-1].sum(-1)-1.).max()))
    assert max(ret[k]for k in ("other","before","sensor","wire","impulse","prob"))<1.e-5,ret
    if net.kind!="recurrent":assert max(ret["linear_response"],ret["linear_cost"])<.0002,ret
    return ret
def train(k,j,out=None,steps=STEPS,n=432):
    setup(j);start=time.perf_counter();s,v,y=dataset(k,n)
    net=Port(k,s);log=optimize(net,(*v,*y),steps,12,j)
    assert np.isfinite(log).all() and log[:,0].max()<300.
    net.cpu().eval()
    r=dict(kind=k,seed=j,n=n,steps=steps,batch=12,start=float(log[:40,0].mean()),end=float(log[-40:,0].mean()),
      memory_mb=torch.cuda.max_memory_allocated()/1.e6,**check(net,v),seconds=time.perf_counter()-start)
    if out is not None:
        torch.save(net.state_dict(),out/"net.pt")
        save(out/"spec.npz",**s);save(out/"trace.npz",trace=log);result(r)
    return r
def load(kind,device="cpu",seeds=SEEDS):
    models=[]
    for seed in seeds:
        r=verify(DIR/"ybfit"/name(kind,seed))
        s=dict(np.load(r/"spec.npz"));net=Port(kind,s)
        net.load_state_dict(torch.load(r/"net.pt",weights_only=True,map_location="cpu"))
        models.append((net.to(device).eval(),s))
    return models
@torch.no_grad()
def predict(d,models,device="cpu",chunk=12):
    rows=[]
    for i in range(0,len(d["X"]),chunk):
        x={k:v[i:i+chunk]for k,v in d.items()}
        a=tensors(design(x,models[0][1]),device)
        stack=[m(*a)for m,s in models]
        out={}
        for j,key0 in enumerate(("z","W","G","prob")):
            q=torch.stack([m[j]for m in stack])
            out[key0]=q.mean(0).cpu().numpy()
            if key0=="G":out["votes"]=q.transpose(0,1).cpu().numpy()
        assert all(np.isfinite(b).all()for b in out.values())
        rows.append(out)
    return {k:np.concatenate([v[k]for v in rows])for k in rows[0]}
def sources(k):return files(k)+tuple(DIR/"yadirect"/key(k,j)/"done.json"for t,j in blocks()if t==k)
def plan():
    f=F+sources("fit")+tuple(DIR/"ybbank"/key(k,j)/"done.json"for k,j in blocks()if k=="fit")
    q={name(k,j):Task("mx_ybfit.py",(k,j),files=f,gpu=14500)for j in SEEDS for k in KINDS}
    q["summary"]=Task("mx_ybfit.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(name(k,j))/"result.json").read_text())for k in KINDS for j in SEEDS]
        export(out/"training.csv",rows)
        result(dict(n=len(rows),steps=sum(v["steps"]for v in rows),peak_mb=max(v["memory_mb"]for v in rows),
              additivity=max(v["linear_cost"]for v in rows if v["kind"]!="recurrent")))
    else:train(sys.argv[1],int(sys.argv[2]),out)
