"""Forecast independent test signals from seen packets and virtual rollouts only."""
from mx_ybfit import *
from mx_yadirect import bound
SPLITS=("cal","dev")
PATHS=("wire","physical_ref","neural_ref","recurrent_ref")
F0=F+("mx_ybpredict.py",DIR/"ybfit/summary/done.json",DIR/"wypredict/summary/done.json",
      DIR/"wypredict/joint/done.json",DIR/"wypredict/recurrent/done.json")
def params(kind):return tuple(DIR/"ybfit"/name(kind,i)/"done.json"for i in SEEDS)
def block(k):
    x=legal(k);y=[];j=[]
    past=[]
    for model in ("joint","recurrent"):
        with np.load(verify(DIR/"wypredict"/model)/(k+".npz"))as f:
            past.append(f["W"][...,43:49,12:])
    for t,h in blocks():
        if k!=t:continue
        z,K=arrays(k,h);V=kernel(k,h)
        s=slice(h,h+N)
        refs=np.concatenate([x["W"][s][...,43:49,12:],*[a[s]for a in past]],-1)
        R=multiply(V,refs.reshape(N,2,234,144).astype("f"))
        J=np.concatenate((K,R),-1);assert not J[:,:,:5].any() and not J[:,:,:6,49:].any()
        y.append(z);j.append(J)
    return pack(x,np.concatenate(y),np.concatenate(j))
def run(kind,out):
    setup(65521)
    net=load(kind,"cuda");gaps=[];sensors=[]
    for k in SPLITS:
        d=block(k)
        q=predict(d,net,"cuda",chunk=6)
        a=predict({f:x[:1,:1]for f,x in d.items()},net,"cuda")
        e=max(float(abs((q[f][:1,:1]-a[f])/(1.+abs(a[f]))).max())for f in ("z","W","G","prob"))
        gaps.append(e)
        sensors.append(float(abs(q["W"][:,:,:6,49:]).max()))
        np.savez(out/(k+".npz"),z=q["z"],G=q["G"],W=q["W"][...,:48],prob=q["prob"])
        del d,q
    assert max(gaps)<.004 and max(sensors)<1.e-6,(kind,gaps,sensors)
    result(dict(kind=kind,parents=168,other=max(gaps),lag=max(sensors),peak_mb=torch.cuda.max_memory_allocated()/1.e6))
def plan():
    f=F0+sources("cal")+sources("dev")
    q={k:Task("mx_ybpredict.py",(k,),files=f+params(k),gpu=6100)for k in KINDS}
    q["summary"]=Task("mx_ybpredict.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        x=[json.loads((dep(k)/"result.json").read_text())for k in KINDS]
        export(out/"predictions.csv",x);result(dict(jobs=len(x),n=168,gap=max(v["other"]for v in x),lag=max(v["lag"]for v in x)))
    else:run(sys.argv[1],out)
