"""Forecast with selected observation times and seal both suffix draws independently."""
from mx_yjfit import *
SPLITS=("cal","dev")
BASE=START+("mx_yjfit.py","mx_yjpredict.py",DIR/"yjfit/summary/done.json")
def assets(k):return tuple(DIR/"yjfit"/name(k,j)/"done.json"for j in SEEDS)
def run(k,out):
    setup(66643);m=load(k,"cuda");cross=[];gaps=[];swap=[]
    for t in SPLITS:
        d=inputs(t);a=predict(d,m,"cuda")
        x=predict({f:v[1:3,:1]for f,v in d.items()},m,"cuda")
        gap=max(float((abs(x[f]-a[f][1:3,:1])/(1.+abs(x[f]))).max())for f in ("z","G","W","prob"))
        cross.append(gap)
        b={f:v[:4].copy()for f,v in d.items()};cut=CUTS.get(k,3)
        b["new"][:,:,cut:]+=.02
        if k=="commands":b["new"][:,:,:,6:]+=.02
        elif k=="measurements":b["new"][:,:,:,:6]+=.02
        u=predict(b,m,"cuda")
        e=max(float((abs(u[f]-a[f][:4])/(1.+abs(u[f]))).max())for f in ("z","G","W"))
        gaps.append(e)
        other=float(abs(a["G"][::2]-a["G"][1::2]).max())
        swap.append(other)
        if k=="none":assert other<.0005,other
        n=GROUP[t][1];f=lambda v:v.reshape(n,2,2,*v.shape[2:]).swapaxes(1,2)
        # Only aggregate derivatives, sensor derivatives, pressure and position levels are exported to this private scorer.
        np.savez(out/(t+".npz"),z=f(a["z"]),G=f(a["G"]),prob=f(a["prob"]),M=f(a["W"][...,49:,:]))
    assert max(gaps+cross)<.004,(gaps,cross)
    result(dict(kind=k,cut=CUTS.get(k,3),n=168,single=max(cross),future=max(gaps),different=max(swap),
              memory=torch.cuda.max_memory_allocated()/1.e6))
def plan():
    f=BASE+prefix("cal")+prefix("dev")
    q={k:Task("mx_yjpredict.py",(k,),files=f+assets(k),gpu=5800)for k in KINDS}
    q["summary"]=Task("mx_yjpredict.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        z=[json.loads((dep(k)/"result.json").read_text())for k in KINDS]
        export(out/"inputs.csv",z);result(dict(n=len(z),max_future=max(v["future"]for v in z),single=max(v["single"]for v in z)))
    else:run(sys.argv[1],out)
