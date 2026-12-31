"""Distinguish numerical batching drift from access to future signals. Compare tensor bytes at equal batch shape."""
from mx_yjpredict import *
def replay(k,out):
    setup(66788);m=load(k,"cpu");checks=[];gap=[];changed=[]
    for t in SPLITS:
        d=inputs(t)
        a=observed(d,m[0][1],k)
        q={h:v if h!="new"else v.copy()for h,v in d.items()}
        cut=CUTS.get(k,3);rng=np.random.default_rng(66788)
        q["new"][:,:,cut:]=rng.normal(size=q["new"][:,:,cut:].shape)
        if k=="commands":q["new"][:,:,:,6:]*= -150.
        elif k=="measurements":q["new"][:,:,:,:6]*= -150.
        b=observed(q,m[0][1],k)
        assert all(left.tobytes()==right.tobytes()for left,right in zip(a,b))
        checks.append(len(d["new"])*2)
        sel=lambda obj:{h:v[:6]for h,v in obj.items()}
        u=predict(sel(d),m,"cpu");v=predict(sel(q),m,"cpu")
        gap.append(max(float(abs(u[h]-v[h]).max())for h in u))
        q["new"]=rng.normal(size=d["new"].shape)
        z=predict(sel(q),m,"cpu")
        changed.append(float(abs(z["G"]-u["G"]).max()))
    assert max(gap)==0. and bool(max(changed)>0.)==bool(CUTS.get(k,3))
    result(dict(kind=k,signals=sum(checks),branches=24,max_gap=max(gap),visible=max(changed)))
def plan():
    f=BASE+("mx_yjcheck.py",DIR/"yjpredict/summary/done.json")+prefix("dev")+prefix("cal")
    q={k:Task("mx_yjcheck.py",(k,),files=f+assets(k))for k in KINDS}
    q["summary"]=Task("mx_yjcheck.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        x=[json.loads((dep(k)/"result.json").read_text())for k in KINDS];export(out/"same.csv",x)
        result(dict(cases=sum(v["signals"]for v in x),queries=sum(v["branches"]for v in x),gap=max(v["max_gap"]for v in x)))
    else:replay(sys.argv[1],out)
