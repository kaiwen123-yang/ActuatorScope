"""Two-by-two swap of the mechanism-interaction losses in B and C on identical natural histories.
Sign the original proposals, the two new proposals and the signal forecasts before scoring."""
from mx_zxtrial import *
from zb_measure import *
from zv_fast import build
from mx_ztfit import predict
BF=XF+("zb_measure.py","mx_zxtrial.py",DIR/"zxtrial/summary/done.json")
SWAP=((True,True),(True,False),(False,True),(False,False))
INDEX=("both","only_B","only_C","none")
def propose(r,i,out):
    m=load_control(["fuse"]);ws=weigh();n=ensemble("joint");prior=models("tangent")
    F={k:load_B(k)for k in ("coupled","nocross","recurrent")}
    C={k:load_C(k)for k in ("joint","nocross")}
    s=sw_sample(r,i);prev=np.load(verify(DIR/"zxtrial"/tag(r,i))/"legal.npz")
    assert not prev["tap"][:,TAGS.index("ABC")].any()
    original=prev["move"];cases=[];gap=[]
    moves=original[0,[TAGS.index(k)for k in TRAJECTORIES]]
    for j,w in enumerate(ws):
        a,d,_=nominal(s,m,w[0],r,i)
        ctx=compute(packet(a,d,n),prior);x=ctx[-1]
        if not j:shadow=advertised(ctx,F,moves)
        H=[Bforecast(x,F[k])for k in ("nocross","coupled")]
        X=cdata(x);D=[Cforecast(X,C[k])for k in ("nocross","joint")]
        picked=np.stack([checked(ctx,proposal(ctx,H[int(b)],D[int(c)],"strict"),H[int(b)]) for b,c in SWAP])
        gap.extend([abs(picked[0]-original[j,TAGS.index("joint")]).max(),
             abs(picked[3]-original[j,TAGS.index("no_cross")]).max()])
        cases.append(picked)
    assert max(gap)<1.e-8,gap
    np.savez(out/"pairs.npz",moves=moves,pred=shadow,proposals=cases,commands=prev["readings"][:,0])
    result(dict(root=r,i=i,verified=6,gap=float(max(gap))))
def execute(r,i,out):
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i)
    k=tag(r,i);d=dict(np.load(dep(k)/"pairs.npz"));count=0;checks=0
    y=np.load(verify(DIR/"zxtrial"/("act"+k))/"values.npz")["y"]
    locked=y[:,:,[TAGS.index(k)for k in ("hold","joint","no_cross")]]
    score=np.stack((locked[:,:,1],locked[:,:,0],locked[:,:,0],locked[:,:,2]),axis=2)
    tr=[];gap=[]
    for j,w in enumerate(ws):
        for it,(rep,sub)in enumerate(((0,2),(0,4),(1,2),(1,4))):
            cache={}
            def run(v):
                nonlocal count
                key=v.tobytes()
                if key not in cache:
                    ref=episode(s,m,w[0],r,i,0,wrap(v),sub=sub,rep=rep)
                    if sub==2:np.testing.assert_array_equal(ref["cmd"][:25],d["commands"][j])
                    cache[key]=ref;count+=1
                return cache[key]
            for h in (1,2):score[j,it,h]=run(d["proposals"][j,h])["y"]
            if j==0 and sub==2:
                frame=[]
                for t,u in zip(TRAJECTORIES,d["moves"]):
                    e=run(u);gap.append(abs(e["y"]-y[j,it,TAGS.index(t)]).max());checks+=1
                    frame.append(e["trace"][25:])
                tr.append(frame)
    assert max(gap)<1.e-8 and np.isfinite(score).all()
    np.savez(out/"labels.npz",y=score,hold=y[:,:,0],trace=tr)
    result(dict(root=r,i=i,calls=count,tests=checks,gap=float(max(gap))))
def close(out):
    from zb_report import summary
    summary(out)
def plan():
    from zb_report import LINKS
    jobs={}
    for r,i in GRID:
        s=tag(r,i)
        jobs[s]=Task("mx_zbfield.py",("lock",r,i),files=BF+LINKS+(DIR/"zxtrial"/s/"done.json",))
        jobs["run"+s]=Task("mx_zbfield.py",("run",r,i),(s,),files=(DIR/"zxtrial"/("act"+s)/"done.json",))
    jobs["summary"]=Task("mx_zbfield.py",("report",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="report":close(out)
    else:dict(lock=propose,run=execute)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
