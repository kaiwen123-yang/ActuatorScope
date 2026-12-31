"""Delay sweep in the expanded action space. Reconstruct both old endpoints before unsealing new outcomes."""
from mx_zetrial import (EF,ARMS,SYSTEMS,ROOT,tag,load_control,weigh,sw_sample,ensemble,models,collect,load_B,load_C,
             Bforecast,Cforecast,cdata,checked,anchored,episode,wrap,verify,DIR,dep,Task,export,tables,result,adjust,gate_model,precommit)
from ze_expand import operator,expand,active,factors,unit,uncertainty,core
from dx_contactctl import joint_contact
import os,sys,json,numpy as np
from pathlib import Path
GF=EF+("mx_zgwait.py",DIR/"zetrial/summary/done.json")
METHODS=("hold",*(f"L{j}"for j in range(6)))
def delayed(ctx,A,B,C,wait,evaluator=None):
    T=operator(ctx,A,ratio=1.,delay=0)[0]
    U,V,P,Q=factors()
    T[:wait*6]=0.
    K=(P+.60*Q)@T
    # The projection can rotate a late coefficient back into the first 5 samples.
    # Project onto the committed-prefix constraint a second time.
    K[:wait*6]=0.
    approx=expand(A[0],B["G"])
    matrices=[];targets=[]
    for j,H in enumerate([*A,approx]):
        Y=H@K;ok=active(Y,B["prob"]if j==4 else None)
        if not ok[:4].all():return np.zeros((39,6))
        g=unit(Y)
        targets.append(.12*g[0]+.88*g[1])
        if j==4:g=g/(1.+.75*uncertainty(B)[:,None])
        matrices.append(g[ok])
    rows=np.vstack(matrices);goal=unit(np.mean(targets,0))
    want=unit(K.T@(U@C["coeff"]))
    v=core(rows,np.zeros(len(rows)),(1.-.55)*goal-.55*want,.55)
    if not v.any()or (rows@v).max()>=-1.e-10:return np.zeros((39,6))
    u=(K@v).reshape(39,6)
    assert not u[:wait].any()
    frac=u/max(1.,abs(u).max()/.00125)
    if evaluator is None:return checked(ctx,frac,B)
    return checked(ctx,frac,B,evaluator=evaluator)
def lock(r,i,out):
    k=tag(r,i);p=np.load(verify(DIR/"zetrial"/k)/"design.npz")
    assert not p["tap"].any()
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    n=ensemble("joint");prior=models("tangent");b=load_B("coupled");c=load_C("joint")
    gap=[];arms=[]
    for j,w in enumerate(ws):
        a,d=collect(s,m,w[0],r,i,0)
        np.testing.assert_array_equal(p["original"][j],d["cmd"])
        ctx,H=anchored(a,d,n,prior);x=ctx[-1]
        B=Bforecast(x,b);C=Cforecast(cdata(x),c)
        u=np.stack([delayed(ctx,H,B,C,g)for g in range(6)])
        for ix,q in ((0,"early"),(5,"expand")):
            ref=p["move"][j,ARMS.index(q)]
            gap.append(abs(u[ix]-ref).max());u[ix]=ref
        arms.append(u)
    assert max(gap)<1.e-7
    np.savez(out/"moves.npz",u=arms)
    result(dict(root=r,i=i,matches=len(gap),max_gap=max(gap)))
def run(r,i,out):
    key=tag(r,i)
    prep=np.load(dep(key)/"moves.npz")["u"]
    old=np.load(verify(DIR/"zetrial"/("act"+key))/"test.npz")["y"]
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i)
    y=np.repeat(old[:,:,:1],7,axis=2)
    y[:,:,1]=old[:,:,ARMS.index("early")];y[:,:,6]=old[:,:,ARMS.index("expand")]
    calls=0
    for j,w in enumerate(ws):
        for a,(rep,sub)in enumerate(((0,2),(0,4),(1,2),(1,4))):
            for lag in range(1,5):
                u=prep[j,lag]
                assert not u[:lag].any()
                if not u.any():continue
                y[j,a,lag+1]=episode(s,m,w[0],r,i,0,wrap(u),sub=sub,rep=rep)["y"];calls+=1
    assert np.isfinite(y).all()
    np.savez(out/"values.npz",y=y)
    result(dict(root=r,i=i,calls=calls))
def report(out):
    y=[];calls=0;gap=0.;matches=0
    for r,i in SYSTEMS:
        p=tag(r,i);f=dep("a"+p)
        m=json.loads((dep(p)/"result.json").read_text())
        calls+=json.loads((f/"result.json").read_text())["calls"];matches+=m["matches"]
        y.append(np.load(f/"values.npz")["y"]);gap=max(gap,m["max_gap"])
    y=np.stack(y)
    v=tables(out,"delay",y,METHODS,[(f"L{j}","L5")for j in range(5)],{"all":list(range(1,7))})
    adjust(out,"e3");cases=[]
    for h,j in zip(*np.nonzero(v["large"])):
        r,i=SYSTEMS[h];d=y[h,:,:,0,1]-y[h,:,:,j,1]
        cases.append(dict(root=r,i=i,controller=METHODS[j],min_N=d.min()))
    if cases:export(out/"large.csv",cases)
    result(dict(roots=ROOT,n=144,checks=matches,gap=gap,calls=calls,logical=144*4*12))
def plan():
    jobs={}
    for r,i in SYSTEMS:
        k=tag(r,i)
        jobs[k]=Task("mx_zgwait.py",("prepare",r,i),files=GF+(DIR/"zetrial"/k/"done.json",))
        jobs["a"+k]=Task("mx_zgwait.py",("execute",r,i),(k,),files=(DIR/"zetrial"/("act"+k)/"done.json",))
    jobs["summary"]=Task("mx_zgwait.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);op=sys.argv[1]
    if op=="summary":report(out)
    else:dict(prepare=lock,execute=run)[op](int(sys.argv[2]),int(sys.argv[3]),out)
