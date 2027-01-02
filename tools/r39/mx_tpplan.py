"""Generate a new blind replication bank. No score or previously selected development parent enters a policy."""
from mx_tkcurve import (CF,TOP,DIR,Task,verify,dep,result,tag,export,os,sys,np,Path,json,plant,
       T,coefficients,revise,direct,backtrack,amplitude,models)
from tg_input import init,observe,features,sw_sample,packseq
from tc_core import control
from mx_flow import digest
from mx_tgbase import plans as original
ROOTS=tuple(range(4890031,4890047))
POP=tuple((r,i)for r in ROOTS for i in range(144)if i%4>=2)
assert len(set(POP))==len(POP)==1152
NAMES=("coarse","tiny","no_model","cone","cone_small","nodual_small","equal_old","equal_new")
FILE=tuple(dict.fromkeys(CF+("mx_tpplan.py","mx_tkcurve.py","tg_input.py","mx_tgbase.py","tc_core.py",
           TOP/"experiments/r39/tp_plan.md",DIR/"tkloop/summary/done.json")))
def engine():
    return *init(),{k:models(k) for k in ("cone","nodual")}
def produce(a,d,h,core,nets,b):
    # Only a controller, its own sealed signals and previously fitted parameters are passed.
    x,v,geo,states,gap=features(a,d,h,core,nets)
    old,nom=x["alpha"];g=coefficients(x,b)
    new=[];flags=[]
    for k in ("cone","nodual"):
        q=revise(x,g[k]);ray,proof=direct(q,geo,"coarse")
        w,diag=backtrack(states,x["past"],ray)
        use=amplitude(w)>1.e-12
        new.append(w if use else old.copy());flags.append(int(not use))
    xc,xn=new
    cap=.36*min(amplitude(old),amplitude(xc))
    def common(x):return x*cap/max(1.e-12,amplitude(x))
    alpha=np.stack((old,.36*old,nom,xc,.36*xc,.36*xn,common(old),common(xc)))
    z=abs(alpha@T.T).max(-1)
    assert z.max()<=.00080001 and abs(z[-1]-z[-2])<1.e-12
    H=np.einsum("tca,na->ntc",x["joint_M"].astype(float),alpha)
    H[2]=np.einsum("tca,a->tc",x["K"][:,49:].astype(float),nom)
    assert not H[:,:6].any()
    return dict(alpha=alpha,H=H,cmd=x["cmd"],raw=x["raw"],reference=x["references"],gap=gap,
                fallback=np.array(flags,dtype=np.int16))
def build(r,i,net):
    core,bases,b=net;m,ws=core[:2];s=sw_sample(r,i)
    values=[]
    for h,w in enumerate(ws):
        for den in (2,4):
            a,d,x=observe(s,m,w[0],r,i,den)
            values.append(produce(a,d,x,core,bases,b))
    plant.robot.cache_clear();return packseq(values)
def asset(r,i):return DIR/"tpplan"/tag(r,i)/"done.json"
def retrieve(r,i):
    with np.load(verify(asset(r,i).parent)/"plans.npz")as f:return dict(f)
def check(r,i):
    from mx_tkloop import locked
    a=build(r,i,engine());p=original(r,i);q=locked(r,i)
    for j,t in ((0,0),(2,1)):np.testing.assert_array_equal(a["alpha"][:,j],p["alpha"][:,t])
    for j,t in ((3,0),(4,7),(5,4)):
        scale=.36 if j==5 else 1.
        np.testing.assert_array_equal(a["alpha"][:,j],scale*q["alpha"][:,t])
    for k in ("cmd","raw"):np.testing.assert_array_equal(a[k],p[k])
    np.testing.assert_array_equal(a["reference"],p["references"])
    return max(abs(a["H"][:,3]-q["H"][:,0]).max(),abs(a["H"][:,4]-q["H"][:,7]).max())
def plan():
    jobs={tag(r,i):Task("mx_tpplan.py",(r,i),files=FILE) for r,i in POP}
    jobs["summary"]=Task("mx_tpplan.py",("summary",),tuple(jobs));return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        export(out/"locks.csv",a)
        result(dict(n=len(a),prefixes=6*len(a),methods=NAMES,cone_fallback=sum(t["cone"]for t in a),
                    nodual_fallback=sum(t["nodual"]for t in a),gap=max(t["gap"]for t in a),peak=max(t["peak"]for t in a)))
    else:
        r,i=map(int,sys.argv[1:]);v=build(r,i,engine())
        np.savez_compressed(out/"plans.npz",**v)
        result(dict(root=r,i=i,peak=float(abs(v["alpha"]@T.T).max()),gap=float(v["gap"].max()),
                     cone=int(v["fallback"][:,0].sum()),nodual=int(v["fallback"][:,1].sum())))
