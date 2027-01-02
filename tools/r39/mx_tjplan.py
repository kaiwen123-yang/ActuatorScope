"""Freeze the 482 re-optimized policies without a scoring dependency."""
from mx_tgbase import (SOURCE,POP,TOP,DIR,Task,verify,dep,result,link,plans,tag,export,os,sys,json,np,Path)
from tg_input import observe,sw_sample,plant,packseq,setup
from mx_ycplan import initialize,record
from mx_tdfit import CONFIG,models,paths
from tj_law import KIND,TYPES,coefficients,decide,T
from yc_solve import envs
from mx_tbbase import read as legacy
from mx_tcfactor import history
SOURCE_J=tuple(dict.fromkeys(SOURCE+CONFIG+("mx_tjplan.py","tj_law.py","mx_tgbase.py","mx_tcfactor.py","mx_tdfit.py",
            TOP/"experiments/r39/tj_design.md",DIR/"tgbase/summary/done.json",DIR/"tdfit/summary/done.json",
            *(p/"done.json"for k in TYPES for p in paths(k)))))
def init():
    setup(84302)
    return initialize(),{k:models(k)for k in TYPES}
def step(s,m,w,n,r,i,den,x,nets):
    a,d,h=observe(s,m,w,r,i,den)
    np.testing.assert_array_equal(x["cmd"],d["cmd"])
    np.testing.assert_array_equal(x["hist"],h)
    v,c,p,geo,*_=record(a,d,n);np.testing.assert_array_equal(x["past"],p)
    states=envs(v,x)
    grads=coefficients(x,nets)
    output=decide(x,geo,states,grads,nets["paired"])
    output["mean"]=np.stack([g.mean(0)for g in grads.values()]).astype("f")
    return output
def compute(r,i,d,b):
    s=sw_sample(r,i);(m,weights,n),nets=b
    y=[]
    for j in range(6):
        x={k:v[j]for k,v in d.items()}
        y.append(step(s,m,weights[j//2][0],n,r,i,2+2*(j%2),x,nets))
    plant.robot.cache_clear()
    a=packseq(y)
    assert np.isfinite(a["alpha"]).all()and np.isfinite(a["mean"]).all()
    return a
def plan():
    q={tag(r,i):Task("mx_tjplan.py",(r,i),files=SOURCE_J+(link(r,i),))for r,i in POP}
    q["summary"]=Task("mx_tjplan.py",("summary",),tuple(q));return q
def test(r=4800011,i=0):
    s=sw_sample(r,i);(m,weights,n),nets=init()
    x={k:v[0]for k,v in legacy(r,i).items()}
    x["hist"]=history(s,m,weights[0][0],r,i)[0]
    a=step(s,m,weights[0][0],n,r,i,2,x,nets)
    print("amplitudes",np.round(abs(a["alpha"]@T.T).max(-1)*1.e6,3))
    for e in (1.e-6,2.e-6,4.e-6):
        f=coefficients(x,{"paired":nets["paired"]},e)["paired"].mean(0)
        g=a["mean"][0]
        print("step",e,"relative",np.linalg.norm(f-g)/np.linalg.norm(g),"median",
             np.median(np.linalg.norm(g-f,axis=-1)/np.maximum(1.e-10,np.linalg.norm(g,axis=-1))))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        q=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        export(out/"locks.csv",q)
        result(dict(n=len(q),methods=KIND,changed=sum(v["changed"] for v in q),matched=sum(v["matched"] for v in q),
              peak=max(v["peak"]for v in q),fallback=sum(v["fallback"]for v in q)))
    else:
        r,i=map(int,sys.argv[1:])
        a=compute(r,i,plans(r,i),init());np.savez(out/"planned.npz",**a)
        changes=abs((a["alpha"][:,0]-a["alpha"][:,-1])@T.T).max(1)
        result(dict(root=r,parent=i,changed=int((changes>1.e-10).sum()),matched=int((a["matched"]>0.).sum()),
               peak=float(abs(a["alpha"]@T.T).max()),fallback=int(a["proof"][:,0,-1].sum())))
