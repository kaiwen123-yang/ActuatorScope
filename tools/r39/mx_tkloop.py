"""Physically ordered response ablations. Commands are signed before scoring."""
from mx_tkcurve import (KIND,POP,TOP,DIR,Task,verify,dep,result,link,plans,tag,export,os,sys,np,Path,json,CF,plant,
                       T,sw_sample)
from mx_tgref import get,NAMES as PRIOR,load_control,weigh,evaluate
from mx_tjexec import NAMES as PREVIOUS
from tc_score import save,evaluate as mark
NAMES=(*PRIOR,"paired",*KIND)
TESTS=(("cone","coarse"),("cone","paired"),("cone","tiny"),("cone","nodual"),("read_cone","cone"),
       ("dispersion","coarse"),("cone_small","tiny"),("cone_fee","cone"),("post","cone"),("fixed_mean","cone"))
FILES=CF+("mx_tkcurve.py","mx_tkloop.py","mx_tjexec.py","mx_tgref.py","tc_score.py",
          DIR/"tkcurve/summary/done.json",DIR/"tjexec/summary/done.json")
def locked(r,i):
    with np.load(verify(DIR/"tkcurve"/tag(r,i))/"trial.npz")as f:return dict(f)
def run(r,i):
    x=plans(r,i,("cmd","raw"));p=locked(r,i);ref=get(r,i)
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh();y=[];calls=0;gap=0.;prefix=0.
    samples=[]
    for h,w in enumerate(ws):
        for rep in (0,1):
            for j,den in enumerate((2,4)):
                t=2*h+j;R=x["raw"][t].astype(float);hold=ref["hold"][h*4+rep*2+j]
                bank={};scores=[];d=[]
                for a,H in zip(p["alpha"][t],p["H"][t],strict=True):
                    ix=a.tobytes(),H.tobytes()
                    z=(T@a).reshape(39,6)
                    if ix not in bank:
                        bank[ix]=evaluate(s,m,w[0],r,i,0,den,rep,z,H,R)
                        calls+=1
                    q=bank[ix]
                    gap=max(gap,float(max(0.,q["bounds"]-abs(z).max())))
                    prefix=max(prefix,float(abs(q["cmd"][:30]-hold[:30]).max()))
                    scores.append(q["y"]);d.append(q["cmd"][25:]-hold[25:])
                samples.append(d);y.append(scores)
    plant.robot.cache_clear()
    assert prefix==0. and gap<1.e-9 and np.isfinite(y).all()
    return dict(y=np.array(y),wire=np.asarray(samples,dtype="f")),dict(root=r,i=i,gap=gap,prefix=prefix,calls=calls)
def plan():
    p={tag(r,i):Task("mx_tkloop.py",(r,i),files=FILES+(link(r,i),*(DIR/g/tag(r,i)/"done.json"
          for g in ("tgref","tkcurve","tjexec"))))for r,i in POP}
    p["summary"]=Task("mx_tkloop.py",("summary",),tuple(p));return p
def grade(out):
    y=[];meta=[]
    for r,i in POP:
        v=get(r,i);p=dep(tag(r,i))
        with np.load(p/"roll.npz")as f,np.load(verify(DIR/"tjexec"/tag(r,i))/"observed.npz")as a:
            idx=PREVIOUS.index("paired")-len(PRIOR)
            y.append(np.concatenate([v["y"],a["y"][:,idx:idx+1],f["y"]],1))
        meta.append(json.loads((p/"result.json").read_text()))
    scores=mark(np.stack(y),NAMES,POP,TESTS)
    save(out,scores)
    result(dict(n=len(y),logical=len(y)*12*len(KIND),calls=sum(x["calls"]for x in meta),
          max_gap=max(x["gap"]for x in meta),prefix=max(x["prefix"]for x in meta)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        d,z=run(*map(int,sys.argv[1:]))
        np.savez(out/"roll.npz",**d);result(z)
