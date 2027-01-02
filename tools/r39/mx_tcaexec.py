"""Execute the same shadow loop and original full contact acceptance, with no post hoc policy changes."""
from mx_tcaplan import (F,POP,ROOTS,DIR,Task,tag,dep,verify,result,export,NAMES,Path,np,os,sys,json,plant,T)
from mx_tpact import load_control,weigh,run as execute
from tc_score import evaluate,save
LABELS=("hold","wide","short","fraction","wa",*NAMES)
TESTS=(("power","coarse"),("power_small","tiny"),("power","flat"),("power","physical"),
       ("equal_power","equal_old"),("power","raw_signal"),("reserve","power"),("priority","power"),
       ("power","wa"),("power_small","power"))
def plan():
    f=F+(DIR/"tcaplan/summary/done.json",)
    q={tag(r,i):Task("mx_tcaexec.py",(r,i),files=f+(DIR/"tcaplan"/tag(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_tcaexec.py",("summary",),tuple(q));return q
def grade(out):
    records=[];checks=[]
    for r,i in POP:
        v=dep(tag(r,i))
        with np.load(v/"actual.npz")as f:records.append(dict(f))
        checks.append(json.loads((v/"result.json").read_text()))
    y=np.stack([t["y"]for t in records])
    assert y.shape==(len(POP),12,len(LABELS),40)
    z=evaluate(y,LABELS,POP,TESTS)
    sizes=[]
    for j,k in enumerate(NAMES):
        x,b,g=[np.concatenate([a[key][:,j]for a in records])for key in ("plan","actual","drift")]
        sizes.append(dict(method=k,conditions=len(x),nonzero=int((x>1.e-12).sum()),
              max_input_urad=1.e6*x.max(),average_input_urad=1.e6*x.mean(),max_wire_urad=1.e6*b.max(),
              average_wire_urad=1.e6*b.mean(),mean_deviation_urad=1.e6*g.mean()))
    z["amplitude"]=sizes;z["checks"]=checks;save(out,z)
    result(dict(n=len(POP),logical=int(np.prod(y.shape[:-1])),executed=sum(v["calls"]for v in checks),
              gap=max(v["gap"]for v in checks),excess=max(v["over"]for v in checks)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        r,i=map(int,sys.argv[1:])
        with np.load(verify(DIR/"tcaplan"/tag(r,i))/"sealed.npz")as f:d=dict(f)
        a,c=execute(r,i,d,load_control(["fuse"]),weigh())
        assert a["y"].shape==(12,len(LABELS),40)
        np.savez(out/"actual.npz",**a);result(c)
