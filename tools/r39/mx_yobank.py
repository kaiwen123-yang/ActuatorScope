"""New control panel with exactly the same legal prefixes as the two-panel experiment."""
from mx_ylbank import (S as PRE,tag,Path,np,os,sys,json,DIR,verify,dep,Task,result,export,sw_sample,plant,
    streams,build,loadnets,collect,record,packseq,load_all,REFS,batch,TOP,setup)
ROOTS=(4480031,4480032)
POP=tuple((r,i)for r in ROOTS for i in range(72))
S=PRE+("mx_yobank.py","mx_ylbank.py",TOP/"experiments/r39/yo_method.md",TOP/"experiments/r39/yn_method.md")
def generate(r,i,nets,models):
    d=batch(r,i,0,models)
    m,weights,n,*_=models
    s=sw_sample(r,i);b=streams(d,nets);rows=[]
    for j,w in enumerate(weights):
        x={k:q[j]for k,q in d.items()};a,h=collect(s,m,w[0],r,i,0)
        np.testing.assert_array_equal(h["cmd"],d["cmd"][j])
        v=record(a,h,n)[0]
        r0=build(v,x,b["joint"]["z"][j,:,43:49].astype(float))
        rows.append(dict(D=r0["D"]))
    plant.robot.cache_clear()
    keep=("h","aux","X","K","raw","DG","cmd","references","past","q","scale","ref")
    v={k:d[k]for k in keep}
    v.update(packseq(rows))
    v.update({k+"_"+f:q for k,val in b.items()for f,q in val.items()if k in ("joint","event")})
    assert all(np.isfinite(a).all()for a in v.values())
    return v,dict(r=r,i=i,taps=int(d["choice"][:,-1].sum()),gap=float(d["error"].max()))
GROUP=12
def jobs():return list(range(0,len(POP),GROUP))
def key(j):return "b"+str(j)
def asset(r,i):return DIR/"yobank"/key(POP.index((r,i))//GROUP*GROUP)/"done.json"
def read(r,i):
    with np.load(verify(asset(r,i).parent)/(tag(r,i)+".npz"))as t:return dict(t)
def plan():
    q={key(j):Task("mx_yobank.py",(j,),files=S)for j in jobs()}
    q["summary"]=Task("mx_yobank.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(key(j))/"result.json").read_text())for j in jobs()]
        result(dict(n=len(POP),roots=ROOTS,histories=len(POP)*3,taps=sum(x["taps"]for x in a),gap=max(x["gap"]for x in a)))
    else:
        setup(66742);models=load_all();nets=loadnets();data=[];j=int(sys.argv[1])
        for r,i in POP[j:j+GROUP]:
            v,d=generate(r,i,nets,models);data.append(d);np.savez(out/(tag(r,i)+".npz"),**v)
        result(dict(n=len(data),j=j,taps=sum(x["taps"]for x in data),gap=max(x["gap"]for x in data)))
