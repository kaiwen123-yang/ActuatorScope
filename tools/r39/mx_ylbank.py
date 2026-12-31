"""Two new development panels. Keep only self-contained inputs for planning, not executable outcomes."""
from mx_yhseries import (FH,setup,tag,Path,np,os,sys,json,DIR,verify,dep,Task,result,export,sw_sample,plant,
    streams,build,loadnets,collect,record,packseq)
from mx_ycscene import load_all,REFS,batch
from mx_flow import TOP
ROOTS=(4460031,4460032,4470031,4470032)
POP=tuple((r,i)for r in ROOTS for i in range(72))
S=FH+("mx_ylbank.py","mx_yhseries.py","mx_ycscene.py",TOP/"experiments/r39/yl_protocol.md",DIR/"yhgrade/summary/done.json")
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
    keep=("X","K","raw","DG","cmd","references","past","q","scale","ref")
    v={k:d[k]for k in keep}
    v.update(packseq(rows))
    v.update({k+"_"+f:q for k,val in b.items()for f,q in val.items()if k in ("joint","event")})
    assert all(np.isfinite(a).all()for a in v.values())
    return v,dict(r=r,i=i,taps=int(d["choice"][:,-1].sum()),gap=float(d["error"].max()))
GROUP=3
def jobs():return list(range(0,len(POP),GROUP))
def key(j):return "b"+str(j)
def asset(r,i):return DIR/"ylbank"/key(POP.index((r,i))//GROUP*GROUP)/"done.json"
def read(r,i):
    with np.load(verify(asset(r,i).parent)/(tag(r,i)+".npz"))as t:return dict(t)
def plan():
    q={key(j):Task("mx_ylbank.py",(j,),files=S)for j in jobs()}
    q["summary"]=Task("mx_ylbank.py",("summary",),tuple(q));return q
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
