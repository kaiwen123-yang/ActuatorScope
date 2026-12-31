"""Re-evaluate the finite-step controller on eight further sensor futures with fixed sealed actions."""
from mx_wkcontrol import (SOURCES,LABELS,PRIMARY,PEOPLE,tag,sw_sample,DIR,verify,dep,Task,result,Path,os,sys,
        json,np,export,compare)
from mx_wdtrial import load_control,weigh,episode,wrap
from mx_wkpool import performance
from qx_stats import panels
from mx_zkcontrol import adjust
ARMS=("hold","wide","short","previous","wy","common","joint_end","joint_mix",PRIMARY,
      "physics_opt","nofield_opt","direct_opt","oldA","optA","endB","optB")
IDS=[LABELS.index(x)for x in ARMS]
S=SOURCES+("mx_wkcontrol.py","mx_wkrepeat.py","mx_wkpool.py","qx_stats.py",
    DIR/"wkcontrol/summary/done.json",DIR.parents[1]/"work/experiments/r39/wk_again.md")
def signed(r,i):
    k=tag(r,i)
    p=verify(DIR/"wkcontrol"/k);a=verify(DIR/"wkcontrol"/("x"+k))
    with np.load(p/"locked.npz")as f:d=f["actions"][:,IDS];t=f["tap"][:,IDS]
    y=np.load(a/"scored.npz")["y"][:,:,IDS]
    return d,t,y
def work(r,i,out):
    z,t,y=signed(r,i)
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    data=[];calls=0;rechecked=0
    for v in (0,*range(2,10)):
        cells=[]
        for h,w in enumerate(ws):
            if not v and h:continue
            for b in ((2,4)if v else (2,)):
                cache={};rows=[];base={}
                for a,k in zip(z[h],t[h]):
                    key=a.tobytes(),int(k)
                    if key not in cache:
                        x=episode(s,m,w[0],r,i,int(k),wrap(a),sub=b,rep=v)
                        if k in base:np.testing.assert_array_equal(base[k],x["cmd"][:30])
                        else:base[k]=x["cmd"][:30].copy()
                        cache[key]=x["y"];calls+=int(v>0);rechecked+=int(v==0)
                    rows.append(cache[key])
                cells.append(rows)
        if v:data.append(cells)
        else:op=float(abs(np.stack(cells[0])-y[0,0]).max())
    assert op<1.e-8 and np.isfinite(data).all()
    np.savez(out/"measurements.npz",y=data)
    result(dict(r=r,i=i,calls=calls,checks=rechecked,gap=op))
def close(out):
    a=[];b=[];logs=[]
    for r,i in PEOPLE:
        a.append(signed(r,i)[2])
        p=dep(tag(r,i));b.append(np.load(p/"measurements.npz")["y"])
        logs.append(json.loads((p/"result.json").read_text()))
    v=performance(np.stack(a),np.stack(b))
    q=np.stack(list(v.values()),-1)
    pairs=[(PRIMARY,k)for k in ARMS[1:12]if k!=PRIMARY]+[("optA","oldA"),("optB","endB"),("joint_end","previous")]
    rows,comparisons=compare(ARMS,q,list(v),pairs,("nominal","all10","full_rate","large_rate","severe","mean_N"))
    for a in rows:
        for k in ("nominal","task12","large12","high12","opportunities","all8","all10","large8","large10","high8"):
            a[k]=int(round(a[k]*a["n"]))
    export(out/"methods.csv",rows);export(out/"effects.csv",comparisons);adjust(out,"a3")
    result(dict(n=144,common=8,methods=len(ARMS),logical=144*8*6*len(ARMS),
            calls=sum(w["calls"]for w in logs),gap=max(w["gap"]for w in logs),checks=sum(w["checks"]for w in logs)))
def plan():
    q={}
    for r,i in PEOPLE:
        k=tag(r,i)
        pins=tuple(DIR/"wkcontrol"/(p+k)/"done.json"for p in ("","x"))
        q[k]=Task("mx_wkrepeat.py",(r,i),files=S+pins)
    q["summary"]=Task("mx_wkrepeat.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
