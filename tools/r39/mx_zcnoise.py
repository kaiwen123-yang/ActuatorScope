"""Every system receives eight additional future sensor traces, with the preexisting plan locked.
For the two old large-gain witnesses also measure 56 more traces. No reselection."""
from mx_zxtrial import (ROOTS,GRID,tag,DIR,Task,dep,verify,result,episode,wrap,load_control,weigh,
              sw_sample,TAGS,export,joint_contact)
from mx_zbfield import BF
from mx_flow import summary
import numpy as np,os,sys,json
from pathlib import Path
BASE=("hold","ABC","wide","nr","no_cross","no_response","adapt","winner","prior")
ARMS=BASE+("only_B","only_C")
EXAMPLES=((4140031,13),(4140031,64))
EXTRA=(10,18,26,34,42,50,58)
def jobs():
    return [(r,i,2)for r,i in GRID]+[(r,i,k)for r,i in EXAMPLES for k in EXTRA]
def name(r,i,k):return tag(r,i)+"v"+str(k)
def measure(r,i,k,out):
    q=tag(r,i)
    p=np.load(verify(DIR/"zxtrial"/q)/"legal.npz")
    assert not p["tap"][:,TAGS.index("ABC")].any()
    a=np.load(verify(DIR/"zbfield"/q)/"pairs.npz")["proposals"]
    v=np.concatenate([p["move"][:,[TAGS.index(z)for z in BASE]],a[:,1:3]],1)
    assert not v[:,0].any()
    s=sw_sample(r,i);m=load_control(["fuse"]);w=weigh()
    values=[];calls=0
    for rep in range(k,k+8):
        row=[]
        for h,state in enumerate(w):
            for den in (2,4):
                data=[];cache={}
                for act in v[h]:
                    key=act.tobytes()
                    if key not in cache:
                        z=episode(s,m,state[0],r,i,0,wrap(act),rep=rep,sub=den)
                        if not cache:prefix=z["cmd"][:25]
                        np.testing.assert_array_equal(prefix,z["cmd"][:25])
                        if den==2:np.testing.assert_array_equal(prefix,p["readings"][h,0])
                        cache[key]=z["y"];calls+=1
                    data.append(cache[key])
                row.append(data)
        values.append(row)
    assert np.isfinite(values).all()
    np.savez(out/"scores.npz",y=values)
    result(dict(root=r,i=i,start=k,calls=calls))
def process(y):
    tag0=joint_contact(y,y[...,:1,:])
    d=y[...,:1,1]-y[...,1]
    return dict(joint=tag0["joint"].all(2),large=(tag0["joint"]&(d>.01)).all(2),
                task=tag0["task"].all(2),high=tag0["over5"].any(2),gain=d.mean(2),low=d.min(2))
def close(out):
    import csv
    p=verify(DIR/"zxtrial/summary")
    witnesses=list(csv.DictReader(open(p/"witness.csv")))
    assert set((int(v["root"]),int(v["parent"]))for v in witnesses if v["large"]=="1")==set(EXAMPLES)
    def source(r,i,k):return np.load(dep(name(r,i,k))/"scores.npz")["y"]
    orig=[];fresh=[];more=[]
    for r,i in GRID:
        q=tag(r,i)
        z=np.load(verify(DIR/"zxtrial"/("act"+q))/"values.npz")["y"]
        f=np.load(verify(DIR/"zbfield"/("run"+q))/"labels.npz")["y"]
        b=np.concatenate([z[:,:,[TAGS.index(k)for k in BASE]],f[:,:,1:3]],2)
        base=b.reshape(3,2,2,len(ARMS),40).transpose(1,0,2,3,4).reshape(2,6,len(ARMS),40)
        orig.append(base)
        a=source(r,i,2);fresh.append(a)
        if (r,i)in EXAMPLES:
            y=np.concatenate([a,*[source(r,i,k)for k in EXTRA]])
            s=process(y[None])
            for j,arm in enumerate(ARMS[1:],1):
                more.append(dict(root=r,i=i,arm=arm,draws=len(y),**{k:int(s[k][0,:,j].sum())for k in ("joint","large","high","task")},
                      mean_N=s["gain"][0,:,j].mean(),min_N=s["low"][0,:,j].min()))
    original=process(np.stack(orig));recent=process(np.stack(fresh))
    all_ten=np.concatenate([original["joint"],recent["joint"]],1)
    table=[];pairs=[];rng=np.random.default_rng(57471)
    for group,ids in (("all",np.arange(144)),("novel",np.flatnonzero(np.arange(144)%4>=2)),
                      ("familiar",np.flatnonzero(np.arange(144)%4<2)),("r1",np.arange(72)),("r2",np.arange(72,144))):
        for j,arm in enumerate(ARMS):
            p=original["joint"][ids,:,j].all(1);q=recent["joint"][ids,:,j]
            table.append(dict(group=group,method=arm,n=len(ids),original=int(p.sum()),any8=int(q.any(1).sum()),
                    hits=int(q.sum()),opportunities=q.size,all8=int(q.all(1).sum()),all10=int(all_ten[ids,:,j].all(1).sum()),
                    at_least6=int((q.sum(1)>=6).sum()),large8=int(recent["large"][ids,:,j].all(1).sum()),
                    large_hits=int(recent["large"][ids,:,j].sum()),task8=int(recent["task"][ids,:,j].all(1).sum()),
                    high_any=int(recent["high"][ids,:,j].any(1).sum()),high_hits=int(recent["high"][ids,:,j].sum()),
                    slide_N=recent["gain"][ids,:,j].mean(),original_kept_hits=int(q[p].sum())))
    w=np.hstack([rng.multinomial(72,np.full(72,1./72),size=16000)for r in ROOTS])/144.
    for k in ("joint","large","high","gain","task"):
        a=recent[k].mean(1)
        for j in range(2,len(ARMS)):
            d=a[:,1]-a[:,j];lo,hi=np.quantile(w@d,[.025,.975])
            pairs.append(dict(ref=ARMS[j],metric=k,n=len(d),delta=d.mean(),lo=lo,hi=hi))
    export(out/"all.csv",table);export(out/"extended.csv",more);export(out/"paired.csv",pairs)
    result(dict(roots=ROOTS,n=144,extra=8,selected=2,selected_total=64,arms=ARMS,
         logical=len(jobs())*8*6*len(ARMS),calls=sum(json.loads((dep(name(*j))/"result.json").read_text())["calls"]for j in jobs())))
def plan():
    f=BF+("mx_zbfield.py",DIR/"zxtrial/summary/done.json",DIR/"zbfield/summary/done.json")
    a={}
    for r,i,k in jobs():
        q=tag(r,i)
        a[name(r,i,k)]=Task("mx_zcnoise.py",(r,i,k),files=f+tuple(DIR/g/(h+q)/"done.json"for g,h in
                (("zxtrial",""),("zxtrial","act"),("zbfield",""),("zbfield","run"))))
    a["summary"]=Task("mx_zcnoise.py",("close",),tuple(a))
    return a
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="close":close(out)
    else:measure(*map(int,sys.argv[1:]),out)
