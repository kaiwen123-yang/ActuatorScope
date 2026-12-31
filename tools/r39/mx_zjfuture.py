"""Out-of-draw stability of the final switch, including all its early triggers, successful or not."""
from mx_zjswitch import JROOT,CASES,NAMES,DIR,tag,verify,JF,Task,result,dep,sw_sample,load_control,weigh,episode,wrap,export,joint_contact
import json,os,sys,numpy as np
from pathlib import Path
KEEP=("hold","nr","wide","reduced","shrink65","shrink36","early_only","gate65","any65","select36")
LONG=((4180031,17),(4180031,33),(4180031,64),(4180031,66))
EXTRA=tuple(range(10,66,8))
def work():return [(*q,2)for q in CASES]+[(*q,j)for q in LONG for j in EXTRA]
def node(r,i,j):return tag(r,i)+"f"+str(j)
def play(r,i,j,out):
    d=np.load(verify(DIR/"zjswitch"/tag(r,i))/"policy.npz")
    assert not d["tap"].any()
    u=d["moves"][:,[NAMES.index(t)for t in KEEP]]
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i)
    count=0;values=[]
    for rep in range(j,j+8):
        block=[]
        for h,w in enumerate(ws):
            for den in (2,4):
                a=[];memo={}
                for k,z in enumerate(u[h]):
                    key=z.tobytes()
                    if key not in memo:
                        v=episode(s,m,w[0],r,i,0,wrap(z),sub=den,rep=rep)
                        if not memo:common=v["cmd"][:25]
                        np.testing.assert_array_equal(v["cmd"][:25],common)
                        if den==2:np.testing.assert_array_equal(common,d["zero"][h])
                        memo[key]=v["y"];count+=1
                    a.append(memo[key])
                block.append(a)
        values.append(block)
    assert np.isfinite(values).all()
    np.savez(out/"grid.npz",y=values)
    result(dict(r=r,i=i,draw=j,calls=count))
def summarize(y):
    b=y[...,:1,:];ok=joint_contact(y,b);g=b[...,1]-y[...,1]
    return dict(task=ok["task"].all(2),joint=ok["joint"].all(2),
             large=(ok["joint"]&(g>.01)).all(2),high=ok["over5"].any(2),gain=g.mean(2),worst=g.min(2))
def close(out):
    def read(r,i,j):return np.load(dep(node(r,i,j))/"grid.npz")["y"]
    orig=[];fresh=[];extra=[];selected=set();count=0
    for r,i in CASES:
        h=tag(r,i)
        policy=np.load(verify(DIR/"zjswitch"/h)/"policy.npz")
        old=np.load(verify(DIR/"zjswitch"/("test"+h))/"actual.npz")["y"][:,:,[NAMES.index(t)for t in KEEP]]
        old=old.reshape(3,2,2,len(KEEP),40).transpose(1,0,2,3,4).reshape(2,6,len(KEEP),40)
        if (policy["gain"][np.arange(3),policy["choice"]]>.01).any():selected.add((r,i))
        if summarize(old[None])["large"][0,:,KEEP.index("gate65")].all():selected.add((r,i))
        orig.append(old);a=read(r,i,2);fresh.append(a)
        if (r,i)in LONG:
            m=summarize(np.concatenate([a,*[read(r,i,j)for j in EXTRA]])[None])
            for j,t in enumerate(KEEP):
                extra.append(dict(r=r,i=i,controller=t,n=64,
                     **{k:int(m[k][0,:,j].sum())for k in ("task","joint","large","high")},
                     mean_N=m["gain"][0,:,j].mean(),min_N=m["worst"][0,:,j].min()))
    assert selected==set(LONG)
    r=summarize(np.stack(orig));q=summarize(np.stack(fresh))
    rows=[];pairs=[];rng=np.random.default_rng(58541)
    for group,I in (("all",np.arange(len(CASES))),("fit_family",np.flatnonzero(np.arange(144)%4<2)),
                   ("new_family",np.flatnonzero(np.arange(144)%4>=2)),("j31",np.arange(72)),("j32",np.arange(72,144))):
        for j,arm in enumerate(KEEP):
            v=q["joint"][I,:,j];ini=r["joint"][I,:,j].all(1)
            rows.append(dict(group=group,arm=arm,n=len(I),events=len(I)*8,original=int(ini.sum()),
                joint=int(v.sum()),full8=int(v.all(1).sum()),full10=int((ini&v.all(1)).sum()),
                at_least6=int((v.sum(1)>=6).sum()),task=int(q["task"][I,:,j].sum()),
                high=int(q["high"][I,:,j].sum()),high_any=int(q["high"][I,:,j].any(1).sum()),
                large=int(q["large"][I,:,j].sum()),large8=int(q["large"][I,:,j].all(1).sum()),
                gain_N=q["gain"][I,:,j].mean()))
    w=np.hstack([rng.multinomial(72,np.full(72,1./72),size=16000)for t in JROOT])/144.
    for k in ("task","joint","large","high","gain"):
        y=q[k].mean(1);primary=KEEP.index("gate65")
        for j,arm in enumerate(KEEP):
            if j in (0,primary):continue
            v=y[:,primary]-y[:,j];lo,hi=np.quantile(w@v,[.025,.975])
            pairs.append(dict(ref=arm,metric=k,n=len(v),delta=v.mean(),lo=lo,hi=hi))
    export(out/"repeated.csv",rows);export(out/"additional.csv",extra);export(out/"effects.csv",pairs)
    result(dict(roots=JROOT,n=144,new_draws=8,selected=4,total_selected_draws=64,
        calls=sum(json.loads((dep(node(*v))/"result.json").read_text())["calls"]for v in work()),
        logical=len(work())*8*6*len(KEEP)))
def plan():
    jobs={}
    for r,i,j in work():
        q=tag(r,i);f=JF+(DIR/"zjswitch"/q/"done.json",DIR/"zjswitch"/("test"+q)/"done.json",DIR/"zjswitch/summary/done.json")
        jobs[node(r,i,j)]=Task("mx_zjfuture.py",(r,i,j),files=f)
    jobs["summary"]=Task("mx_zjfuture.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:play(*map(int,sys.argv[1:]),out)
