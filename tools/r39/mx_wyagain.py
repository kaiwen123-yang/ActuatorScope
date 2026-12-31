"""Do outcomes persist with different future packets? Lock all policies once and never recompute the choice.
Eight repeats for everyone, a fixed 12-case diagnostic stratum with more draws for prior disagreements."""
from mx_wytrial import SRC,GRID,OPTIONS,sw_sample,tag,verify,Task,DIR,dep,result,export,Path,os,sys,json,np
from mx_wdtrial import episode,wrap,weigh,load_control
from mx_wkpool import performance
from dx_contactctl import joint_contact
from qx_stats import compare,panels
from mx_qxscore import scorevals
ARMS=("hold","previous","primary","short","wide","natural_model","natural_controller","slope",
      "joint36","direct","recurrent","same_old","same_new")
FOCUS=("hold","previous","primary","short","slope")
SELECT={(4320031,k)for k in (0,20,27,37,51)}|{(4320032,k)for k in (3,12,28,37,45,48,60)}
KEY=(4320032,28)
F=SRC+("mx_wyagain.py","mx_wytrial.py","mx_wkpool.py","mx_wkmore.py",DIR/"wytrial/summary/done.json")
def nominal(r,i):
    p=verify(DIR/"wytrial"/tag(r,i))
    v=verify(DIR/"wytrial"/("x"+tag(r,i)))
    ids=[OPTIONS.index(k)for k in ARMS]
    with np.load(p/"locked.npz")as d:
        assert not d["tap"][:,ids].any()
        z=d["actions"][:,ids];first=d["origin"]
    q=np.load(v/"scored.npz")["y"][:,:,ids]
    return z,first,q
def work(r,i,start,end,out):
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    acts,cmd,truth=nominal(r,i)
    N=len(ARMS)if start==2 else len(FOCUS)
    ids=np.arange(N)if start==2 else [ARMS.index(k)for k in FOCUS]
    vals=[];calls=0;gap=0.;replayed=0
    for rep in ([0]if start==2 else [])+list(range(start,end)):
        cols=[]
        for h,w in enumerate(ws):
            if rep==0 and h:continue
            for den in ((2,4)if rep else (2,)):
                row=[];memo={}
                for j in ids:
                    z=acts[h,j];key=z.tobytes()
                    if key not in memo:
                        o=episode(s,m,w[0],r,i,0,wrap(z),sub=den,rep=rep)
                        if not j:original=o["cmd"][:30]
                        np.testing.assert_array_equal(o["cmd"][:30],original)
                        if den==2:np.testing.assert_array_equal(o["cmd"][:25],cmd[h])
                        memo[key]=o["y"];calls+=int(rep>0);replayed+=int(rep==0)
                    row.append(memo[key])
                cols.append(row)
        if rep:vals.append(cols)
        else:gap=float(abs(np.stack(cols[0])-truth[0,0]).max())
    y=np.array(vals)
    assert gap<1.e-8 and y.shape==(end-start,6,N,40)and np.isfinite(y).all()
    np.savez(out/"more.npz",y=y)
    result(dict(root=r,parent=i,start=start,end=end,gap=gap,calls=calls,replay=replayed,logical=(end-start)*6*N))
def key(r,i,start):return tag(r,i)+"_"+str(start)
def schedule(r,i):
    limit=66 if (r,i)==KEY else 34 if (r,i)in SELECT else 10
    return [(j,j+8)for j in range(2,limit,8)]
def report(out):
    base=[];fresh=[];special=[];logs=[];failures=[]
    for r,i in GRID:
        z,cmd,q=nominal(r,i);base.append(q);extra=[]
        for j,h in schedule(r,i):
            p=dep(key(r,i,j));t=np.load(p/"more.npz")["y"]
            logs.append(json.loads((p/"result.json").read_text()))
            if j==2:
                fresh.append(t)
                extra.append(t[:,:,[ARMS.index(n)for n in FOCUS]])
            else:extra.append(t)
        a=q[None];br=scorevals(a,a[:,:,:,:1]);keep=br["joint"][0]
        before,after=keep[1:3]
        include=(before!=after)or br["large"][0,2]
        assert bool(include)==((r,i)in SELECT)
        if include:
            label="large"if (r,i)==KEY else "gain"if after else "loss"
            for j,method in enumerate(ARMS):
                d=q[:,:,j]-q[:,:,0]
                maxerr=d.max((0,1))
                failures.append(dict(root=r,parent=i,group=label,method=method,complete=int(keep[j]),
                   gain_N=-d[...,1].max(),pressure=int((maxerr[:2]>=-1.e-7).sum()),
                   pose=int((maxerr[2:4]>1.e-7).sum()),release=int((maxerr[4:7]>1.e-7).sum()),
                   axes="|".join(c+str(h+1)for k,c in enumerate(("I","T","Ipeak","Tpeak"))for h in range(6)
                             if maxerr[16+6*k+h]>1.e-7)))
            v=np.concatenate(extra)
            g=joint_contact(v,v[:,:,:1]);delta=v[:,:,:1,1]-v[...,1]
            for j,k in enumerate(FOCUS):
                ok=g["joint"][:,:,j].all(1)
                special.append(dict(root=r,parent=i,group=label,method=k,draws=len(v),complete=ok.sum(),
                     task=g["task"][:,:,j].all(1).sum(),large=(ok&(delta[:,:,j]>.01).all(1)).sum(),
                     high=g["over5"][:,:,j].any(1).sum(),min_N=delta[:,:,j].min(),mean_N=delta[:,:,j].mean()))
    m=performance(np.stack(base),np.stack(fresh))
    x=np.stack(list(m.values()),-1)
    pairs=[("primary",k)for k in ARMS[1:]if k not in ("primary","same_old","same_new")]+[("same_new","same_old"),("slope","previous")]
    rows,stats=compare(ARMS,x,list(m),pairs,("nominal","full_rate","all10","severe","mean_N","large_rate"))
    for a in rows:
        for k in ("nominal","task12","large12","high12","opportunities","all8","all10","large8","large10","high8"):
            a[k]=int(round(a[k]*a["n"]))
        a["group"]={"r31":"4320031","r32":"4320032"}.get(a["group"],a["group"])
    for a,b in (("methods",rows),("pairs",stats),("cases",special),("channels",failures)):export(out/(a+".csv"),b)
    result(dict(n=len(GRID),selected=len(SELECT),methods=len(ARMS),common=8,logical=sum(t["logical"]for t in logs),
        calls=sum(t["calls"]for t in logs),replay=sum(t["replay"]for t in logs),gap=max(t["gap"]for t in logs)))
def plan():
    q={}
    for r,i in GRID:
        pins=tuple(DIR/"wytrial"/(prefix+tag(r,i))/"done.json"for prefix in ("","x"))
        for j,h in schedule(r,i):
            q[key(r,i,j)]=Task("mx_wyagain.py",(r,i,j,h),files=F+pins)
    q["summary"]=Task("mx_wyagain.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:work(*map(int,sys.argv[1:]),out)
