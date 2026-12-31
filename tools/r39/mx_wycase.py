"""Mechanism interventions on five already selected examples. No gain or change time enters the controller."""
from mx_wyagain import (F,GRID,OPTIONS,sw_sample,tag,verify,Task,DIR,dep,result,export,Path,os,sys,json,np,
       episode,wrap,weigh,load_control,joint_contact,FOCUS,ARMS as PRIOR,key as oldkey)
from wy_policy import package,choose,ARMS,packseq,collect
from zk_forecast import belief,init_world
from jx_episode import latent
from types import FunctionType
CASES=((4320032,28),(4320031,20),(4320032,48),(4320032,3),(4320031,51))
SLOTS=((-1,0.),(0,0.))+tuple((start,level)for start in (20,21,22)for level in (-.26,-.18,-.10,.10,.18,.26))
METHODS=("hold",*ARMS,"blind_original","blind_joint","slope","same_old","same_new")
MORE=("hold","previous","natural_model","natural_controller","primary","short","slope",
           "direct","recurrent","equal_pose","same_old","same_new","joint36","blind_joint","wide")
TRAIN=F+("mx_wyagain.py","mx_wycase.py","jx_episode.py","zp_move.py",DIR/"wyagain/summary/done.json",
       DIR.parents[1]/"work/experiments/r39/wy_case.md")
def change(f,idx):
    start,level=SLOTS[idx]
    def world(*args,**kwargs):
        env=init_world(*args,**kwargs)
        if start>=0:
            env.c["kp"][:]=1.
            if start:env.c["kp"][start:]=1.+level
        return env
    return FunctionType(f.__code__,dict(f.__globals__,init_world=world),argdefs=f.__defaults__)
def original(r,i,truth=False):
    a=tag(r,i)
    d=dict(np.load(verify(DIR/"wytrial"/a)/"locked.npz"))
    assert not d["tap"][:,[OPTIONS.index(k)for k in MORE]].any()
    if truth:return d,np.load(verify(DIR/"wytrial"/("x"+a))/"scored.npz")["y"]
    return d
def prepare(s,m,w,r,i,models,idx,old,h):
    a,obs=change(collect,idx)(s,m,w,r,i,0)
    np.testing.assert_array_equal(obs["cmd"][:20],old["origin"][h,:20])
    v,proof=choose(a,obs,models,True)
    est=belief(obs,models[0])[0]
    moves=[np.zeros((39,6)),*[v[k]for k in ARMS]]
    for k in METHODS[5:]:
        if k.startswith("blind"):moves.append(old["actions"][h,OPTIONS.index(k)])
        else:moves.append(v[k])
    expected=("hold","previous","natural_model","natural_controller","primary",*METHODS[5:])
    if idx==0:
        raw=old["actions"][h,[OPTIONS.index(k)for k in expected]]
        gap=float(abs(raw-moves).max());assert gap<1.e-8
    else:gap=0.
    return dict(moves=np.stack(moves),cmd=obs["cmd"],estimate=est[:6],gap=gap)
def lock(c,j,out):
    m,ws,models=package();r,i=CASES[c];d=original(r,i);s=sw_sample(r,i)
    a=[]
    for idx in range(j,j+5):
        a.append(packseq([prepare(s,m,w[0],r,i,models,idx,d,h)for h,w in enumerate(ws)]))
    v=packseq(a)
    np.savez(out/"locked.npz",**v);result(dict(case=c,first=j,gap=float(v["gap"].max())))
def key(c,j):return "c"+str(c)+"_"+str(j)
def assess(s,m,ws,r,i,idx,moves,cmd,reps):
    rows=[];count=0;play=change(episode,idx)
    for t in reps:
        cells=[]
        for h,w in enumerate(ws):
            for sub in (2,4):
                memo={};vals=[]
                for z in moves[h]:
                    k=z.tobytes()
                    if k not in memo:
                        q=play(s,m,w[0],r,i,0,wrap(z),sub=sub,rep=t)
                        if sub==2:np.testing.assert_array_equal(q["cmd"][:25],cmd[h])
                        if not memo:base=q["cmd"][:30]
                        np.testing.assert_array_equal(q["cmd"][:30],base)
                        memo[k]=q["y"];count+=1
                    vals.append(memo[k])
                cells.append(vals)
        rows.append(cells)
    y=np.asarray(rows);assert np.isfinite(y).all()
    return y,count
def test(c,idx,out):
    r,i=CASES[c];s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    j=idx//5*5;h=idx-j
    p=dep(key(c,j));d=dict(np.load(p/"locked.npz"))
    y,calls=assess(s,m,ws,r,i,idx,d["moves"][h],d["cmd"][h],(0,1))
    gap=0.
    if idx==0:
        source=original(r,i,True)[1]
        cols=("hold","previous","natural_model","natural_controller","primary",*METHODS[5:])
        q=source[:,:,[OPTIONS.index(k)for k in cols]].reshape(3,2,2,len(METHODS),40).transpose(1,0,2,3,4)
        gap=float(abs(q.reshape(y.shape)-y).max());assert gap<1.e-8
    np.savez(out/"test.npz",y=y,est=d["estimate"][h])
    result(dict(case=c,idx=idx,calls=calls,gap=gap))
def repeat(c,j,out):
    r,i=CASES[c];d=original(r,i)
    ids=[OPTIONS.index(k)for k in MORE]
    moves=d["actions"][:,ids]
    y,calls=assess(sw_sample(r,i),load_control(["fuse"]),weigh(),r,i,0,moves,d["origin"],range(j,j+8))
    old=verify(DIR/"wyagain"/oldkey(r,i,j));t=np.load(old/"more.npz")["y"]
    labels=PRIOR if j==2 else FOCUS
    gap=float(abs(y[:,:,[MORE.index(k)for k in labels]]-t).max())
    assert gap<1.e-8
    np.savez(out/"test.npz",y=y);result(dict(case=c,idx=j,calls=calls,gap=gap))
def stats(y):
    v=joint_contact(y,y[:,:,:1]);force=y[:,:,:1,1]-y[...,1]
    ok=v["joint"].all(1)
    return dict(task=v["task"].all(1),complete=ok,large=ok&(force>.01).all(1),
           severe=v["over5"].any(1),minimum_N=force.min(1),mean_N=force.mean(1))
def extra(c):return range(2,66 if not c else 34,8)
def report(out):
    cases=[];repeats=[];est=[];logs=[];solver=[]
    for c,(r,i)in enumerate(CASES):
        rows=[];x=[]
        for j in range(0,20,5):solver.append(json.loads((dep(key(c,j))/"result.json").read_text()))
        for idx in range(20):
            p=dep("x"+key(c,idx));logs.append(json.loads((p/"result.json").read_text()))
            v=dict(np.load(p/"test.npz"));rows.append(v["y"].reshape(1,12,len(METHODS),40));x.append(v["est"])
        fields=stats(np.concatenate(rows));x=np.stack(x)
        for index,(start,shift)in enumerate(SLOTS):
            for j,k in enumerate(METHODS):
                cases.append(dict(root=r,parent=i,index=index,start=start,shift=shift,method=k,
                    **{h:float(v[index,j])if h.endswith("_N")else int(v[index,j])for h,v in fields.items()}))
            if index:
                delta=x[index]-x[1]
                est.append(dict(root=r,parent=i,index=index,start=start,shift=shift,
                    estimated=float(delta.mean()),mae=float(abs(delta-shift).mean())))
        if c<2:
            y=[]
            for j in extra(c):
                p=dep("m"+key(c,j));logs.append(json.loads((p/"result.json").read_text()))
                y.append(np.load(p/"test.npz")["y"])
            y=np.concatenate(y);v=stats(y)
            for h,k in enumerate(MORE):
                repeats.append(dict(root=r,parent=i,method=k,draws=len(y),complete=v["complete"][:,h].sum(),
                      task=v["task"][:,h].sum(),large=v["large"][:,h].sum(),high=v["severe"][:,h].sum(),
                      worst_N=v["minimum_N"][:,h].min(),mean_N=v["mean_N"][:,h].mean()))
    export(out/"stress.csv",cases);export(out/"response.csv",est);export(out/"matched.csv",repeats)
    result(dict(n=len(CASES),settings=len(SLOTS)-1,calls=sum(v["calls"]for v in logs),gap=max(v["gap"]for v in logs),
              locked_gap=max(v["gap"]for v in solver)))
def plan():
    q={}
    for c,(r,i)in enumerate(CASES):
        a=tag(r,i)
        refs=TRAIN+(DIR/"wytrial"/a/"done.json",DIR/"wytrial"/("x"+a)/"done.json")
        for j in range(0,20,5):q[key(c,j)]=Task("mx_wycase.py",("lock",c,j),files=refs)
        for j in range(20):q["x"+key(c,j)]=Task("mx_wycase.py",("test",c,j),(key(c,j//5*5),))
        if c<2:
            for j in extra(c):
                q["m"+key(c,j)]=Task("mx_wycase.py",("repeat",c,j),files=refs+(DIR/"wyagain"/oldkey(r,i,j)/"done.json",))
    # Sign every plan before processing long repetitions when worker slots become available.
    q=dict(sorted(q.items(),key=lambda x:x[0][0]))
    q["summary"]=Task("mx_wycase.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="summary":report(out)
    else:dict(test=test,lock=lock,repeat=repeat)[k](int(sys.argv[2]),int(sys.argv[3]),out)
