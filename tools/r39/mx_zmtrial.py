"""Fresh application of uncertainty-conditioned continuous control with paired alternatives."""
from zm_ensemble import *
from mx_zltrial import GRule,old,nominal,tag,models,label,SEEDS
from mx_flow import Task,dep,result
from mx_zkcontrol import adjust
from mx_qxscore import tables
from qx_stats import export
from dx_contactctl import joint_contact
import os,sys,json
from pathlib import Path
ROOTS=(4100031,4100032)
GRID=tuple((r,i)for r in ROOTS for i in range(72))
TAGS=("stay","nr","guard","wide","triple","box","edge","nominal","nodual","gru","limit","choice")
ACCESS=PFILES+("mx_zkcontrol.py","mx_qxscore.py","qx_stats.py",
    *tuple(DIR/"zlfit"/label("gru",j)/"done.json"for j in SEEDS))
def conditional(a,d,nets,readers,benchmark=True):
    # First choose the direction using only the recovered state. Every test uses the same safety criteria.
    past=support(a,d);g=a.geom;qr=a.ref["qr"][25:]
    b,nn,heads,lift=variables(a,d,nets,readers[0]);v=b[0]["v"]
    L=[([0],5.,lift,nn),([0,1,2],8.,lift,nn),([0,1,2],5.,lift,nn),
       (list(range(6)),5.,lift,nn),([0,1,2,6],5.,lift,nn)]
    if benchmark:
        # Compute all alternatives at an identical trajectory, with independent neural head weights.
        p,s=belief(d,nets)
        ctx=dict(ports=d["per"],past=np.concatenate((d["obs"],d["memory"]),-1),
                 diag=np.r_[d["diag"],p[:11],s[:11]])
        _,W=linearize(v);nd,q0,_=learned(v,ctx,b[0],W,readers[1]);gru=GRule(ctx,b[0],W,readers[2])
        L.extend([([0,1,2],8.,None,None),([0,1,2],8.,nd,q0),([0,1,2],8.,gru,gru.approx)])
    vals=[];ys=[]
    for group,width,n,k in L:
        stack=[b[idx]for idx in group]
        directions=stack if k is None else stack+[k]
        u=direction(directions,past,g,qr,width=width,axis=.45)
        trials=grid(v,u)
        gmax=0.;selected=u*0.
        if trials is not None:
            dz,de=score(n if n else lift,b[0],past,trials)
            both=np.maximum(dz,de)if k is not None else dz.copy()
            for t in range(len(trials[0])):
                y=both[t]
                if y[:2].max()>=-DRY or y[2:].max()>DRY:continue
                gain=-y[1]
                for w in stack[1:]:
                    dd=flags(sim(w["v"],trials[0][t])["y"],w["y"],past)
                    if dd[:2].max()>=-DRY or dd[2:].max()>DRY:break
                    gain=min(gain,-dd[1])
                else:
                    if gain>gmax:gmax=gain;selected=trials[0][t]
        vals.append(gmax);ys.append(selected)
    # Bound the reference increment, re-screen on the nonlinear paths even when interpolating.
    k=int(np.argmax(vals[1:5]))+1
    def cap(j):
        q=ys[j];u=q*min(1.,.00070/max(1.e-12,abs(q).max()))
        if abs(q).max()<=.00070:return q
        idx=L[j][0]
        h=sim(v,u,log=True);trial=u[None],h["y"][None],wave(h["h"],v["args"][4])[None]
        dz,de=score(lift,b[0],past,trial)
        d=np.maximum(dz,de)[0]
        if max(d[:2])>=-DRY or max(d[2:])>DRY:return q*0.
        for i in idx[1:]:
            delta=flags(sim(b[i]["v"],u)["y"],b[i]["y"],past)
            if max(delta[:2])>=-DRY or max(delta[2:])>DRY:return q*0.
        return u
    ys.extend([cap(1),cap(k)])
    return np.stack(ys),np.array(vals),k+2
def plan_seat(s,r,i,m,w,nets,readers):
    a,d,pkt=nominal(s,m,w,r,i)
    nr,score_nr=old(a,pkt,m)
    v,g,pick=conditional(a,d,nets,readers)
    return np.concatenate([np.zeros((1,39,6)),nr[None],v]),np.r_[score_nr,g],d["cmd"],pick
def lock(r,i,out):
    m=load_control(["fuse"]);s=sw_sample(r,i);ws=weigh()
    nets=ensemble("joint");readers=[models(k)for k in ("tangent","nodual","gru")]
    z,g,cmd,pick=map(np.stack,zip(*(plan_seat(s,r,i,m,w[0],nets,readers)for w in ws)))
    assert z.shape==(3,len(TAGS),39,6)and np.isfinite(z).all()
    np.savez(out/"legal.npz",z=z,g=g,pick=pick,cmd=cmd);result(dict(root=r,i=i,tags=TAGS))
def play(r,i,out):
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i)
    data=dict(np.load(dep(tag(r,i))/"legal.npz"));y=[];calls=0
    for j,w in enumerate(ws):
        cells=[]
        for rep in (0,1):
            for sub in (2,4):
                p=[];taken={}
                for z in data["z"][j]:
                    key=z.tobytes()
                    if key not in taken:
                        q=episode(s,m,w[0],r,i,z=wrap(z),sub=sub,rep=rep)
                        if sub==2:np.testing.assert_array_equal(q["cmd"][:25],data["cmd"][j])
                        if not taken:first=q["cmd"][:25]
                        np.testing.assert_array_equal(first,q["cmd"][:25])
                        taken[key]=q["y"];calls+=1
                    p.append(taken[key])
                cells.append(p)
        y.append(cells)
    assert np.isfinite(y).all()
    np.savez(out/"trial.npz",y=y);result(dict(root=r,i=i,calls=calls))
def close(out):
    yy=[];amp=[];calls=0
    for r,i in GRID:
        t=tag(r,i);p=dep(t);q=dep("act"+t)
        yy.append(np.load(q/"trial.npz")["y"])
        amp.append(abs(np.load(p/"legal.npz")["z"]).max((2,3)))
        calls+=json.loads((q/"result.json").read_text())["calls"]
    y=np.stack(yy);amp=np.stack(amp)
    pairs=[("wide",k)for k in ("nr","guard","nominal","nodual","gru","triple","limit")]+[
        ("box","guard"),("triple","guard"),("choice","guard"),("limit","nr")]
    s=tables(out,"new",y,TAGS,pairs,dict(physical=[1,7],main=[3,4,5,6],all=list(range(1,len(TAGS)))))
    rows=[];repeat=[]
    for j,k in enumerate(TAGS):
        a=y[:,:,:,j];b=y[:,:,:,0];gain=b[...,1]-a[...,1]
        for u in np.flatnonzero(s["joint"][:,j]):
            rows.append(dict(root=GRID[u][0],parent=GRID[u][1],name=k,min_N=gain[u].min(),large=int(s["large"][u,j])))
        f=joint_contact(a,b)
        repeat.append(dict(method=k,n=len(y),any_edit=int((amp[:,:,j]>0).any(1).sum()),
                all_edit=int((amp[:,:,j]>0).all(1).sum()),peak_ref_mrad=amp[:,:,j].max()*1e3,
                single=int(f["joint"][:,0,0].sum()),four=int(f["joint"][:,0].all(1).sum()),joint=int(s["joint"][:,j].sum())))
    if rows:export(out/"cases.csv",rows)
    export(out/"drop.csv",repeat);adjust(out,"m3")
    result(dict(roots=ROOTS,parents=len(y),calls=calls,logical=y.shape[0]*12*len(TAGS),methods=TAGS))
def plan():
    jobs={}
    for r,i in GRID:
        k=tag(r,i)
        jobs[k]=Task("mx_zmtrial.py",("lock",r,i),files=ACCESS)
        jobs["act"+k]=Task("mx_zmtrial.py",("play",r,i),(k,))
    jobs["summary"]=Task("mx_zmtrial.py",("grade",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="grade":close(out)
    else:dict(lock=lock,play=play)[op](int(sys.argv[2]),int(sys.argv[3]),out)
