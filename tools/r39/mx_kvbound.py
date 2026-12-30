"""Audit only. Compare full-window and suffix responses under fixed feedback on the same new parents.
Rows named given_* deliberately use future information from branch 0 and are never deployed.
"""
from kv_window import *
from mx_flow import Task,dep,result,verify_graph
from base39 import export
from pathlib import Path
import os,sys
ROOT=4030021
N=72
LABELS=("stay","suffix","full","near","given_suffix","given_full")
def suffix(trace,full):
    tail=trace[100:]
    a=full[FD_IDX].copy()
    a[0]=np.sqrt(tail[:,15].mean());a[2]=np.sqrt(tail[:,16:18].sum(1).mean())
    a[6:18]=np.sqrt(tail[:,18:30].mean(0))
    a[PEAK]=tail[:,30:43].max(0)
    return a
def one(i,m,ncols=48):
    sample=sw_sample(ROOT,i);p=collect_prefix(sample,m,ROOT,i)
    empty=np.zeros((44,6))
    def measure(move):
        x,t,_=actual(sample,m,ROOT,i,2,move)
        np.testing.assert_array_equal(p["cmd"],x["issued"][:20])
        y=t["values"]
        return x,np.stack((suffix(t["measured"],y),y[FD_IDX])),y
    past,previous,y=measure(empty)
    h=int(past["hyp"])
    info,col=model_info(p["origin"],m[1]["fuse"],m[3],h)
    acts=[empty];stats=[];pred=[]
    for pref,near in ((None,False),(p["prefix"],False),(p["prefix"],True)):
        v=alternatives(info,col,pref,near)
        a,r=choose(info,v,pref);acts.append(a);stats.append(r);pred.append(v)
    g=np.zeros((2,30,48));basis=reserved_basis(5)
    counter=1
    for j,e in enumerate(np.eye(48)[:ncols]):
        v=FD_EPS*(basis@e.reshape(8,6))
        a,f,_=measure(v);b,r,_=measure(-v)
        for k in (a,b):np.testing.assert_array_equal(k["issued"][:25],past["issued"][:25])
        g[:,:,j]=(f-r)/(2.*FD_EPS);counter+=2
    if ncols<48:return dict(g=g)
    for mode in range(2):
        v=stack_mn([g[mode]],col)
        a=basis@v.reshape(8,6);best=0.;winner=empty;scale=0.
        if abs(a).max()>1.e-10:
            for step in FD_RATIOS:
                x,z,new=measure(step*a);counter+=1
                np.testing.assert_array_equal(x["issued"][:25],past["issued"][:25])
                if qualifies(z[mode],previous[mode])and new[6]<=y[6]+DRY:
                    gain=previous[mode,1]-z[mode,1]
                    if gain>best:winner=step*a;best=gain;scale=step
        acts.append(winner);stats.append(np.array([abs(a).max(),scale,best]))
    norm=lambda x:np.linalg.norm(x,axis=-1)
    row=lambda x:x/norm(x)[...,None].clip(1.e-10)
    est=info[0]["G"]*col
    q=g[1]*col
    r=g[0]*col
    return dict(edits=np.stack(acts),stats=np.stack(stats),prefix=past["issued"][:25],calls=counter,
           active=norm(q)>1.e-10,cos=(row(q)*row(est)).sum(-1),mismatch=(norm(r)>1.e-10)!=(norm(q)>1.e-10),
           past_dominates=previous[1,PEAK]>previous[0,PEAK]+DRY,
           estimated_dominates=p["prefix"][1]>info[0]["output"][PEAK]+DRY)
def design(i,out):
    q=one(i,load_control(["fuse"]))
    save(out/"design.npz",**q)
    result(dict(i=i,calls=q["calls"]))
def execute(i,out):
    d=dict(np.load(dep("d"+str(i))/"design.npz"))
    sample=sw_sample(ROOT,i);m=load_control(["fuse"]);trials=[];runs=0
    for rep in (0,1):
        for sub in (2,4):
            vals=[];cache={}
            for move in d["edits"]:
                key=move.tobytes()
                if key not in cache:
                    r=run_stream(sample,m,"fuse","stay",ROOT,i,rep,sub,(np.zeros(64,bool),True),fixed=move)
                    if not vals:
                        prefix=r["cmd"][:25]
                        if sub==2:np.testing.assert_array_equal(prefix,d["prefix"])
                    np.testing.assert_array_equal(prefix,r["cmd"][:25])
                    cache[key]=r["y"][:40];runs+=1
                vals.append(cache[key])
            trials.append(vals)
    save(out/"feedback.npz",y=np.array(trials).reshape(2,2,len(LABELS),40),runs=np.array(runs))
    result(dict(i=i,runs=runs))
def close(out):
    data=pack([dict(np.load(dep("d"+str(i))/"design.npz"))for i in range(N)])
    scores=pack([dict(np.load(dep("t"+str(i))/"feedback.npz"))for i in range(N)])
    y=scores["y"];rows=[];ax=[]
    for j,name in enumerate(LABELS):
        flags=joint_contact(y[:,:,:,j],y[:,:,:,0])
        for rep in (0,1):
            z=y[:,rep,:,j]
            a={k:int(v[:,rep].any(1).sum())if k in ("burden","over5")else int(v[:,rep].all(1).sum())for k,v in flags.items()}
            rows.append(dict(method=name,future=rep,n=N,edited=int((abs(data["edits"][:,j]).max((1,2))>1.e-10).sum()),
                  **a,full_N=z[...,0].mean(),slide_N=z[...,1].mean(),peak_N=z[...,4].mean(),
                  large=int((flags["joint"][:,rep].all(1)&((z-y[:,rep,:,0])[...,1]<-.01).all(1)).sum())))
    for j,col in enumerate(PEAK):
        truth=data["past_dominates"][:,j];pred=data["estimated_dominates"][:,j]
        a=data["active"][:,col]
        ax.append(dict(channel=int(col),n=N,past=int(truth.sum()),estimated=int(pred.sum()),wrong=int((truth!=pred).sum()),
                 active_switch=int(data["mismatch"][:,col].sum()),active=int(a.sum()),cosine=data["cos"][a,col].mean()))
    export(out/"scores.csv",rows);export(out/"peaks.csv",ax)
    z=data["edits"]
    result(dict(n=N,seed=ROOT,design=int(data["calls"].sum()),feedback=int(scores["runs"].sum()),
              past=int(data["past_dominates"].sum()),possible=N*len(PEAK),wrong=int((data["past_dominates"]!=data["estimated_dominates"]).sum()),
              changed=int((abs(z[:,1]-z[:,2]).max((1,2))>1.e-10).sum()),
              changed_near=int((abs(z[:,2]-z[:,3]).max((1,2))>1.e-10).sum())))
def plan():
    verify_graph("jxfast",True)
    jobs={f"d{i}":Task("mx_kvbound.py",("d",i),files=WIN_FILES)for i in range(N)}
    for i in range(N):jobs["t"+str(i)]=Task("mx_kvbound.py",("t",i),(f"d{i}",))
    jobs["summary"]=Task("mx_kvbound.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":close(out)
    elif key=="d":design(int(sys.argv[2]),out)
    else:execute(int(sys.argv[2]),out)
