"""The rendered noise is a nuisance intervention on the virtual sensor, not a new test draw."""
from mx_ycscene import (TOP,tag,Path,np,os,sys,json,DIR,verify,dep,Task,result,export,sw_sample,plant,packseq,load_all,
       REFS,batch)
from mx_yhseries import (FH,streams,build,loadnets,collect,record,setup,info,noise,sim,controls,draw_scenarios,detached,project)
from yc_solve import T,envs,backtrack,recheck
from yh_policy import direct
ROOTS=(4530031,4530032)
POP=tuple((r,i)for r in ROOTS for i in range(72))
METHODS=("coarse","expanded","averaged","shifted","small")
F=FH+("mx_yvplan.py","mx_yhseries.py","mx_ycscene.py","yh_policy.py","yc_solve.py","dx_hnoise.py","zk_forecast.py",
     "dx_activeqp.cpp","wa_solver.py","zu_core.py","wt_center.py",TOP/"experiments/r39/yv_sensors.md",
     DIR/"yhgrade/summary/done.json",DIR/"ylgrade/summary/done.json")
def clouds(v,x):
    previous=x["X"][:,43:49];u=x["joint_z"][:,43:49].astype(float)
    orig=[];moved=[];gap=0.;amp=[]
    for draws in draw_scenarios(39,seed=67901,count=8)[1:]:
        scenario=noise(v,draws)
        later=controls(sim(scenario,log=True))
        signed=later-previous
        gap=max(gap,float(abs(signed[0]).max()))
        target=project(v,u+signed)
        orig.append(info(scenario,x,False))
        moved.append(info(detached(v,target),x,False))
        amp.append(np.sqrt(np.mean(signed**2)))
    J=np.stack(moved);B=np.repeat(J.reshape(8,2,30,48).mean(1),2,0)
    assert abs(B.mean(0)-J.mean(0)).max()<1.e-7 and gap<1.e-8
    return dict(expanded=np.stack(orig),averaged=B,shifted=J),np.mean(amp),gap
def choose(v,x,geo):
    D,amp,e=clouds(v,x)
    states=envs(v,x);plans=[];note=[]
    for name in METHODS[:-1]:
        alt=x if name=="coarse"else dict(x,D=np.concatenate((x["D"],D[name])))
        a,p=direct(alt,geo,"coarse")
        path,extra=backtrack(states,x["past"],a);plans.append(path);note.append(np.r_[p,extra])
    q=plans[-1]*.36
    if q.any()and not recheck(states,x["past"],(T@q).reshape(39,6))[0]:q=plans[-1]
    alpha=np.stack(plans+[q]);assert abs(alpha@T.T).max()<=.00080001
    assert not (alpha@T.T)[:,:30].any()
    return dict(alpha=alpha,checks=np.stack(note),amp=amp,lead=e)
def generate(r,i,models,nets):
    d=batch(r,i,0,models);m,weights,n,*_=models
    s=sw_sample(r,i);b=streams(d,nets)
    rows=[]
    for j,w in enumerate(weights):
        x={k:t[j]for k,t in d.items()}
        a,h=collect(s,m,w[0],r,i,0)
        np.testing.assert_array_equal(x["cmd"],h["cmd"])
        v,c,p,geo,*_=record(a,h,n)
        x.update({k+"_"+f:q[j]for k,vals in b.items()for f,q in vals.items()if k in ("joint","event")})
        x["D"]=build(v,x,x["joint_z"][:,43:49].astype(float))["D"]
        rows.append(choose(v,x,geo))
    plant.robot.cache_clear();out=packseq(rows)
    ref=d["references"][:,[REFS.index("hold"),REFS.index("wa")]]
    M=np.einsum("htck,hak->hatc",b["joint"]["M"].astype(float),out["alpha"])
    assert not M[:,:,:6].any()
    out.update(raw=d["raw"],planned=M,cmd=d["cmd"],ref=ref)
    return out
def plan():
    q={tag(r,i):Task("mx_yvplan.py",(r,i),files=F)for r,i in POP}
    q["summary"]=Task("mx_yvplan.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=packseq([dict(np.load(dep(tag(r,i))/"locked.npz"))for r,i in POP])
        z=abs(a["alpha"]@T.T).max(-1)*1000.
        export(out/"commit.csv",[dict(method=k,n=z[:,:,j].size,average=z[:,:,j].mean(),max_mrad=z[:,:,j].max(),
          nonzero=int((z[:,:,j]>1.e-9).sum()))for j,k in enumerate(METHODS)])
        q=a["checks"];result(dict(n=len(POP),roots=ROOTS,profiles=len(POP)*3*16,
          qp=int(q[...,1].size),valid=int(q[...,1].sum()),max_metric=float(q[...,4].max()),previous=float(a["lead"].max()),
          signal_mrad=1000.*a["amp"].mean()))
    else:
        r,i=map(int,sys.argv[1:]);setup(67903)
        a=generate(r,i,load_all(),loadnets());np.savez(out/"locked.npz",**a)
        result(dict(r=r,i=i,lead=float(a["lead"].max())))
