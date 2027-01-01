"""Shared run logic for paired continuous trajectory experiments. No score-based action selection."""
from mx_vcbase import F,POP,TOP,DIR,Task,dep,verify,result,tag,Path,np,os,json,sys,packseq
from vd_live import execute,bank,sw_sample,plant,CAP
from mx_vbfit import MODES,receipt,FF
from zk_io import episode
from zk_solve import wrap
from qx_stats import export
PRE=("combined","early","rolling","late","fixed")
EXTRA=("physical","gru","single","no_pose","one","tangent","pulse")
FILES=tuple(dict.fromkeys(F+FF+("vd_run.py","vd_world.py","vd_plan.py","vd_live.py","dx_contact_step.cpp","dx_rate.inc",
   "dx_horizon.py","dx_surrogate.py","dx_replan.py","dx_contactbelief.py","zk_io.py","dx_project.py","qx_stats.py",
   TOP/"experiments/r39/vd_protocol.md",DIR/"vbfit/summary/done.json",DIR/"vcref/summary/done.json",
   *(q for k in MODES for q in receipt(k)))))
def config(k):
    t={"late":(24,),"rolling":(24,32),"early":(1,24),"fixed":(24,32)}
    return dict(times=t.get(k,(1,24,32)),mode=k if k in ("physical","gru","single")else"paired",
        pose=k!="no_pose",rounds=0 if k=="tangent"else 1 if k=="one"else 2,pulse=2 if k=="pulse"else 0,fixed=k=="fixed")
def one(r,i,b,methods,views=3,reps=(0,1),dens=(2,4)):
    s=sw_sample(r,i);z=[];start=0.;cancel=0.;computed=0
    for h in range(views):
        for den in dens:
            stored={}
            for rep in reps:
                entries={};rows=[]
                for k in methods:
                    parent={"late":"rolling","early":"combined"}.get(k,k)
                    reuse=stored.get(parent,{})if parent==k else entries[parent]["cache"]
                    item=execute(s,r,i,b,h,rep,den,reuse=reuse,return_cache=True,**config(k))
                    entries[k]=item
                    if rep==0:stored[k]={t:v for t,v in item["cache"].items()if t<25}
                    decision=np.zeros((3,16));computed_count=0
                    for a in item["detail"]:
                        t=int(a[0]);slot=(1,24,32).index(t);decision[slot,:len(a)]=a
                        if t in reuse:decision[slot,2]=0.
                        else:computed_count+=int(a[1])
                    computed+=computed_count
                    first=np.flatnonzero((abs(item["z"])>1.e-11).any(1))
                    first_step=64 if not len(first)else int(first[0])
                    contact=np.flatnonzero(item["force"]>1.e-7)
                    rows.append(dict(y=item["y"],z=item["z"],wire=item["u"],q=item["q"],J=item["J"],
                        detail=decision,first=first_step,touch=int(contact[0])if len(contact)else 3200,
                        estimate=item["features"][:,53],truth=item["force"][::50]))
                for left,right,cut in (("combined","early",38),("rolling","late",38)):
                    if left not in entries:continue
                    x=entries[left];y=entries[right]
                    start=max(start,float(abs(x["u"][:cut]-y["u"][:cut]).max()))
                    cancel=max(cancel,float(abs(x["features"][:33]-y["features"][:33]).max()))
                z.append(packseq(rows))
    # reorder density and sensor axes to match the frozen YL convention
    d=packseq(z)
    for k,v in d.items():
        d[k]=v.reshape(views,len(dens),len(reps),*v.shape[1:]).swapaxes(1,2).reshape(views,-1,*v.shape[1:])
    plant.robot.cache_clear()
    assert all(np.isfinite(v).all()for v in d.values())and max(start,cancel)<1.e-9
    return d,dict(r=r,i=i,calls=int(np.prod(d["y"].shape[:-1])),computed=computed,wire=start,history=cancel)
def tasks(script,methods):
    q={tag(r,i):Task(script,(r,i),files=FILES)for r,i in POP}
    q["summary"]=Task(script,("summary",),tuple(q));return q
def entry(methods):
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(a),methods=methods,calls=sum(z["calls"]for z in a),virtual=sum(z["computed"]for z in a),
          wire=max(z["wire"]for z in a),history=max(z["history"]for z in a)))
    else:
        r,i=map(int,sys.argv[1:]);d,s=one(r,i,bank(),methods)
        np.savez(out/"live.npz",**d);result(s)
