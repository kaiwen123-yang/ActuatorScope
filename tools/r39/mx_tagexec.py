from mx_tagplan import F,POP,NAMES,VERSIONS,SPEC,DIR,Task,tag,verify,dep,result,export,Path,np,json,os,sys
from tag_system import actual,plant
from tt_columns import statistics
from tc_score import paired
from tm_program import masks
TESTS=(("both","physical1"),("both","physical4"),("both","plain"),("both","all"),
       ("both","mass"),("both","gain"),("gain","physical1"),("mass","physical1"),
       ("both","uncross"),("both","tl4"),("again","both"),("mixture","both"),("known","both"))
KEYS=("initial_g","initial_gain_pp","update_g","update_gain_pp","v0_mrad_s","tau0_mNm","force0_N",
      "velocity_mrad_s","torque_mNm","force_N","past_peak")
def plan():
    f=F+(DIR/"tagplan/summary/done.json",)
    q={tag(r,i):Task("mx_tagexec.py",(r,i),files=f+(DIR/"tagplan"/tag(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_tagexec.py",("summary",),tuple(q));return q
def replay(r,i,v,group="dev",spec=SPEC):
    a=[];b=[];n=0;g=0.
    for j,(h,rep,den)in enumerate(spec):
        u,t,l,x=actual(r,i,h,den,rep,{k:q[j]for k,q in v.items()},group)
        a.append(u);b.append(t);n+=l;g=max(g,x)
    plant.robot.cache_clear()
    return dict(y=np.stack(a),accuracy=np.stack(b)),dict(root=r,parent=i,calls=n,gap=g)
def tables(y,b,pop=POP):
    assert y.shape==(len(pop),8,len(NAMES),56)and np.isfinite(b).all()
    q=statistics(y,NAMES,pop,TESTS,4)
    q["accuracy"]=[];q["differences"]=[];q["interactions"]=[]
    v=b.mean(1)
    m=masks(y,y[:,:,:1])
    for j,name in enumerate(VERSIONS):
        z=dict(zip(KEYS,v[:,j].mean(0)))
        z["past_peak"]=int(b[:,:,j,-1].any(1).sum())
        q["accuracy"].append(dict(method=name,n=len(pop),**z))
    roots=np.array(pop)[:,0];idx=np.arange(len(pop))
    for a,c in TESTS:
        err=v[:,VERSIONS.index(c)]-v[:,VERSIONS.index(a)]
        for j,k in enumerate(KEYS[:-1]):
            q["differences"].append(dict(left=a,right=c,metric=k,**paired(err[:,j],idx,roots,True)))
    columns=dict(full=m["full"][:,:,1:].all(1).astype(float),task=m["task"][:,:,1:].all(1).astype(float),
                  win_gain_mm=(y[:,:,:1,1]-y[:,:,1:,1]).mean(1),
                  **{k:-v[:,:,j]for j,k in enumerate(KEYS[:-1])})
    for k,h in columns.items():
        a,u,w,c=h[:,:4].T
        for label,z in (("mass",u-a),("gain",w-a),("both",c-a),("interaction",c-u-w+a)):
            q["interactions"].append(dict(metric=k,contrast=label,**paired(z,idx,roots,False)))
    return q
def grade(out):
    data=[];error=[];meta=[]
    for r,i in POP:
        p=dep(tag(r,i))
        with np.load(p/"real.npz")as f:data.append(f["y"]);error.append(f["accuracy"])
        meta.append(json.loads((p/"result.json").read_text()))
    for k,v in tables(np.stack(data),np.stack(error)).items():export(out/(k+".csv"),v)
    result(dict(n=len(meta),logical=len(POP)*8*len(NAMES),calls=sum(t["calls"]for t in meta),
               gap=max(t["gap"]for t in meta)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        r,i=map(int,sys.argv[1:])
        with np.load(verify(DIR/"tagplan"/tag(r,i))/"plans.npz")as f:v=dict(f)
        y,c=replay(r,i,v);np.savez(out/"real.npz",**y);result(c)
