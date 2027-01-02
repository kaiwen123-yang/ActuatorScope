"""Freeze the test perturbations on new development parents. Four independent factors; no training."""
from tl_plant import (TASKS,CONTROL,NOISE,LENGTH,material,schedule,law,play,noise,pack,plant,np)
from mx_core import ramp
from mx_yadirect import bound
from mx_tlroll import FILES,Task,DIR,TOP,dep,verify,result,Path,os,sys,json,export
ROOTS=(4880031,4880032)
POP=tuple((r,i)for r in ROOTS for i in range(128))
VARIANTS=("base","law","timing","noise")
HELD=("other","smooth","update","online")
F=FILES+("mx_toshift.py","mx_tlroll.py","mx_yadirect.py",DIR/"tlgrade/summary/done.json",TOP/"experiments/r39/to_design.md")
def tag(r,i):return "r%d_i%d"%(r,i)
def moved(tr,r,i):
    rng=np.random.default_rng([r,i,885270])
    t=tr.task
    shift=int(rng.choice([-250,-150,150,250]))
    if t=="brake":
        sign=np.sign(tr.ref[:,0]-tr.q0[0])[1000]
        k=int(rng.choice([405,512,551]))
        return schedule(t,tr.q0,tr.delta,tr.mass,k,sign=sign),500+k
    if t=="lift":
        index=np.clip(np.arange(len(tr.e))-shift,0,len(tr.e)-1)
        for f in ("e","target","ref"):setattr(tr,f,getattr(tr,f)[index].copy())
        return tr,2000+shift
    if t=="pad":
        a=int(rng.integers(620,1450));b=int(rng.integers(2010,2961));u=np.arange(len(tr.e))
        w=tr.mass*9.81*ramp(u,a,450)
        if tr.case=="handover":w*=1-ramp(u,b,400)
        tr.e[:,1]=w
        return tr,a
    assert t=="pull"
    off=int(rng.integers(2290,3210));s=np.arange(len(tr.e)+1)
    travel=.008*ramp(s,300,500)+.018*ramp(s,1150,1000)
    if tr.case=="normal":travel*=1-ramp(s,off,450)
    else:tr.e[:,3:5]=tr.e[0,3:5].copy();tr.e[off:,3:5]=0.
    tr.e[:,12]=travel[:-1]
    tr.e[:,13]=np.diff(travel)*1000.
    return tr,off
def double(*args,**kwargs):return 2.*noise(*args,**kwargs)
noisy=bound(play,noise=double)
def create(r,i,j):
    task=TASKS[j];arms=[]
    for mode in VARIANTS:
        conditions=[]
        for h in range(2):
            tr,family,gain=material(r,i,task,h,"dev")
            event=(500+int(tr.case)if task=="brake"else {"pad":900,"lift":2000,"pull":2700}[task])
            if mode=="timing":tr,event=moved(tr,r,i)
            k=HELD[j]if mode=="law"else CONTROL[j]
            driver=noisy if mode=="noise"else play
            d=pack([driver(tr,family,gain,r,i,a,policy=law(tr,k,sensor=False,rate=.22 if mode=="law"else .35))
                    for a in (0.,-.0016)])
            d["event"]=np.array(event)
            conditions.append(d)
        v=pack(conditions)
        np.testing.assert_array_equal(v["x"][0,:,:3],v["x"][1,:,:3])
        np.testing.assert_array_equal(v["x"][:,0,:4,:32],v["x"][:,1,:4,:32])
        arms.append(v)
    # For the two unannounced disturbances all already issued and sensed inputs are unchanged before the event.
    out=pack(arms)
    if task in ("pad","pull"):
        stop=int(min(out["event"][0,0],out["event"][2,0])//50)
        for k in ("x","cmd"):
            np.testing.assert_array_equal(out[k][0,:,:,:stop],out[k][2,:,:,:stop])
    return {k:v.astype("f")for k,v in out.items()if k in ("x","physics","prior","y","event")}
def plan():
    q={tag(r,i):Task("mx_toshift.py",(r,i),files=F)for r,i in POP}
    q["summary"]=Task("mx_toshift.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        d=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        export(out/"start.csv",d)
        result(dict(n=len(POP),episodes=len(POP)*4*2*2*4,variants=VARIANTS))
    else:
        r,i=map(int,sys.argv[1:]);z={}
        for j,k in enumerate(TASKS):
            d=create(r,i,j)
            np.savez(out/(k+".npz"),**d);z[k]=int(d["event"][2,0])
        result(dict(root=r,parent=i,**z))
