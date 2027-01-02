from mx_tzcheck import (DIR,Task,dep,verify,export,result,np,Path,json,os,sys,seed,FILES,TESTS,NAMES,
       default_config,original_setup,old,bound,masks,bundle,paired,ramp)
from tc_score import holm
from scipy.stats import binomtest
ROOTS=(4950031,4950032)
POP=tuple((r,i)for r in ROOTS for i in range(96))
BLOCK=6
CASES=tuple((h,mode)for mode in range(3) for h in (0,1))
def config(r,i,j,h,shift,split):
    tr,p,g=default_config(r,i,j,h,bool(shift),split)
    if shift==2:
        # Add an unannounced, temporary early load that breaks the unloaded-window assumption.
        t=np.arange(len(tr.e))
        tr.e[:,1]+=1.5*(ramp(t,50,250)-ramp(t,650,250))
    return tr,p,g
roll=bound(old,setup=bound(original_setup,config=config))
def job(r,i):return "z%d_%d"%(r,i)
def plan():
    f=FILES+(DIR/"tzcheck/summary/done.json",)
    q={job(r,i):Task("mx_tzdrive.py",(r,i),files=f)for r,i in POP[::BLOCK]}
    q["summary"]=Task("mx_tzdrive.py",("summary",),tuple(q));return q
def measure(r,i,n=BLOCK,group="dev",names=NAMES):
    cases=[(r,j,h,mode) for j in range(i,i+n) for h,mode in CASES]
    scores=[];obs=[];gap=0.
    for k in names:
        y,x,g=roll(cases,2,k,bundle(k),group,check=i==0)
        gap=max(gap,g)
        scores.append(y);obs.append(x)
    return (np.stack(scores,1).reshape(n,6,len(names),57),np.stack(obs,1).reshape(n,6,len(names),3),
            dict(root=r,start=i,gap=gap,calls=len(names)*len(cases)))
def grade(out):
    obs=[];results=[];checks=[]
    for r,i in POP[::BLOCK]:
        p=dep(job(r,i))
        with np.load(p/"scores.npz")as f:obs.append(f["E"]);results.append(f["Y"])
        checks.append(json.loads((p/"result.json").read_text()))
    y=np.concatenate(results);e=np.concatenate(obs)
    assert np.isfinite(y).all()and np.isfinite(e).all()
    r,i=np.array(POP).T
    rows=[];pairs=[];primary=[];parents=[]
    for s,t in (("main",slice(0,4)),("original",slice(0,2)),("shift",slice(2,4)),("early",slice(4,6))):
        a=y[:,t];b=e[:,t].mean(1);m=masks(a,a[:,:,:1]);z=a.mean(1)
        d={k:(q.any(1)if k in ("high","rejected")else q.all(1))for k,q in m.items()}
        d.update(gain_N=z[:,:1,1]-z[...,1],whole_N=z[:,:1,0]-z[...,0],window_N=z[...,1],
                 force_N=b[...,0],speed_mrad=b[...,1],shaft_mNm=b[...,2],limits=(a[...,56]>0.).any(1))
        for j,k in enumerate(NAMES):
            row={}
            for field,h in d.items():
                v=h[:,j]
                row[field]=int(v.sum())if v.dtype==bool else v.mean()
                if j<2 and field in ("force_N","speed_mrad","shaft_mNm"):row[field]=""
            rows.append(dict(setting=s,method=k,n=len(POP),**row))
            if s=="main"and k in ("hold","mixed_physical","original_physical","mixed_direct","mixed_coupled","observed"):
                for l,(root,sub)in enumerate(POP):
                    parents.append(dict(root=root,parent=sub,method=k,gain_N=d["gain_N"][l,j],whole_N=d["whole_N"][l,j],
                         high=int(d["high"][l,j]),task=int(d["task"][l,j]),full=int(d["full"][l,j])))
        for l,h in TESTS:
            for k in ("gain_N","force_N","shaft_mNm","task","full","high"):
                if k in ("force_N","shaft_mNm") and ("hold"in (l,h)or "observed"in (l,h)):continue
                delta=d[k][:,NAMES.index(l)].astype(float)-d[k][:,NAMES.index(h)]
                if k in ("force_N","shaft_mNm","high"):delta=-delta
                row=dict(setting=s,left=l,right=h,metric=k,**paired(delta,np.arange(len(i)),r,True))
                pairs.append(row)
                if s=="main" and k=="gain_N" and(l,h)in TESTS[:4]:primary.append(row)
    assert len(primary)==4;holm(primary)
    export(out/"scores.csv",rows);export(out/"pairs.csv",pairs);export(out/"parents.csv",parents)
    result(dict(calls=sum(c["calls"]for c in checks),n=len(POP),max_gap=max(c["gap"]for c in checks)))
if __name__=="__main__":
    seed(94121);out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        y,e,c=measure(*map(int,sys.argv[1:]));np.savez(out/"scores.npz",Y=y,E=e);result(c)
