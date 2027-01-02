"""Four-task feedback in fresh unseen actuator families. Each observer operates on its own evolving commands."""
from tx_feedback import NAMES,TASKS,plant,rollout,init,np
from mx_trgrade import F,DIR,TOP,Task,dep,result,export,Path,os,sys,json
from tm_program import masks
from tc_score import paired,holm
from scipy.stats import binomtest
ROOTS=(4930031,4930032)
POP=tuple((r,i)for r in ROOTS for i in range(96))
SPEC=((0,0),(1,0),(0,1),(1,1))
GROUP=6
FILES=F+("tx_feedback.py","mx_txdrive.py","mx_trgrade.py","tm_program.py","tc_score.py","mx_toshift.py",
         "mx_yadirect.py",DIR/"trgrade/summary/done.json",TOP/"experiments/r39/tx_design.md")
def tag(r,i):return "f%d_%d"%(r,i)
def experiment(r,i,split="dev",size=GROUP):
    nets=init()
    cases=[(r,k,h,w)for k in range(i,i+size) for h,w in SPEC]
    data=[];error=[];gap=0.
    for j,task in enumerate(TASKS):
        Y=[];E=[]
        for key in NAMES:
            y,err,z=rollout(cases,j,key,nets.get(key),split,check=i==0)
            gap=max(gap,z)
            Y.append(y);E.append(err)
        data.append(np.stack(Y,1));error.append(np.stack(E,1))
    v=np.stack(data,1).reshape(size,len(SPEC),4,len(NAMES),57)
    e=np.stack(error,1).reshape(size,len(SPEC),4,len(NAMES),3)
    assert np.isfinite(v).all() and np.isfinite(e).all()and min(v[...,0].ravel())>=0.
    plant.robot.cache_clear()
    return v,e,dict(root=r,start=i,n=size,gap=gap,calls=size*len(SPEC)*4*len(NAMES))
def plan():
    d={tag(r,i):Task("mx_txdrive.py",(r,i),files=FILES) for r,i in POP[::GROUP]}
    d["summary"]=Task("mx_txdrive.py",("summary",),tuple(d))
    return d
def reduce(Y,E,pop=POP):
    scores=[];pairs=[];parents=[];primary=[];blocks=[]
    r,i=np.array(pop).T;ix=np.arange(len(pop))
    for j,task in enumerate(TASKS):
        for setting,z in (("all",slice(None)),("original",slice(0,2)),("shift",slice(2,4))):
            y=Y[:,z,j,:,:];err=E[:,z,j,:,:]
            f=masks(y,y[:,:,:1])
            change=y[:,:,:1]-y
            d={k:(a.any(1) if k in ("high","rejected") else a.all(1))for k,a in f.items()}
            d.update(whole=change[...,0].mean(1),window_gain=change[...,1].mean(1),absolute=y[...,1].mean(1),
                limits=(y[...,56]>0).any(1),ticks=y[...,56].mean(1))
            for k,m in enumerate(NAMES):
                row={q:(a[:,k].mean() if a.dtype!=bool else int(a[:,k].sum()))for q,a in d.items()}
                row["task_ok"]=row.pop("task")
                mae=err[:,:,k].mean((0,1))
                if m in ("observed","hold"):mae=[""]*3
                scores.append(dict(task=task,setting=setting,method=m,n=len(i),**row,force_MAE_N=mae[0],speed_mrad=mae[1],
                    shaft_mNm=mae[2],units="mm" if j<2 else "N"))
                if setting!="all":continue
                for h,(root,l) in enumerate(pop):
                    parents.append(dict(root=root,parent=l,task=task,method=m,window_gain=round(d["window_gain"][h,k],8),
                        whole=round(d["whole"][h,k],8),strict=int(d["strict"][h,k]),task_ok=int(d["task"][h,k]),
                        full=int(d["full"][h,k]),high=int(d["high"][h,k])))
                for col in range(2,30):
                    blocks.append(dict(task=task,method=m,column=col,
                        worse=int((change[:,:,k,col]<-1.e-7).any(1).sum())))
            for a,b in (("coupled","hold"),("coupled","direct"),("aux","coupled"),("junction","coupled"),
                        ("exact","coupled"),("observed","hold"),("direct","hold")):
                for key in ("window_gain","whole","high","full","task"):
                    delta=d[key][:,NAMES.index(a)].astype(float)-d[key][:,NAMES.index(b)]
                    q=paired(delta,ix,r,key in ("high","full","task"))
                    if key in ("window_gain","whole"):
                        n=q["higher"]+q["lower"]
                        q["p"]=binomtest(q["higher"],n).pvalue if n else 1.
                    rec=dict(task=task,setting=setting,left=a,right=b,metric=key,**q)
                    pairs.append(rec)
                    if key=="window_gain"and a=="coupled" and setting=="all":primary.append(rec)
    assert len(primary)==8;holm(primary)
    return dict(scores=scores,pairs=pairs,parents=parents,blocks=blocks)
def grade(out):
    y=[];e=[];c=[]
    for r,i in POP[::GROUP]:
        p=dep(tag(r,i))
        with np.load(p/"drive.npz")as f:y.append(f["Y"]);e.append(f["E"])
        c.append(json.loads((p/"result.json").read_text()))
    tables=reduce(np.concatenate(y),np.concatenate(e))
    for k,v in tables.items():export(out/(k+".csv"),v)
    result(dict(n=len(POP),calls=sum(v["calls"]for v in c),history_gap=max(v["gap"]for v in c)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        y,e,c=experiment(*map(int,sys.argv[1:]));np.savez(out/"drive.npz",Y=y,E=e);result(c)
