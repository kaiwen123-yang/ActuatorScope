"""Fresh independent parent check after training: unseen command signs, timing and gain."""
import json
from scipy.stats import t as student
from dx_shift import *
SOURCE=4015601
REPS=192
CHUNK=4

def lock(first,out):
    w=load_hard(dep("weights"))
    obs=[]
    for i in range(first,first+CHUNK):
        for domain in DOMAIN:
            h=shared_motion(SOURCE,i,domain)
            for f in LAWS:
                ctx=shift_context(SOURCE,i,f,domain,h)
                d=ctx[0]
                obs.append(hard_options(d,compile_geo(d),h[0],w))
        plant.robot.cache_clear()
    v=pack(obs)
    assert np.isfinite(v["z"]).all()
    save(out/"prior.npz",**v)
    result(dict(first=first,n=len(obs)))

def compare(first,out):
    frozen=dict(np.load(dep(f"l{first}")/"prior.npz"))
    rows=[]
    for i in range(first,first+CHUNK):
        for domain in DOMAIN:
            h=shared_motion(SOURCE,i,domain)
            for f in LAWS:
                ctx=shift_context(SOURCE,i,f,domain,h)
                d=ctx[0]
                j=len(rows)
                preds=np.stack([simulate_estimate(d,z,int(m),True)for z,m in zip(frozen["z"][j],frozen["mode"][j])])
                target=true_responses(ctx)
                err=(preds-target)[:,None]
                score=np.stack([metrics(e)[:,0]for e in (err,err[:,:,1:]-err[:,:,:1])],1)
                assert np.isfinite(score).all()
                rows.append(score)
                plant.robot.cache_clear()
        print(i,len(rows),flush=True)
    score=np.stack(rows).reshape(CHUNK,len(DOMAIN),len(LAWS),len(POLICIES),2,3,len(VARS))
    save(out/"pred.npz",score=score)
    result(dict(parent=first,count=CHUNK,programs=LAWS))

def make(out):
    v=np.concatenate([np.load(dep(f"r{i}")/"pred.npz")["score"]for i in range(0,REPS,CHUNK)])
    assert v.shape==(REPS,len(DOMAIN),len(LAWS),len(POLICIES),2,3,len(VARS))
    data={k:v[:,:,:,i]for i,k in enumerate(POLICIES[:3])}
    for k in HARCH:
        id0=[j for j,a in enumerate(POLICIES)if a.startswith(k+"_")]
        assert len(id0)==3
        data[k]=v[:,:,:,id0].mean(3)
    rows=[];deltas=[]
    metrics0=((1,0),(1,1),(1,3),(0,0),(0,1),(0,4),(0,6),(0,7))
    sets=(("paired","hard"),("paired","hard_more"),("paired","telemetry"),("telemetry","hard"),
          ("privileged","paired"),("route","hard"),("hard_more","hard"))
    count=len(sets)*len(metrics0)*len(DOMAIN)*3
    for i,domain in enumerate(DOMAIN):
        def select(x,label):
            if label=="rate_play":return x[:,i,1:3].mean(1)
            return x[:,i,LAWS.index(label)]
        for label in LAWS+("rate_play",):
            for kind,x in data.items():
                r=select(x,label).mean(0)
                for m,q in enumerate(("absolute","effect")):
                    for j,w in enumerate(WINS):
                        rows.append(dict(reference=domain,driver=label,model=kind,n=REPS,metric=q,ms=50*w,
                                         **dict(zip(VARS,np.round(r[m,j],10)))))
            if label in ("memory","rate_play","reversal"):
                for a,b in sets:
                    for metric,k in metrics0:
                        e=select(data[a]-data[b],label)[:,metric,0,k]
                        w=student.ppf(1.-.025/count,REPS-1)*e.std(ddof=1)/np.sqrt(REPS)
                        deltas.append(dict(reference=domain,driver=label,model=a,base=b,n=REPS,
                            metric=("absolute","effect")[metric],output=VARS[k],diff=e.mean(),lo=e.mean()-w,
                            hi=e.mean()+w,better=int(np.sum(e<0))))
    assert len(deltas)==count
    export(out/"shift.csv",rows)
    export(out/"pairs.csv",deltas)
    result(dict(root=SOURCE,parents=REPS,references=DOMAIN,programs=LAWS,fits=POLICIES,
                contrasts=count,branches=6,first_tick=750,estimates=REPS*8*len(POLICIES)))

def plan():
    verify_graph("dxhardfit",True)
    jobs={"weights":Task("mx_dxshift.py",("weights",),files=SHIFTF)}
    for i in range(0,REPS,CHUNK):
        jobs[f"l{i}"]=Task("mx_dxshift.py",("lock",i),("weights",))
        jobs[f"r{i}"]=Task("mx_dxshift.py",("eval",i),(f"l{i}",))
    jobs["summary"]=Task("mx_dxshift.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="weights":export_hard(out)
    elif k=="lock":lock(int(sys.argv[2]),out)
    elif k=="eval":compare(int(sys.argv[2]),out)
    else:make(out)
