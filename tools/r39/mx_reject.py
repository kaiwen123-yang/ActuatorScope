"""Fresh-parent replay of MX15 under hidden drive mismatch and a pre-decision residual gate.

Prediction processes receive only the prefix ending before the first adjustable command.
This protocol uses prior development residuals to calibrate refusal, not the fresh suffix.
"""
from mx_horizon import *
import itertools,json
from mx_flow import write

VALID=3995301
N=96
BLOCK_R=4
FAMILIES=("supported","mild","novel")
VAR=("single","checked","screened")
FILES=XFILES+("mx_transfer.py","mx_longid.py","mx_return.py","mx_horizon.py","mx_transfer_score.py",
              DIR/"transfer/summary/done.json",DIR/"horizon/summary/done.json")

def threshold(out):
    sample=[]
    for i in range(0,N_X,B_X):
        p=verify(DIR/"transfer"/f"lock{i}")/"lock.npz"
        r=np.load(p)["residuals"].reshape(B_X,2,4,5)
        sample.append(r[:,:,1:3][:,:,:,[2,4]].min(-1))
    z=np.concatenate(sample)
    # Calibrate one threshold on independent development apparatus maxima.
    s=z.max((1,2));rank=int(np.ceil(.95*(N_X+1)))
    value=np.sort(s)[rank-1]
    assert rank<=len(s) and np.isfinite(value)
    result(dict(calibration=N_X,rank=rank,threshold=float(value)))

def setup_trial(i):
    q,theta=instrument(VALID,i)
    rng=np.random.default_rng([VALID,i,301])
    mode="noise" if rng.random()<.5 else "catalog"
    return q,theta,mode

def actual_arm(q,theta,regime,i,sub):
    _,_,m=setup_trial(i)
    if regime=="supported":return create(q,theta,m,sub)
    if regime=="novel":return create(q,theta,"novel",sub)
    assert regime=="mild"
    obj=create(q,theta,m,sub)
    rng=np.random.default_rng([VALID,i,501])
    obj.args[0][6]*=1+rng.uniform(-.045,.045,6)
    obj.args[0][7]*=1+rng.uniform(-.075,.075,6)
    return obj

def prefix_r(i,ph,mode):
    q,z,prog=setup_trial(i)
    sim=actual_arm(q,z,mode,i,2)
    target=schedule("brake",q,np.zeros((2,6)),0.,400,sign=(-1.)**i)
    h=controller(target,"bank")
    n=PHASES[ph]//50
    eta=np.random.default_rng([VALID,i,412]).normal(size=(48,12))*CHANNEL
    eta[0]=0.
    obs=[];issued=[]
    for j in range(n+1):
        y=np.r_[sim.x[12:18],sim.x[24:30]]+eta[j]
        u,_,_=h.act(j*50,y[:6],y[6:],None)
        sim.step(u,ENV)
        obs.append(y);issued.append(u)
    base=[]
    for j in range(n+1,48):
        base.append(h.act(j*50,y[:6],y[6:],None)[0])
    data=dict(q0=q,u=np.stack(issued),obs=np.stack(obs)[1:],ref=target.ref[(n+1)*50::50],
              base=np.array(base),xyz=target.target[(n+1)*50:,:3])
    return data,sim.state(),eta[n+1:,:6],prog

def observe_r(start,out):
    arrays={};data=[];hidden={}
    for i in range(start,start+BLOCK_R):
        for ph,j in itertools.product(range(2),range(3)):
            d,m,eta,which=prefix_r(i,ph,FAMILIES[j])
            ix=len(data)
            for k,x in d.items():arrays[f"v{ix}_{k}"]=x
            hidden[f"v{ix}_x"]=m[0];hidden[f"v{ix}_queue"]=m[1];hidden[f"v{ix}_noise"]=eta
            hidden[f"v{ix}_known"]=int(which=="catalog")
            ref,J=library(d["q0"],d["u"][:10]); y=d["obs"][:10]
            data.append(dict(q0=d["q0"],y=y,raw=y-ref,u=d["u"][:10]-d["q0"],**project(y,ref,J)))
        plant.robot.cache_clear()
    save(out/"allowed.npz",**arrays);save(out/"state.npz",**hidden)
    save(out/"encoder.npz",**{k:np.stack([r[k]for r in data])for k in data[0]})
    result(dict(contexts=len(data),parents=BLOCK_R))

def read_x(file,index):
    key=f"v{index}_"
    return {name[len(key):]:file[name]for name in file.files if name.startswith(key)}

def solve_r(start,out):
    c=json.loads((dep("threshold")/"result.json").read_text())["threshold"]
    loaded=np.load(dep("nn")/"init.npz")["response"]
    decisions=[]
    with np.load(dep(f"h{start}")/"allowed.npz")as f:
        for j in range(BLOCK_R*6):
            d=read_x(f,j)
            y=d["obs"];q=d["q0"];u=d["u"][:-1]
            begin=perf_counter()
            recent=infer_measured(q,u,y,ZERO13,slice(-10,None),False,3)
            full=infer_measured(q,u,y,ZERO13,slice(None),False,3)
            warm=infer_measured(q,u,y,loaded[start*6+j],slice(None),False,2)
            alt=infer_measured(q,u,y,ZERO13,slice(None),True,3)
            pred=bool(alt[1]<full[1]);s=alt[1] if pred else full[1]
            model=dict(k=pred,parameters=np.stack([v[0]for v in (recent,recent,full,warm,alt)]),
                        residuals=np.array([v[1]for v in (recent,recent,full,warm,alt)]))
            fit=perf_counter()
            # Original 550ms alternative is not a source of directions in the independent check.
            candidates,margin,count=plans(d,model,ZERO)
            # LONG uses one high-resolution mechanism. CONSENSUS checks substeps and supported models.
            selected=np.stack([candidates[2],candidates[4],candidates[4] if s<=c else ZERO])
            decisions.append(dict(selected=selected,margin=margin,calls=count,fit=fit-begin,
                 solve=perf_counter()-fit,residual=s,allow=s<=c,pick=pred))
            plant.robot.cache_clear()
            if j%6==5:print(start,j+1,flush=True)
    save(out/"actions.npz",**{k:np.stack([v[k]for v in decisions])for k in decisions[0]})
    result(dict(n=len(decisions),start=start,calls=sum(v["calls"]for v in decisions)))

def actual_r(start,out):
    folder=dep(f"h{start}")
    rows=[]
    with np.load(folder/"allowed.npz")as f,np.load(folder/"state.npz")as h,np.load(dep(f"choose{start}")/"actions.npz")as a:
        for j in range(BLOCK_R*6):
            i=start+j//6
            family=FAMILIES[j%3]
            d=read_x(f,j);z=read_x(h,j);q,truth,which=setup_trial(i)
            np.testing.assert_array_equal(q,d["q0"])
            sims=[actual_arm(q,truth,family,i,s)for s in (2,4)]
            def run(act):return np.stack([evaluate(d,sim,(z["x"],z["queue"]),act,z["noise"]) for sim in sims])
            y0=run(ZERO)
            for name,act in zip(VAR,a["selected"][j]):
                y=run(act) if np.any(act) else y0
                gain=y0[:,:,0]-y[:,:,0]
                added=(y[:,:,1:]>y0[:,:,1:]+1.e-7).any((0,2))
                win=(gain>1.e-7).all(0)&~added
                rows.append(dict(root=i,phase=(j//3)%2,family=family,model=name,
                     choice=int(a["pick"][j]),truth_code=int(z["known"]),err=a["residual"][j],
                     gate=int(a["allow"][j]),change=int(np.any(act)),cost=y0[0,-1,0],
                     gain200=gain[0,0],gain550=gain[0,1],gain_end=gain[0,2],bad=int(added.any()),
                     over5=int((y[:,:,1:]>1.05*y0[:,:,1:]+1.e-7).any()),
                     win200=int(win[0]),win550=int(win[:2].all()),win=int(win.all()),
                     worse=int((gain< -1.e-7).any()),tfit=a["fit"][j],tsolve=a["solve"][j]))
            plant.robot.cache_clear()
    export(out/"risk.csv",rows);result(dict(rows=len(rows)))

def totals(out):
    rows=[]
    for i in range(0,N,BLOCK_R):
        with (dep(f"test{i}")/"risk.csv").open()as f:rows.extend(list(csv.DictReader(f)))
    assert len(rows)==N*2*len(FAMILIES)*len(VAR)
    scores=[];paired=[]
    for family,m in itertools.product(FAMILIES,VAR):
        get=lambda name:sorted([v for v in rows if v["family"]==family and v["model"]==name],
                         key=lambda v:(int(v["root"]),int(v["phase"])))
        a=get(m);ref=get("checked")
        col=lambda r,k:np.array([float(q[k]) for q in r])
        load=lambda k:col(a,k)
        z=dict(family=family,method=m,n=len(a),program_match=int((load("choice")==load("truth_code")).sum())
             if family=="supported" else "",rmid=np.median(load("err")),rp95=np.percentile(load("err"),95))
        for key in ("gate","change","cost","gain200","gain550","gain_end","bad","over5","win200","win550","win","worse"):
            val=load(key);z[key]=val.mean()if key.startswith(("gain","cost"))else int(val.sum())
            if m!="checked" and key in ("bad","win","gain_end","worse"):
                diff=(val-col(ref,key)).reshape(N,2).mean(1)
                paired.append(dict(family=family,method=m,reference="checked",metric=key,n=N,
                     diff=diff.mean(),se=diff.std(ddof=1)/np.sqrt(N)))
        scores.append(z)
    for r in paired:
        h=student.ppf(1-.025/len(paired),N-1)*r["se"]
        r.update(low=r["diff"]-h,high=r["diff"]+h)
    tm=np.array([float(r["tfit"])+float(r["tsolve"]) for r in rows if r["model"]=="checked"])
    export(out/"screen.csv",scores);export(out/"screen_pairs.csv",paired)
    result(dict(n=N,root=VALID,rows=len(rows),threshold=json.loads((dep("threshold")/"result.json").read_text()),
        wall_quantile_s=np.percentile(tm,[0,50,95,100]).tolist(),cases_over_period=int((tm>.05).sum()),
        calls=sum(json.loads((dep(f"choose{i}")/"result.json").read_text())["calls"]for i in range(0,N,BLOCK_R))))

def plan():
    verify_graph("horizon",True)
    tasks={"threshold":Task("mx_reject.py",("threshold",),files=FILES)}
    start=range(0,N,BLOCK_R)
    for i in start:tasks[f"h{i}"]=Task("mx_reject.py",("record",i),("threshold",))
    inputs=tuple(k for k in tasks if k.startswith("h"))
    tasks["nn"]=Task("mx_reject.py",("neural",),inputs,gpu=3200)
    for i in start:tasks[f"choose{i}"]=Task("mx_reject.py",("fit",i),(f"h{i}","nn","threshold"))
    lock=tuple(k for k in tasks if k.startswith("choose"))
    for i in start:tasks[f"test{i}"]=Task("mx_reject.py",("truth",i),(f"h{i}",*lock))
    tasks["summary"]=Task("mx_reject.py",("score",),tuple(tasks))
    return tasks

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
    if mode=="threshold":threshold(out)
    elif mode=="record":observe_r(i,out)
    elif mode=="neural":latent([f"h{j}"for j in range(0,N,BLOCK_R)],out)
    elif mode=="fit":solve_r(i,out)
    elif mode=="truth":actual_r(i,out)
    else:totals(out)
