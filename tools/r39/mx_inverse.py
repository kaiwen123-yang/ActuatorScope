"""Can a causal replay recover sensitivity directions? MX8 brake branches only.

Distinguish the observed history and mean parameter estimate from held-out object state.
No hardware or data fetching. Equal post-estimation planner across all candidates.
"""
from mx_drive import *
from mx_encoder import obs as encode_inputs,infer as nn_infer,setup
from mx_fork import scenario,context,inputs,SCHEDULE
from mx_flow import verify_graph,verify,result,dep
from mx_space import GAP,DELTAS,directions
from mx_descent import ROOT_D
import time

TYPES=("prior","single","direct","response","iter3","response1","full3")
COUNT=128
BLOCK=4
PHASES=SCHEDULE["brake"]
SOURCES=ID_FILES+tuple("mx_"+x+".py"for x in ("ident","drive","encoder","fork","space","descent",
          "train","roll","pack","linear","counts","feedback","test","margin","finetune","choice","belief","branches"))
def prefix(seed,i,phase,side):
    tr=scenario(seed,i,"brake",side)
    cut=PHASES[phase]
    obj,h,q,amp,u=context(tr,cut)
    plan=inputs("brake",h,cut,tr.target[cut:cut+201:50],tr.ref[cut:cut+200:50],tr.axis,q,amp,u)
    return dict(q0=tr.q0,y=np.c_[q[1:],amp[1:]],u=u,plan=plan,goal=tr.target[cut:cut+200,:3],
                mass=float(h.estimate)),obj

def generate(start,end,out):
    blocks=[];labels=[]
    for i in range(start,end):
        for phase in range(2):
            for side in range(2):
                data,obj=prefix(ROOT_D,i,phase,side)
                root=verify(DIR/"descent"/f"p{i//8*8}",False)
                with np.load(root/"legal.npz")as l:
                    for k,v in data["plan"].items():
                        np.testing.assert_array_equal(np.asarray(v).astype("f"),l[k][i%8,4+2*phase+side])
                # Only the registered reference entries are reused from MX8.
                q0=data["q0"];y=data["y"];u=data["u"]
                ref,J=library(q0,u[:10])
                first=project(y[:10],ref,J)
                info=dict(q0=q0,y=y[:10],u=u[:10]-q0,raw=y[:10]-ref,**first)
                blocks.append(info)
                fit=dict(prior=np.r_[np.clip((data["mass"]-.4)/.2,-1.,1.),np.zeros(12)],
                         single=first["z"],iter3=iterate(q0,u[:10],y[:10],first["z"]))
                ref,J=library(q0,u)
                warm=project(y,ref,J)["z"]
                fit["full3"]=iterate(q0,u,y,warm)
                # Keep explicit lengths, never pass a padded future command to replay.
                labels.append(dict(**fit,commands=np.pad(u,((0,32-len(u)),(0,0))),length=len(u),
                     goal_xyz=data["goal"],base=data["plan"]["base"].astype("f"),
                     ref=data["plan"]["ref"].astype("f"),slew=np.float32(data["plan"]["slew"]),
                     lo=data["plan"]["lower"].astype("f"),hi=data["plan"]["upper"].astype("f"),
                     bias=data["plan"]["bias"].astype("f")))
                plant.robot.cache_clear()
    a={k:np.stack([d[k]for d in blocks]) for k in blocks[0]}
    a.update({k:np.stack([d[k] for d in labels]) for k in labels[0]})
    save(out/"history.npz",**a)
    result(dict(n=end-start,rows=len(blocks),seed=ROOT_D))

def neural(keys,out):
    setup(39101)
    d={};rows=[]
    for k in keys:
        with np.load(dep(k)/"history.npz") as a:rows.append(dict(a))
    data={k:np.concatenate([x[k] for x in rows])[:,None] for k in rows[0]}
    # Repeated prefixes have the same exact ten-packet observations at early and late cuts.
    for k in ("z","raw","u","y","q0"):
        a=data[k].reshape(-1,2,2,*data[k].shape[1:])
        np.testing.assert_array_equal(a[:,0],a[:,1])
    learned=nn_infer(data,lambda k,s:verify(DIR/"encoder"/f"{k}_{s}"))
    save(out/"prior.npz",**{k:v[:,0] for k,v in learned.items()})
    result(dict(rows=len(data["z"]),heads=list(learned)))

def run_trial(sim,snap,d,delta):
    sim.restore(snap)
    q0=d["q0"];prev=d["bias"].astype(float)
    ys=[]
    for j in range(4):
        q=sim.x[12:18]-q0
        req=d["base"][j].astype(float)+.18*(d["ref"][j]-q)+delta[j]
        u=np.clip(req,np.maximum(prev-d["slew"],d["lo"]),np.minimum(prev+d["slew"],d["hi"]))
        z=sim.step(q0+u,ENV)
        prev=u
        ys.append(z)
    a=np.concatenate(ys)
    err=rms(np.linalg.norm(a[:,44:47]-d["goal_xyz"],axis=1))*1000.
    return np.r_[err,rms(a[:,24:30],0),rms(a[:,32:38],0),a[:,59:71].max(0)]

ENV=env_for(0,50)

def proposed(d,z):
    sim,_=replay(d["q0"],z,d["commands"][:d["length"]],keep=True)
    snap=sim.state()
    zero=np.zeros((4,6))
    fun=lambda x:run_trial(sim,snap,d,x.reshape(4,6))
    y0=fun(zero)
    der=np.array([(fun(v)-fun(-v))/(2.*GAP) for v in np.eye(24)*GAP]).T
    choices=[(zero,y0,0.)]
    for vec,_,_ in directions(der):
        for scale in DELTAS:
            u=(vec*scale).reshape(4,6)
            y=fun(u)
            choices.append((u,y,scale))
    def choose(tolerance):
        eligible=[(a,b,s) for a,b,s in choices if (b[1:]<=y0[1:]+tolerance).all() and b[0]<y0[0]-1.e-7]
        return min(eligible,default=choices[0],key=lambda y:y[1][0])
    opt=choose(1.e-7)
    return dict(command=opt[0],nominal=y0,estimated=opt[1],scale=opt[2],trials=len(choices)+48)

def choose(start,folder,neural_file,out):
    tape=np.load(folder/"history.npz")
    params=np.load(neural_file/"prior.npz")
    arr=[]
    for g in range(len(tape["q0"])):
        d={k:v[g]for k,v in tape.items()}
        a=start*4+g
        d["direct"]=params["direct"][a]
        d["response"]=params["response"][a]
        d["response1"]=iterate(d["q0"],d["commands"][:10],d["y"],d["response"],1)
        r=[]
        for method in TYPES:
            v=proposed(d,d[method])
            r.append(dict(**v,theta=d[method]))
        arr.append({k:np.stack([v[k] for v in r])for k in r[0]})
        plant.robot.cache_clear()
        print(start,g,flush=True)
    a={k:np.stack([v[k] for v in arr])for k in arr[0]}
    save(out/"plan.npz",**a)
    result(dict(start=start,solves=len(arr)*len(TYPES),evaluations=int(a["trials"].sum())))

def assess(start,n,folder,decision,out):
    with np.load(folder/"history.npz")as t:tape=dict(t)
    with np.load(decision/"plan.npz")as t:plan=dict(t)
    rows=[]
    for ix in range(start,start+n):
        root=verify(DIR/"descent"/f"s{ix//8*8}",False)
        saved=np.load(root/"legs.npz")["score"]
        for phase in (0,1):
            for side in (0,1):
                j=(ix-start)*4+2*phase+side
                d={k:a[j] for k,a in tape.items()}
                _,sim=prefix(ROOT_D,ix,phase,side)
                snap=sim.state()
                check=scenario(ROOT_D,ix,"brake",side).arm(4)
                refs=[]
                for sub,obj in enumerate((sim,check)):
                    base=run_trial(obj,snap,d,np.zeros((4,6)))
                    r=saved[sub,ix%8,4+2*phase+side,0]
                    np.testing.assert_allclose(base,np.r_[r[0],r[6:]],atol=1.e-9,rtol=1.e-9)
                    refs.append(base)
                for l,m in enumerate(TYPES):
                    u=plan["command"][j,l]
                    y0=plan["nominal"][j,l]
                    pred=plan["estimated"][j,l]
                    predgain=y0[0]-pred[0]
                    assert np.max(pred[1:]-y0[1:])<=1.e-7
                    vals=[]
                    for o,(obj,base) in enumerate(zip((sim,check),refs)):
                        y=run_trial(obj,snap,d,u) if np.any(u) else base.copy()
                        inc=max(y[1:]-base[1:])
                        gain=base[0]-y[0]
                        vals.append((gain,inc,int(gain>1.e-7 and inc<=1.e-7)))
                    rows.append(dict(parent=ix,phase=phase,side=side,method=m,change=int(np.any(u)),
                        baseline=refs[0][0],predicted=predgain,gain=vals[0][0],charge=vals[0][1],
                        good=vals[0][2],fine_gain=vals[1][0],fine_charge=vals[1][1],fine_good=vals[1][2],
                        both=vals[0][2]*vals[1][2],mass_g=abs((.4+.2*plan["theta"][j,l,0])-(.24,.56)[side])*1000,
                        init_err=abs(y0[0]-refs[0][0]),trials=plan["trials"][j,l]))
    export(out/"outcomes.csv",rows)
    result(dict(n=n,rows=len(rows)))

def aggregate(out):
    rows=[]
    for k in json.loads(os.environ["MX_DEPS"]):
        if k.startswith("score_"):
            with (dep(k)/"outcomes.csv").open()as f:rows+=list(csv.DictReader(f))
    assert len(rows)==COUNT*4*len(TYPES)
    stats=[]
    for method in TYPES:
        for phase in ("0","1","both"):
            selected=sorted([r for r in rows if r["method"]==method and phase in ("both",r["phase"])],
                  key=lambda r:(int(r["parent"]),r["phase"],r["side"]))
            c=lambda k:np.array([float(r[k])for r in selected])
            ok=(c("charge")<=1.e-7)&(c("fine_charge")<=1.e-7)
            gain=c("gain").reshape(COUNT,-1).mean(1)
            stats.append(dict(method=method,phase=phase,parents=COUNT,n=len(selected),
              changed=int(c("change").sum()),base=c("baseline").mean(),predicted=c("predicted").mean(),
              gain=gain.mean(),se=gain.std(ddof=1)/np.sqrt(COUNT),worse=int((c("gain")< -1.e-7).sum()),
              charge=int((c("charge")>1e-7).sum()),any_charge=int((~ok).sum()),
              good=int(c("good").sum()),fine=int(c("fine_good").sum()),both=int(c("both").sum()),
              eligible_gain=(ok*c("gain")).mean(),prediction_MAE=c("init_err").mean(),
              mass_MAE_g=c("mass_g").mean(),simulations=int(c("trials").sum())))
    for r in stats:
        band=r["se"]*student.ppf(1-.025/len(stats),df=COUNT-1)
        r.update(low=r["gain"]-band,high=r["gain"]+band)
    export(out/"inverse.csv",stats)
    result(dict(roots=COUNT,records=len(rows),methods=TYPES,legs=COUNT*4))

def plan():
    verify_graph("descent",True);verify_graph("encoder",True)
    files=SOURCES+("mx_space.py","mx_counts.py",DIR/"descent/summary/done.json",DIR/"encoder/summary/done.json")
    heads={f"h{i}":Task("mx_inverse.py",("prefix",i),files=files) for i in range(0,COUNT,BLOCK)}
    jobs=dict(heads)
    jobs["neural"]=Task("mx_inverse.py",("nn",),tuple(heads),gpu=3000)
    for i in range(0,COUNT,BLOCK):
        jobs[f"lock{i}"]=Task("mx_inverse.py",("choose",i),(f"h{i}","neural"))
    locks=tuple(k for k in jobs if k.startswith("lock"))
    for i in range(0,COUNT,BLOCK):
        jobs[f"score_{i}"]=Task("mx_inverse.py",("assess",i),(f"h{i}",*locks))
    jobs["summary"]=Task("mx_inverse.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    j=sys.argv[1]
    i=int(sys.argv[2]) if len(sys.argv)>2 else None
    if j=="prefix":generate(i,i+BLOCK,out)
    elif j=="nn":neural([f"h{k}"for k in range(0,COUNT,BLOCK)],out)
    elif j=="choose":choose(i,dep(f"h{i}"),dep("neural"),out)
    elif j=="assess":assess(i,BLOCK,dep(f"h{i}"),dep(f"lock{i}"),out)
    elif j=="summary":aggregate(out)
    else:raise ValueError(j)
