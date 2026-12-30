"""Locked quarter feedback. No new coefficients are chosen on these systems or the original actor."""
from mx_ofwitness import *
from mx_flow import verify
QFILES=PREFIX+("mx_ofwitness.py",DIR/"ofwitness/summary/done.json")
NEXT=(4060051,4060052)
ARMS=("stay","nr_smooth","full","no_feedback","quarter","screen","fallback")
def check(ctx,pref,mv,fb):
    ok=True;worst=np.inf
    for q in ctx:
        pred=extend(replay(q["estimate"],mv,fb)["y"],pref)
        baseline=extend(q["output"],pref)
        ok=ok and qualifies(pred,baseline)
        worst=min(worst,float(baseline[1]-pred[1]))
    return float(worst)if ok else 0.
def design_new(seed,i,out):
    s=sw_sample(seed,i);m=load_control(["fuse"]);w=weigh()
    geo,qr=scene(s,m,w[0][0],seed,i);plans=[]
    for j in range(3):
        pkt,_,h,at,cmd=origin(s,m,w[j][0],seed,i)
        pref=pkt[1];ws=worlds(pkt,m)
        idx=(0,3,6,h*3+1,h*3+2)
        b=slopes(derivatives([ws[k]for k in idx]))
        scale=motion_scales(dict(y=b[0]["output"]))[:6];proj=basis(geo,qr,scale)
        nr0,a=evaluate_ray(b,pref,solve_grid(b,pref,"smooth"))
        mv=[np.zeros((44,6)),nr0];fb=[np.zeros(2),np.zeros(2)];gain=[0.,a]
        for key in ("full","no_feedback"):
            ray=direction(b,pref,proj,scale,key,3.,1.,1.65)
            v,f,g,_=search(b,pref,ray)
            mv.append(v);fb.append(f);gain.append(g)
        mix_gain=.25*fb[2]
        accepted=check(b,pref,mv[3],mix_gain)
        mv.append(mv[3]);fb.append(mix_gain);gain.append(accepted)
        plans.append(dict(moves=np.stack(mv),feedback=np.stack(fb),cmd=cmd,hyp=h,
             gain=np.array(gain),picks=np.array([4 if accepted else 0,4 if accepted else 1])))
    save(out/"plans.npz",**pack(plans));result(dict(root=seed,parent=i))
def evaluate(r,i,out):
    d=dict(np.load(dep("d"+cid(r,i))/"plans.npz"));m=load_control(["fuse"]);w=weigh();s=sw_sample(r,i)
    table=[];gaps=[];calls=0
    for j in range(3):
        checks=[]
        for rep in (0,1):
            for sub in (2,4):
                cache={};row=[]
                for k,(mv,fb)in enumerate(zip(d["moves"][j],d["feedback"][j])):
                    key=mv.tobytes()+fb.tobytes()
                    if key not in cache:
                        z=execute(s,m,w[j][0],r,i,mv,fb,rep,sub);calls+=1
                        if not k:
                            base=z
                            if sub==2:np.testing.assert_array_equal(z["cmd"][:25],d["cmd"][j])
                        _,e=paired(base,z);gaps.append(e);cache[key]=z["scores"]
                    row.append(cache[key])
                checks.append(np.stack(row)[np.r_[np.arange(5),d["picks"][j]]])
        table.append(checks)
    save(out/"y.npz",y=np.stack(table),gain=d["gain"],feedback=d["feedback"])
    result(dict(root=r,i=i,calls=calls,gap=np.max(gaps,axis=0).tolist()))
def witness(rep,out):
    r,i=ACTOR;d=dict(np.load(verify(DIR/"ofmenu"/cid(r,i))/"legal.npz"));s=sw_sample(r,i)
    w=weigh();m=load_control(["fuse"]);rows=[]
    for j in range(3):
        pool=mix(d,j);sims=[]
        for sub in (2,4):
            values=[]
            for k in (0,1,2,3,10):
                z=execute(s,m,w[j][0],r,i,*pool[k],rep,sub)
                if not k:base=z
                paired(base,z);values.append(z["scores"])
            sims.append(values)
        rows.append(sims)
    save(out/"trial.npz",y=np.array(rows));result(dict(rep=rep))
def collect_quarter(out):
    calls=0;rows=[];witness=[];gaps=[]
    def score(y,names,tag):
        b=y[...,:1,:];q=y-b
        f=joint_contact(y[...,:40],b[...,:40])
        for j,key in enumerate(names):
            ok=f["joint"][...,j].all((1,2));gain=-q[...,j,1].max((1,2))
            big=(gain>.01)&ok
            rows.append(dict(group=tag,arm=key,n=len(y),conditions=y.shape[1]*y.shape[2],
                       task=int(f["task"][...,j].all((1,2)).sum()),joint=int(ok.sum()),large=int(big.sum()),
                       over5=int(f["over5"][...,j].any((1,2)).sum()),slide=int((gain>.01).sum()),
                       mean=-q[...,j,1].mean(),minimum=gain.min(),best=gain.max(),
                       j4=int((q[...,j,25]>DRY).any((1,2)).sum()),j1=int((q[...,j,28]>DRY).any((1,2)).sum())))
            if tag!="case48":
                for i in np.flatnonzero(ok):
                    witness.append(dict(root=tag,parent=i,arm=key,min_gain=gain[i],large=int(big[i])))
    seen=np.stack([np.load(dep("r"+str(k))/"trial.npz")["y"]for k in range(34,66)])
    score(seen,ARMS[:5],"case48")
    meta={}
    for root in NEXT:
        data=[]
        for i in range(72):
            p=dep("e"+cid(root,i));r=json.loads((p/"result.json").read_text())
            calls+=r["calls"];gaps.append(r["gap"])
            data.append(dict(np.load(p/"y.npz")))
        d=pack(data);y=d["y"];score(y,ARMS,root)
        active=(abs(d["feedback"][:,:,4]).max(-1)>1.e-12)
        meta[str(root)]=dict(nonzero=int(active.sum()),screened=int((d["gain"][:,:,4]>0.).sum()),
                       screened_all=int((d["gain"][:,:,4]>0.).all(1).sum()),total=216)
    export(out/"rates.csv",rows)
    if witness:export(out/"witness.csv",witness)
    result(dict(groups=meta,case48=dict(first=34,last=65,runs=int(np.prod(seen.shape[:-1]))),
           calls=calls,gap=np.max(gaps,0).tolist(),ratio=.25,witnesses=len(witness)))
def plan():
    verify_graph("ofwitness",True)
    jobs={"r"+str(k):Task("mx_ofquarter.py",("case",k),files=QFILES)for k in range(34,66)}
    for i in range(72):
        for r in NEXT:
            j=cid(r,i)
            jobs["d"+j]=Task("mx_ofquarter.py",("plan",r,i),files=QFILES)
            jobs["e"+j]=Task("mx_ofquarter.py",("eval",r,i),("d"+j,))
    jobs["summary"]=Task("mx_ofquarter.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":collect_quarter(out)
    elif key=="case":witness(int(sys.argv[2]),out)
    elif key=="plan":design_new(int(sys.argv[2]),int(sys.argv[3]),out)
    else:evaluate(int(sys.argv[2]),int(sys.argv[3]),out)
