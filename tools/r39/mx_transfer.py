"""New development parents. Separate observation, planning, lock and post-command recovery.

Controller gets an official 50ms command grid. The evaluation does not claim a 50ms solve.
"""
from mx_inverse import *
from mx_longid import solve
from mx_feedback import action_roll
from mx_flow import write,digest
from time import perf_counter

ROOT_X=3995101
N_X=96
B_X=4
REGIMES=("exact","noise","catalog","novel")
MODEL_NAMES=("ten","recent","full","warm","library","consensus")
TAGS=("command","recovery")
SPAN=550
U0=np.zeros((4,6))
XFILES=SOURCES+("mx_space.py","mx_counts.py","mx_inverse.py","mx_longid.py",DIR/"encoder/summary/done.json")

def create(q,theta,mode,sub):
    if mode in ("exact","noise","catalog"):return apparatus(q,theta,mode=="catalog",sub)
    assert mode=="novel"
    z=apparatus(q,theta,False,sub)
    z.delay=plant.DELAY_MS+np.array([2,1,0,2,0,1])
    z.old=np.tile(q,(int(max(z.delay)),1))
    z.args[0][6]*=np.array([.94,1.04,.93,1.05,.93,1.03])
    z.args[0][7]*=.92
    return z

def prefix_x(seed,i,regime,phase):
    # Executed command register and sensor timestamps. The parameter solver never receives regime.
    q,theta=instrument(seed,i)
    sim=create(q,theta,regime,2)
    target=schedule("brake",q,np.zeros((2,6)),0.,400,sign=(-1.)**i)
    h=controller(target,"bank")
    cut=PHASES[phase]
    rng=np.random.default_rng([seed,i,412])
    eta=rng.normal(size=(48,12))*CHANNEL
    if regime=="exact":eta*=0.
    eta[0]=0.
    tape=[];commands=[]
    for t in range(0,cut,50):
        y=np.r_[sim.x[12:18],sim.x[24:30]]+eta[t//50]
        u,_,_=h.act(t,y[:6],y[6:],None)
        sim.step(u,ENV)
        commands.append(u);tape.append(y)
    y=np.r_[sim.x[12:18],sim.x[24:30]]+eta[cut//50]
    tape.append(y)
    # First command cannot be modified. At the subsequent issue the low-level law sees its own q.
    fixed,_,_=h.act(cut,y[:6],y[6:],None)
    sim.step(fixed,ENV)
    commands.append(fixed)
    base=[]
    lin=cut+50
    for t in range(lin,lin+SPAN,50):
        cmd,_,_=h.act(t,y[:6],y[6:],None)
        base.append(cmd)
    data=dict(q0=q,u=np.stack(commands),obs=np.stack(tape)[1:],base=np.stack(base),
              ref=target.ref[lin:lin+SPAN:50],xyz=target.target[lin:lin+SPAN,:3])
    return data,sim.state(),eta[lin//50:lin//50+SPAN//50,:6],theta

def infer_measured(q,u,y,z0,which,shift,steps):
    # Compute derivatives along the full issued tape. Only selected observation residuals enter the fit.
    def model(z):
        return replay(q,z,u,shift)
    z=z0.copy()
    for _ in range(steps):
        f0=model(z)
        jj=np.stack([(model(z+h)-f0)*1.e4 for h in np.eye(13)*1.e-4],-1)
        z=project(y[which],f0[which],jj[which],len(y[which]),theta=z)["z"]
    error=np.mean(((model(z)[which]-y[which])/SENSE)**2)
    return z,error

def observe_block(start,n,out,seed=ROOT_X):
    arrays={};truth={};params=[]
    for i in range(start,start+n):
        for ph in range(2):
            for cond in REGIMES:
                data,snap,noise,theta=prefix_x(seed,i,cond,ph)
                arrays[f"{i}_{ph}_{cond}"]=data
                truth[f"{i}_{ph}_{cond}"]=dict(state=snap[0],queue=snap[1],noise=noise,theta=theta)
                y=data["obs"];u=data["u"][:-1];q=data["q0"]
                assert len(y)==len(u)==PHASES[ph]//50
                ref,J=library(q,u[:10]);init=project(y[:10],ref,J)
                meta=dict(q0=q,y=y[:10],u=u[:10]-q,raw=y[:10]-ref,**init)
                params.append(meta)
        plant.robot.cache_clear()
    for label,d in (("inputs",arrays),("ground",truth)):
        save(out/(label+".npz"),**{f"{k}_{field}":value for k,vals in d.items()for field,value in vals.items()})
    save(out/"encoder.npz",**{k:np.stack([m[k] for m in params]) for k in params[0]})
    result(dict(n=n,contexts=len(params)))

def read_case(file,i,ph,regime):
    key=f"{i}_{ph}_{regime}_"
    return {k[len(key):]:file[k]for k in file.files if k.startswith(key)}

def latent(keys,out):
    setup(39101)
    blocks=[]
    for k in keys:
        with np.load(dep(k)/"encoder.npz")as z:blocks.append(dict(z))
    values={k:np.concatenate([d[k]for d in blocks])[:,None]for k in blocks[0]}
    learned=nn_infer(values,lambda k,s:verify(DIR/"encoder"/f"{k}_{s}"))
    save(out/"init.npz",response=learned["response"][:,0])
    result(dict(n=len(values["y"])))

def issue(trial,obj,snap,correction,noise=None,length=4):
    obj.restore(snap)
    prev=trial["u"][-1]
    q0=trial["q0"]
    traces=[]
    for j in range(length):
        q=obj.x[12:18]
        if noise is not None:q=q+noise[j]
        cmd=trial["base"][j]+.18*(trial["ref"][j]-q)
        if j<4:cmd+=correction[j]
        prev,_=clip_command(cmd,prev,q0)
        traces.append(obj.step(prev,ENV))
    def score(trace):
        return np.r_[1000*rms(np.linalg.norm(trace[:,44:47]-trial["xyz"][:len(trace)],axis=1)),
              rms(trace[:,24:30],0),rms(trace[:,32:38],0),trace[:,59:71].max(0)]
    return np.stack([score(np.concatenate(traces[:4])),score(np.concatenate(traces))])

def world(data,z,shift):
    model,_=replay(data["q0"],z,data["u"],shift,True)
    return model,model.state()

def optimize(data,memo):
    sim,snap=memo
    fun=lambda v:issue(data,sim,snap,v.reshape(4,6))[0]
    ref=fun(U0)
    slope=np.array([(fun(x)-fun(-x))/(2*GAP)for x in np.eye(24)*GAP]).T
    change=U0.copy();best=ref.copy();n=49
    for vector,_,_ in directions(slope):
        for step in DELTAS:
            u=vector*step
            z=fun(u);n+=1
            if np.max(z[1:]-ref[1:])<=1.e-7 and z[0]<ref[0]-1.e-7 and z[0]<best[0]:
                best=z
                change=u.reshape(4,6)
    return change,n

def choose_one(data,warm):
    q=data["q0"];u=data["u"][:-1]; y=data["obs"]
    before=perf_counter()
    ten=infer_measured(q,u,y,ZERO13,slice(0,10),False,3)
    recent=infer_measured(q,u,y,ZERO13,slice(-10,None),False,3)
    full=infer_measured(q,u,y,ZERO13,slice(None),False,3)
    neural=infer_measured(q,u,y,warm,slice(None),False,2)
    alt=infer_measured(q,u,y,ZERO13,slice(None),True,3)
    catalog=bool(alt[1]<full[1])
    setups=[ten,recent,full,neural,alt]
    worlds=[world(data,z,i==4) for i,(z,_) in enumerate(setups)]
    start=perf_counter()
    choices=[];calls=0
    for m in worlds:
        v,count=optimize(data,m)
        choices.append(v);calls+=count
    idx=4 if catalog else 2
    # Keep best-fitting mechanism plus recent and warm alternatives when their observed error is comparable.
    chosen=[idx]
    for k in (1,2,3,4):
        if k not in chosen and setups[k][1]<=2.*setups[idx][1]+.02:chosen.append(k)
    bank=[U0]+[choices[idx]*s for s in (1.,.5,.25,.125) if np.max(abs(choices[idx]))>0]
    # Check BOTH the decision window and return to common feedback. No true future noise.
    score=[]
    for k in chosen:
        obj,snap=worlds[k]
        for sub in (2,4):
            obj.sub=sub
            score.append(np.array([issue(data,obj,snap,c,length=11)for c in bank]))
            calls+=len(bank)
        obj.sub=2
    price=np.array(score)
    good=(price[:,:,:,1:]<=price[:,:1,:,1:]+1.e-7).all((0,2,3))
    delta=(price[:,:1,:,0]-price[:,:,:,0]).min((0,2))
    picked=np.argmax(np.where(good,delta,0.))
    candidates=np.stack([*choices[:4],choices[idx],bank[picked]])
    return dict(u=candidates,k=catalog,count=len(chosen),calls=calls,
                parameters=np.stack([p[0]for p in setups]),residuals=np.array([p[1] for p in setups]),
                tfit=start-before,tplan=perf_counter()-start)

def solve_block(start,n,prefix,net,out):
    # The numerical solver only receives the legal arrays, not the stored condition key.
    z=np.load(net/"init.npz")["response"]
    ans=[]
    with np.load(prefix/"inputs.npz")as b:
        for i in range(start,start+n):
            for ph in range(2):
                for j,regime in enumerate(REGIMES):
                    d=read_case(b,i,ph,regime)
                    ans.append(choose_one(d,z[(i*2+ph)*4+j]))
                    plant.robot.cache_clear()
            print(i,len(ans),flush=True)
    save(out/"lock.npz",**{k:np.stack([v[k]for v in ans])for k in ans[0]})
    result(dict(rows=len(ans),calls=int(sum(v["calls"]for v in ans))))

def execute_block(start,n,prefix,lock,out):
    v=np.load(lock/"lock.npz")
    rows=[]
    with np.load(prefix/"inputs.npz")as b,np.load(prefix/"ground.npz")as a:
        for i in range(start,start+n):
            for ph in range(2):
                for j,mode in enumerate(REGIMES):
                    ix=((i-start)*2+ph)*4+j
                    d=read_case(b,i,ph,mode);true=read_case(a,i,ph,mode)
                    mem=(true["state"],true["queue"])
                    objects=[create(d["q0"],true["theta"],mode,sub) for sub in (2,4)]
                    base=np.array([issue(d,obj,mem,U0,true["noise"],11)for obj in objects])
                    for k,m in enumerate(MODEL_NAMES):
                        u=v["u"][ix,k]
                        y=np.array([issue(d,obj,mem,u,true["noise"],11)for obj in objects])
                        for t,scope in enumerate(TAGS):
                            gain=base[:,t,0]-y[:,t,0]
                            charge=y[:,t,1:]-base[:,t,1:]
                            rows.append(dict(parent=i,phase=ph,mode=mode,method=m,scope=scope,
                                base=base[0,t,0],gain=gain[0],fine_gain=gain[1],change=int(np.any(u)),
                                bad=int((charge>1.e-7).any()),above5=int((charge>.05*base[:,t,1:]+1.e-7).any()),
                                worse=int((gain< -1.e-7).any()),win=int((gain>1.e-7).all() and (charge<=1.e-7).all()),
                                picked=int(v["k"][ix]),members=v["count"][ix],tfit=v["tfit"][ix],tplan=v["tplan"][ix]))
            plant.robot.cache_clear()
    export(out/"transfer_rows.csv",rows)
    result(dict(n=n,legs=len(rows)))

def plan():
    verify_graph("encoder",True)
    files=XFILES+("mx_longid.py","mx_paircheck.py")
    n=N_X;b=B_X
    jobs={f"p{i}":Task("mx_transfer.py",("prefix",i),files=files)for i in range(0,n,b)}
    jobs["nn"]=Task("mx_transfer.py",("neural",),tuple(jobs),gpu=3000)
    for i in range(0,n,b):jobs[f"lock{i}"]=Task("mx_transfer.py",("lock",i),(f"p{i}","nn"))
    locked=tuple(k for k in jobs if k.startswith("lock"))
    for i in range(0,n,b):jobs[f"play{i}"]=Task("mx_transfer.py",("play",i),(f"p{i}",*locked))
    jobs["summary"]=Task("mx_transfer_score.py",(),tuple(jobs))
    return jobs

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    cmd=sys.argv[1]; i=int(sys.argv[2])if len(sys.argv)>2 else None
    if cmd=="prefix":observe_block(i,B_X,out)
    elif cmd=="neural":latent([f"p{i}"for i in range(0,N_X,B_X)],out)
    elif cmd=="lock":solve_block(i,B_X,dep(f"p{i}"),dep("nn"),out)
    elif cmd=="play":execute_block(i,B_X,dep(f"p{i}"),dep(f"lock{i}"),out)
    else:raise ValueError(cmd)
