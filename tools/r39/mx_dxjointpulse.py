"""Full 2x2x2 controlled simulation. Factorial contrast signs are on-minus-off.
A preparation act is charged like any other command and never removed from the score.
"""
from dx_jointpulse import *
ABC_SEED=4018851
ABC_N=96
ABC_STEP=2

def read_critics():
    critics={}
    for b in FROZEN_B:
        for c in C_LEVEL[1:]:
            p=verify(DIR/"dxcfit"/f"{b}_{c}_{C_SEEDS[0]}")
            critics[b,c]=dict(np.load(p/"head.npz"))
    return critics

def start_parent(seed,i):
    tr=trial(seed,i,C_DRIVER[i%4],C_MATERIALS[(i//4)%3])
    z,j=calibrate(tr)
    return tr,z,j

def pulse_check():
    worlds=load_cpu(verify(DIR/"dxduocpu/weights"))
    heads=read_critics();err=[];masks=[];early=[]
    for i in (0,13,26,39):
        seed=ABC_SEED-1
        tr,z,j=start_parent(seed,i)
        branch=apply_stage(tr,seed,i,"before")
        front=[]
        for policy in ("forced","muted"):
            s,h,data=abc_episode(tr,z,j,worlds,heads,(policy,"gate_features","paired",False),branch,2,True)
            front.append(data)
        np.testing.assert_array_equal(front[0][-1][:BEGIN_K+1],front[1][-1][:BEGIN_K+1])
        # Changing the low-level input of the muted packet must not touch the high-level update.
        w=World(tr,branch)
        agents=[ABC(permitted(tr),z,j,worlds,heads,("muted","gate_features","paired",False))for _ in range(2)]
        try:
            for k in range(UPDATE_K+1):
                y=w.sensed(k);sent=[]
                for h,a in enumerate(agents):
                    packet=y.copy()
                    if h and k==UPDATE_K:packet[6:]+=np.linspace(-.3,.3,6)
                    sent.append(a.apply(k,packet)[0])
                np.testing.assert_array_equal(*sent)
                w.advance(k,sent[0])
            np.testing.assert_array_equal(agents[0].core.h,agents[1].core.h)
            np.testing.assert_array_equal(agents[0].observer.filter.obs.x,agents[1].observer.filter.obs.x)
            masks.append(float(abs(agents[0].alpha.committed-agents[1].alpha.committed).max()))
        finally:w.reset_parameters()
        keep=apply_stage(tr,seed,i,"unchanged");later=apply_stage(tr,seed,i,"after")
        ctl=("directed","gate_features","paired",False)
        f,g,t=abc_episode(tr,z,j,worlds,heads,ctl,keep,2,True)
        s,h,p=abc_episode(tr,z,j,worlds,heads,ctl,later,2,True)
        np.testing.assert_array_equal(t[-1][:29],p[-1][:29])
        np.testing.assert_array_equal(g[:16],h[:16])
        early.append(float(abs(t[0][:1400]-p[0][:1400]).max()))
        v,rec=integrate_servo(tr,z,j,{},"static",BASE_GAINS,save_all=True)
        q,_,u=abc_episode(tr,z,j,worlds,heads,GRID_ABC[0],keep,2,True)
        err.append(float(abs(rec[-1]-u[-1]).max()))
        plant.robot.cache_clear()
    assert max(early)==max(err)==0.
    result(dict(parents=len(err),low_effect=masks,hidden_same=len(masks),max_static_gap=max(err),max_pre_event=max(early)))

def simulate(first,out):
    worlds=load_cpu(verify(DIR/"dxduocpu/weights"))
    heads=read_critics()
    examples=[];infos=[];count=0
    for i in range(first,first+ABC_STEP):
        tr,z,j=start_parent(ABC_SEED,i)
        for stage in STAGES:
            c=apply_stage(tr,ABC_SEED,i,stage)
            for sub in (2,4):
                cache={};values=[];more=[]
                for param in GRID_ABC:
                    p,b,rule,g=param
                    reuse=None
                    if p in ("directed","withdraw","cautious"):
                        # If the policy leaves the probe off, it is exactly the natural trajectory.
                        _,q=cache[GRID_ABC[0]]
                        if p!="cautious" and q[1]==0:reuse=("natural",b,rule,g)
                    if reuse is not None and reuse in cache:
                        item=cache[reuse]
                    else:
                        item=abc_episode(tr,z,j,worlds,heads,param,c,sub)
                        count+=1
                    cache[param]=item
                    values.append(item[0]);more.append(item[1])
                h=np.stack(more)
                np.testing.assert_allclose(h[:,1:16],np.broadcast_to(h[0,1:16],h[:,1:16].shape),atol=1.e-10,rtol=0.)
                examples.append(values);infos.append(h)
            print(i,stage,flush=True)
        plant.robot.cache_clear()
    shape=(ABC_STEP,len(STAGES),2,len(KEYS_ABC))
    Y=np.asarray(examples).reshape(*shape,40)
    H=np.asarray(infos).reshape(*shape,19)
    assert np.isfinite(Y).all()and np.isfinite(H).all()
    # A pulse cannot anticipate a change that first happens later.
    np.testing.assert_array_equal(H[:,0,:,:,:16],H[:,2,:,:,:16])
    save(out/"trials.npz",y=Y,h=H)
    result(dict(first=first,n=ABC_STEP,runs=count,logical=int(np.prod(shape))))

def clock_groups(a):
    for j,k in enumerate(STAGES):yield k,a[:,j:j+1]
    yield "all",a
def summarise_pulses(out):
    pieces=[dep(f"p{i}")for i in range(0,ABC_N,ABC_STEP)]
    rec=[dict(np.load(p/"trials.npz"))for p in pieces]
    y=np.concatenate([v["y"]for v in rec]);h=np.concatenate([v["h"]for v in rec])
    runs=sum(json.loads((p/"result.json").read_text())["runs"]for p in pieces)
    rows=[]
    for (stage,v),(_,info)in zip(clock_groups(y),clock_groups(h)):
        baseline=v[:,:,:,0]
        for j,(p,b,c,g)in enumerate(GRID_ABC):
            a=v[:,:,:,j];q=info[:,:,:,j]
            marks=joint_contact(a,baseline)
            meters={key:int(value.any(2).sum())if key in ("burden","over5")else int(value.all(2).sum())for key,value in marks.items()}
            rows.append(dict(stage=stage,preparation=p,model=b,selection=c,guard=int(g),n=len(a),
                   conditions=len(a)*a.shape[1],probe=int((q[...,0]!=0).all(2).sum()),
                   mismatch=int((q[:,:,0,0]!=q[:,:,1,0]).sum()),
                   disagreement=int((q[...,3]!=0).all(2).sum()),mean_changes=q[...,16].mean(),
                   estimate_at_update_N=abs(q[...,17]).mean(),**meters,
                   **dict(zip(NAMES_C,a.mean((0,1,2))[:16])),utility=preference(a).mean(),
                   worst_I=(a[...,28:34]-baseline[...,28:34]).max(),
                   worst_T=(a[...,34:40]-baseline[...,34:40]).max()))
    probes=[];pairs=[]
    for stage,v in clock_groups(y):
        def score(key):
            a=v[:,:,:,GRID_ABC.index(key)]
            return np.stack((a[...,0],a[...,1],a[...,3],a[...,4],a[...,7],preference(a)),axis=-1).mean((1,2))
        for guard in (False,True):
            choices=[q for q in GRID_MAIN if q[3]==guard]
            for name in ("A","B","C","AB","AC","BC","ABC"):
                d=0.
                for key in choices:
                    p,b,c,g=key
                    signs=dict(A=1 if p=="directed"else -1,B=1 if b=="gate_features"else -1,C=1 if c=="paired"else -1)
                    d+=score(key)*np.prod([signs[k]for k in name])/(2**(3-len(name)))
                pairs.append((dict(stage=stage,effect=name,guard=int(guard)),d))
        def canon(p,b="gate_features",c="paired"):return p,b,c,False
        for lhs,rhs in ((canon("forced"),canon("muted")),(canon("directed"),canon("withdraw")),
             (canon("forced"),canon("mirror")),(canon("directed"),canon("natural")),
             (canon("directed"),canon("cautious")),(canon("forced","physical"),canon("muted","physical")),
             (canon("natural"),canon("natural",c="delta")),(canon("directed"),canon("directed",c="delta")),
             (canon("natural","gate_linked"),canon("natural","gate_linked","direct")),
             (canon("natural","gate_linked"),canon("natural")),(canon("directed"),GRID_ABC[0])):
            pairs.append((dict(stage=stage,effect=convert_key(lhs)+"_vs_"+convert_key(rhs),guard=0),score(lhs)-score(rhs)))
    labels=("force_all_N","force_slide_N","xy_slide_mm","peak_N","estimated_slide_N","utility")
    ntests=len(labels)*len(pairs)
    for tag,arr in pairs:
        for j,name in enumerate(labels):
            d=arr[:,j]
            pad=student.ppf(1.-.025/ntests,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
            probes.append(dict(**tag,metric=name,n=len(d),delta=d.mean(),lo=d.mean()-pad,hi=d.mean()+pad,
                             lower=int(sum(d<0.))))
    export(out/"joint.csv",rows);export(out/"factorial.csv",probes)
    result(dict(seed=ABC_SEED,n=ABC_N,stages=STAGES,methods=GRID_ABC,world_seed=41101,critic_seed=C_SEEDS[0],
          independent_runs=runs,logical=int(np.prod(y.shape[:-1])),contrasts=ntests,
          parity=json.loads((dep("parity")/"result.json").read_text())))

def plan():
    for g in ("dxduocpu","dxcscore"):verify_graph(g,True)
    jobs={"parity":Task("mx_dxjointpulse.py",("parity",),files=ABCFILES)}
    for i in range(0,ABC_N,ABC_STEP):jobs[f"p{i}"]=Task("mx_dxjointpulse.py",(i,),("parity",))
    jobs["summary"]=Task("mx_dxjointpulse.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);op=sys.argv[1]
    if op=="parity":pulse_check()
    elif op=="summary":summarise_pulses(out)
    else:simulate(int(op),out)
