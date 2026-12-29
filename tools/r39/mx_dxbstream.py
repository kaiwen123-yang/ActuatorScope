"""Own-history controller test of the separated estimation and feedback readouts."""
from dx_bstream import *
BC_N=96
BC_STEP=2
BC_GROUP=("stable","external","drive","both")
BC_PAIRS=tuple(dict.fromkeys((*((j,0)for j in range(1,len(BS_C_ACT))),*((j,10)for j in range(11,21)),
         (10,1),(10,4),(10,7),(11,2),(11,5),(11,8),(12,3),(12,6),(12,9),(12,11),(12,13),
         (14,15),(17,16),(17,12),(18,12),(20,12),(19,11))))

def match_stream():
    models=load_live_bs();setup(41750)
    d=branches_b("fit0")
    ref=bh_data("fit",1)
    head={}
    for name,kind,_ in BS_C_ACT:
        if kind=="original":continue
        k="interaction"if kind=="high20"else kind
        if (name,k)not in head:
            reader=head_path(name,k,BS_SEED[0])
            with torch.no_grad():head[name,k]=reader(torch.from_numpy(ref["v_"+name][:1]))[0].numpy()
    # Compare the first parent and all eight of its cell histories to the independently evaluated arrays.
    # Single-probe inputs use no candidate forecast or future proposal.
    errors=[]
    local=ref["local"][0].astype(float)
    for option in BS_C_ACT:
        b,k,rule=option
        f=ref["f_"+b][0].astype(float)if b!="local"else local
        if k in ("interaction","state"):f=f+head[b,k]
        if k=="high20":f=due_bs(f,head[b,"interaction"].astype(float),.2)
        bias=slow_lp(f-local)
        if rule=="positive":bias=np.maximum(0.,bias)
        if rule=="deadband":bias=np.sign(bias)*np.maximum(0.,abs(bias)-.05)
        s=f if rule=="direct"else local+bias
        if rule=="exact":s=s+head[b,k]
        wanted=np.stack((f,s),-1)
        cases=[]
        for cell in range(8):
            op=ReadStream(option,models)
            run=[]
            for tick in range(LEN_D):
                frame={key:v[0,cell,tick]for key,v in d.items()}
                frame.update(act=np.zeros(34),forecast=np.zeros((4,16)))
                run.append(op.step(frame))
            cases.append(run)
        error=abs(np.asarray(cases)-wanted).max()
        assert error<1.e-4,(option,error)
        errors.append(float(error))
    result(dict(names=BS_C_LABELS,max_error=errors,outputs=len(errors)*8*LEN_D*2))

def execute_bs(start,out):
    mod=load_live_bs()
    values=[]
    for i in range(start,start+BC_STEP):
        src,mat,f,_,_=fa_setting(BS_C_SEED,i,"check")
        tr=trial(BS_C_SEED,i,src,mat,strength=f)
        z,j=calibrate(tr)
        for d,e in product((0,1),repeat=2):
            for sub in (2,4):
                for version in BS_C_ACT:
                    change=fa_conditions(tr,BS_C_SEED,i,"check",d,e)[0]
                    y=bs_trajectory(tr,z,j,change,version,mod,sub)
                    values.append(y)
            print(i,d,e,flush=True)
        plant.robot.cache_clear()
    data=np.stack(values).reshape(BC_STEP,4,2,len(BS_C_ACT),42)
    assert np.isfinite(data).all()
    save(out/"control.npz",y=data)
    result(dict(n=BC_STEP,first=start,episodes=len(values)))

def summarize_bs(out):
    array=np.concatenate([np.load(dep(f"p{i}")/"control.npz")["y"]for i in range(0,BC_N,BC_STEP)])
    rows=[];tests=[];pairs=[]
    for group,v in (("all",array),("new_drive",array[np.arange(BC_N)%4>=2]),
             *((k,array[:,i:i+1])for i,k in enumerate(BC_GROUP))):
        for j,k in enumerate(BS_C_LABELS):
            data=v[:,:,:,j]
            for b in (0,10,16):
                flags=joint_contact(data[...,:40],v[:,:,:,b,:40])
                cnt={h:int(t.any(2).sum())if h in ("burden","over5")else int(t.all(2).sum())for h,t in flags.items()}
                rows.append(dict(group=group,method=k,reference=BS_C_LABELS[b],n=len(v),conditions=int(np.prod(v.shape[:2])),
                          **cnt,**dict(zip(NAMES_C,data[...,:16].mean((0,1,2)))),
                          instant_slide_N=data[...,40].mean(),instant_all_N=data[...,41].mean(),
                          cost=preference(data[...,:40]).mean(),worst_peak_N=data[...,4].max()))
        if group not in ("all","both","new_drive"):continue
        for j,b in BC_PAIRS:
            v0=(v[:,:,:,j]-v[:,:,:,b]).mean((1,2))
            for col in (0,1,3,4,7,40):
                tests.append((dict(group=group,method=BS_C_LABELS[j],reference=BS_C_LABELS[b],
                     metric=NAMES_C[col]if col<40 else "instant_slide_N"),v0[:,col]))
    for meta,d in tests:
        r=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        pairs.append(dict(**meta,n=len(d),delta=d.mean(),lo=d.mean()-r,hi=d.mean()+r,lower=int((d<0).sum())))
    export(out/"outcomes.csv",rows);export(out/"pairs.csv",pairs)
    result(dict(seed=BS_C_SEED,n=BC_N,models=BS_C_LABELS,tests=len(tests),teacher=OCT_SEEDS[0],revision=BS_SEED[0],
        tests_input=json.loads((dep("parity")/"result.json").read_text()),trials=int(np.prod(array.shape[:-1]))))

def plan():
    verify_graph("dxheadscore",True)
    jobs={"parity":Task("mx_dxbstream.py",("parity",),files=BS_C_FILES)}
    for i in range(0,BC_N,BC_STEP):jobs[f"p{i}"]=Task("mx_dxbstream.py",(i,),("parity",))
    jobs["summary"]=Task("mx_dxbstream.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="parity":match_stream()
    elif k=="summary":summarize_bs(out)
    else:execute_bs(int(k),out)
