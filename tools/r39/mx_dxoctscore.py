"""Dev-only evaluation. Signals from independent physical histories are never exchanged at inference."""
from mx_dxoctfit import *
from dx_wavefit import W_FIT,wave_model
OE_FILES=OF_FILES+W_FIT+("mx_dxoctfit.py",DIR/"dxoctfit/summary/done.json",
                      "mx_dxwavefit.py",DIR/"dxwavefit/summary/done.json")
OCT_METHODS=("physical","local",OCT_LIN,"previous_smooth",*OCT_KIND)
OCT_CONTRASTS=(("coupled_pair","plain_pair"),("coupled_pair","feature_pair"),
    ("coupled_pair","coupled"),("coupled_pair",OCT_LIN),("coupled_pair","local"),
    ("coupled_pair","previous_smooth"),("feature_pair","feature"),("feature_pair","plain_pair"),
    ("plain_pair","plain"),("feature","plain"),("coupled","feature"),("coupled_band","coupled_pair"),
    ("feature_band","feature_pair"),("coupled_band","feature_band"),("coupled_band","local"))
OCT_FIELDS=("force_N","force_slide_N","speed_rad_s","shaft_Nm","committed_N","effect_N","regret","over5",
            "drive_N","external_N","command_N","drive_command_N","external_command_N",
            "drive_shaft_Nm","external_shaft_Nm","action_shaft_Nm","next_drive_action_N","next_external_action_N",
            "control_sensor_N","control_command_N","bias_abs_N","drive_internal_N","moving_only_N",
            "both_N","stable_N","force_no_command_N","force_command_N","past_N")
OCT_PRIMARY=("force_N","shaft_Nm","effect_N","regret","drive_N","external_N","command_N",
           "drive_command_N","external_command_N","next_drive_action_N","control_sensor_N","control_command_N","both_N")
def oct_seeds(k):
    if k=="previous_smooth":return PSEED
    return OCT_SEEDS if k in OCT_KIND else (0,)

def estimate_oct(k,s,x):
    if k in ("physical","local"):
        a,b=fixed_prediction(x,k)
        return a,b,0.
    if k==OCT_LIN:
        with np.load(verify(DIR/"dxoctfit"/OCT_LIN)/"packet.npz")as f:
            a,b=ridge_predict_d(x,k,dict(f))
        return a,b,0.
    net=wave_model("smooth","gate_linked",s)if k=="previous_smooth"else model_at(k,verify(DIR/"dxoctfit"/name_oct(k,s)),FactorNet)
    a,_,b,e=emit_batch(net,x)
    return a,b,e

def infer_oct(k,out):
    setup(41660)
    x=array_oct("test","features")[0]
    checks=[]
    for s in oct_seeds(k):
        a,b,e=estimate_oct(k,s,x)
        assert np.isfinite(a).all()and np.isfinite(b).all()
        save(out/f"v{s}.npz",state=a.astype("f"),branch=b.astype("f"))
        checks.append(e)
    result(dict(method=k,seeds=oct_seeds(k),max_prefix=max(checks)))

def score_oct(s,a,local,y,target):
    n=len(s)
    delta=s-y["state"];err=delta[...,0]
    response=a-y["response"]
    effect=response[:,:,:,2:,0]-response[:,:,:,1:2,0]
    choice=pick_and_check(a[:,:,:,1:],y["response"][:,:,:,1:],target)
    # Pair before computing RMS. All contrasts restrict to the contact window, common to every branch.
    def rms_cases(x):
        return rfinal(x).mean(1)
    def contrasts(x):
        central=x[:,:,20:50]
        return (correction_contrasts()@central.reshape(n,8,-1)).reshape(n,16,-1)
    c=contrasts(err)
    tau=contrasts(delta[...,8:14])
    diff=contrasts(effect)
    ctl=local+(s[...,0]-local)@memory_kernel().T-y["state"][...,0]
    action=contrasts(ctl)
    scores=[rms_cases(v)for v in (err,err[:,:,20:46],delta[...,2:8],delta[...,8:14],response[...,0,0],effect)]
    scores.extend((choice[1].mean(1),choice[5].mean(1)))
    scores.extend(rms_cases(c[:,j:j+d])for j,d in ((0,4),(4,4),(8,4),(12,2),(14,2)))
    scores.extend(rms_cases(tau[:,j:j+4])for j in (0,4,8))
    scores.extend(rms_cases(diff[:,j:j+4])for j in (0,4))
    scores.extend((rms_cases(ctl[:,:,20:50]),rms_cases(action[:,8:12]),abs(err[:,:,20:50].mean(2)).mean(1)))
    scores.extend(rms_cases(err[:,j:j+2])for j in (4,2,6,0))
    scores.extend([rms_cases(err[:,::2]),rms_cases(err[:,1::2]),rms_cases(delta[...,1])])
    o=np.column_stack(scores)
    assert o.shape==(n,len(OCT_FIELDS))and np.isfinite(o).all()
    return o

def factors_oct(q):
    ids=np.arange(len(q))
    yield "all",q
    yield "new_drive",q[ids%4>=2]
    yield "trained_drive",q[ids%4<2]
    for j in range(4):yield change_law(0,4*j,"test"),q[ids//4%4==j]

def synthesis(out):
    x,y,m=array_oct("test")
    target=2.*x["act"][...,32].astype(float);obs=x["aux"][...,23].astype(float)
    del x
    states={};scores=[];runs=[];tests=[];pairs=[];gaps=[]
    for k in OCT_METHODS:
        root=dep(k)
        v=[]
        for s in oct_seeds(k):
            with np.load(root/f"v{s}.npz")as f:val=score_oct(f["state"].astype(float),f["branch"].astype(float),obs,y,target)
            v.append(val)
            runs.append(dict(method=k,seed=s,n=len(val),**dict(zip(OCT_FIELDS,val.mean(0)))))
        states[k]=np.mean(v,0)
        for label,q in factors_oct(states[k]):
            scores.append(dict(method=k,group=label,n=len(q),**dict(zip(OCT_FIELDS,q.mean(0)))))
        gaps.append(json.loads((root/"result.json").read_text())["max_prefix"])
    for a,b in OCT_CONTRASTS:
        for name,d in factors_oct(states[a]-states[b]):
            if name not in ("all","new_drive","feedback","feedback_sensor"):continue
            for key in OCT_PRIMARY:
                tests.append((dict(group=name,method=a,reference=b,metric=key),d[:,OCT_FIELDS.index(key)]))
    for meta,v in tests:
        s=student.ppf(1.-.025/len(tests),len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
        pairs.append(dict(**meta,n=len(v),delta=v.mean(),lo=v.mean()-s,hi=v.mean()+s,lower=int((v<0).sum())))
    save(out/"parents.npz",**states)
    export(out/"scores.csv",scores);export(out/"pairs.csv",pairs);export(out/"seeds.csv",runs)
    result(dict(test=OCT_SPLITS["test"][0],methods=OCT_METHODS,tests=len(tests),n=len(obs),
          trials=int(np.prod(m.shape[:2])),input_steps=int(np.prod(target.shape)),maximum_prefix=max(gaps),
          contrast_start_ms=1000,contrast_stop_exclusive_ms=2500))

def plan():
    verify_graph("dxoctfit",True);verify_graph("dxwavefit",True)
    jobs={k:Task("mx_dxoctscore.py",(k,),files=OE_FILES)for k in OCT_METHODS}
    jobs["summary"]=Task("mx_dxoctscore.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":synthesis(out)
    else:infer_oct(key,out)
