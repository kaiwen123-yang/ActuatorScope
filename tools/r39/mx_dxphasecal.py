"""Give each candidate the same feedback calibration budget, keeping privileged diagnostics separate."""
from dx_phase import *

CAL_SEED=4019001
CAL_P=48
PC_FILES=PHASE_FILES+("mx_dxwaves.py","dx_wavefit.py","mx_dxwavefit.py","mx_dxwavescore.py","mx_dxwavecheck.py","mx_dxwaveattn.py",
     "dx_altfit.py","mx_dxlongridge.py","mx_dxattention.py","dx_duonet.py","dx_duoscore.py","mx_dxduoscore.py",
     "mx_dxduofit.py","mx_dxduet.py","dx_balance.py",DIR/"dxwaveattn/summary/done.json")
def read_models(folder):
    return (load_cpu(verify(DIR/"dxduocpu/weights")),cache_models(verify(DIR/"dxcache/weights")),
          dict(np.load(folder/"smooth.npz")))

def weights_c(out):
    from mx_dxwaveattn import attention_at,combine_wave,setup
    from mx_dxcache import equivalence
    setup(41101)
    net=attention_at("smooth","gate_features",41101)
    samples,_,_=combine_wave("test","features",1)
    w,rep=equivalence(samples,net,"gate_features")
    save(out/"smooth.npz",**w)
    nets=read_models(out)
    passes=[];invariant=[]
    for i in range(4):
        tr,z,j=phase_trial(CAL_SEED-1,i,False)
        c=phase_condition(tr,CAL_SEED-1,i,"servo")
        for k in ("static","local","physical","plain","ridge_split","gate_linked"):
            y,r=operate_phase(tr,z,j,c,k,BASE_GAINS,nets,record=True)
            q,d=test_loop_d(tr,z,j,nets[0],(k,"static"if k=="static"else "feedback"),BASE_GAINS,c,record=True)
            passes.append(max(abs(q[:12]-y[:12]).max(),abs(q[13:]-y[13:40]).max(),abs(r[-1]-d[-1]).max()))
        for k in ("dynamic","mixed","attention"):
            steady=phase_condition(tr,CAL_SEED-1,i,"steady")
            _,a=operate_phase(tr,z,j,c,k,BASE_GAINS,nets,record=True)
            _,b=operate_phase(tr,z,j,steady,k,BASE_GAINS,nets,record=True)
            margin=c["start"]+2
            invariant.append(abs(a[-1][:margin]-b[-1][:margin]).max())
        plant.robot.cache_clear()
    assert max(passes)<1.e-8 and max(invariant)==0.
    result(dict(cache=rep,parity=float(max(passes)),checked=len(passes),unchanged=len(invariant)))

def cases_cal(i):return ("steady","servo","torque"if i//4%2 else "meter")

def tune_one(i,out):
    nets=read_models(dep("weights"))
    tr,z,j=phase_trial(CAL_SEED,i,True)
    data=[]
    for scene in cases_cal(i):
        c=phase_condition(tr,CAL_SEED,i,scene,True)
        methods=[]
        for kind in Q_NAMES:
            responses=np.stack([operate_phase(tr,z,j,c,kind,h,nets)for h in QGRID])
            methods.append(responses)
            print(i,scene,kind,flush=True)
        data.append(np.stack(methods))
    a=np.stack(data)
    assert a.shape==(3,len(Q_NAMES),len(QGRID),50)and np.isfinite(a).all()
    save(out/"results.npz",v=a)
    result(dict(i=i,scene=cases_cal(i),trials=int(np.prod(a.shape[:-1]))))

def freeze_q(out):
    a=np.stack([np.load(dep(f"p{i}")/"results.npz")["v"]for i in range(CAL_P)])
    # The selection objective is the same one used in DX25. No use of future test cases.
    q=preference(a).mean((0,1));chosen=q.argmin(1)
    rows=[];settings={}
    for i,k in enumerate(Q_NAMES):
        for j,h in enumerate(QGRID):
            x=a[:,:,i,j]
            y=x.mean((0,1))
            rows.append(dict(method=k,index=j,chosen=int(j==chosen[i]),privileged=int(k in ("truth","future")),
                  **dict(zip(FFIELDS,h)),cost=q[i,j],force_all_N=y[0],slide_N=y[1],xy_mm=y[3],
                  mean_peak_N=y[4],max_peak_N=x[...,4].max(),slide_est_N=y[7]if k!="future"else "",
                  mean_N=y[40],within_N=y[41],slide_mean_N=y[42],slide_within_N=y[43]))
        m=int(chosen[i]);settings[k]=dict(index=m,gains=QGRID[m],cost=float(q[i,m]))
    export(out/"grid.csv",rows)
    result(dict(seed=CAL_SEED,parents=CAL_P,methods=Q_NAMES,grid=len(QGRID),settings=settings,
            trials=int(np.prod(a.shape[:-1])),parity=json.loads((dep("weights")/"result.json").read_text())))

def plan():
    for k in ("dxwaveattn","dxduocontrol","dxcache"):verify_graph(k,True)
    jobs={"weights":Task("mx_dxphasecal.py",("weights",),files=PC_FILES)}
    for i in range(CAL_P):jobs[f"p{i}"]=Task("mx_dxphasecal.py",(i,),("weights",))
    jobs["summary"]=Task("mx_dxphasecal.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="weights":weights_c(out)
    elif op=="summary":freeze_q(out)
    else:tune_one(int(op),out)
