"""Paired DX30 replay on exactly the original received frames after DX32 training."""
from mx_dxretake import *
from dx_duonet import UF,DUO_NETS,PSEED,torch,get_duo,setup,tens,flatten_data
from dx_balancescore import diagnostics,compare_states,read_conditions
from mx_dxbalfix import jumps
RF=RERUN_FILES+UF+("mx_dxretake.py","dx_balancescore.py","mx_dxbalscore.py","mx_dxbalfix.py",
                   "dx_touchscore.py",DIR/"dxretake/summary/done.json",DIR/"dxbalfix/summary/done.json")

def reset_input(i):
    f=verify(DIR/f"dxchallenge/p{i}")
    extra=verify(DIR/f"dxretake/p{i}")
    with np.load(f/"legal.npz")as r,np.load(extra/"extras.npz")as z:
        x=r["x"].copy();x[...,list(MASKED)]=0.
        b=dict(x=x,prior=r["prior"][...,:14],static=r["baseline"][...,3:4],**dict(z))
    return flatten_data(tens(b,"cpu"))

@torch.no_grad()
def retest(name,out):
    setup(PSEED[0])
    nets=[get_duo(name,s)for s in PSEED]
    values=[];worst=0.
    for i in range(0,CH_N,BLOCK_CH):
        features=reset_input(i)
        d=[]
        for net in nets:
            q=net.observe(features)[0]
            if i==0:
                h=None
                for k in range(LC):
                    single,_,_,h=net.observe({u:x[:12,k:k+1]for u,x in features.items()},h)
                    worst=max(worst,float(abs(q[:12,k]-single[:,0]).max()))
            d.append(q.numpy().reshape(BLOCK_CH,len(B_CASES),LC,14))
        values.append(np.stack(d))
    s=np.concatenate(values,1)
    assert np.isfinite(s).all()and worst<1.e-4
    high,low=(B_CASES.index(k)for k in ("higher","lower"))
    gap=float(abs(s[:,:,high,:CH_AT+1]-s[:,:,low,:CH_AT+1]).max())
    assert gap<1.e-4
    save(out/"pred.npz",s=s)
    result(dict(name=name,stream=worst,prefix=gap,n=CH_N))

def grade_retest(out):
    v=read_conditions(True)["y"]
    original=verify(DIR/"dxbalfix/summary")
    with np.load(original/"individual.npz")as f:
        prev=("plain_blind","gravity_blind","observer_blind","project_blind","old_observer_pair")
        data={"earlier_"+k:f[k]for k in prev}
        for k in ("ridge","observer_physics"):data[k]=f[k]
    flow=[];checks=[]
    for name in DUO_NETS:
        with np.load(dep(name)/"pred.npz")as rec:arr=rec["s"]
        data[name]=np.mean([diagnostics(t,v)for t in arr],0)
        for t in jumps(arr,v):flow.append(dict(method=name,**t))
        checks.append(json.loads((dep(name)/"result.json").read_text()))
    tests=[("gate_linked",k)for k in ("earlier_observer_blind","earlier_project_blind","earlier_old_observer_pair",
            "ridge","observer_physics","plain","bias","filter","gate_features","gate_pair","gate_free")]
    tests.extend([("gate_pair","earlier_observer_blind"),("gate_free","earlier_project_blind"),
              ("filter","earlier_observer_blind"),("plain","earlier_plain_blind"),("bias","earlier_gravity_blind"),
              ("gate_features","gate_roll"),("gate_pair","gate_features")])
    n=compare_states(data,out,tests)
    export(out/"jump.csv",flow)
    result(dict(seed=CH_SEED,n=CH_N,models=tuple(data),comparisons=n,seeds=PSEED,
          max_gap=max(k["prefix"]for k in checks),max_stream=max(k["stream"]for k in checks)))
def plan():
    for k in ("dxretake","dxbalfix","dxduofit"):verify_graph(k,True)
    jobs={k:Task("mx_dxretro.py",(k,),files=RF)for k in DUO_NETS}
    jobs["summary"]=Task("mx_dxretro.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":grade_retest(out)
    else:retest(k,out)
