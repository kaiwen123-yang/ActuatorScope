"""Independent state readout scores in policy, surface, drive and sensor changes."""
from dx_balance import *
from mx_dxchallenge import *
from dx_touchscore import design
from collections import defaultdict

CLASSICAL=("static","observer_physics","ridge")
EARLIER=("raw_pair","observer_pair","gravity")
OLD_NAMES=tuple("old_"+k for k in EARLIER)
BASE_SERIES=CLASSICAL+OLD_NAMES+BAL_MODELS
FIELDS=("force_N","slide_N","previous_N","speed_rad_s","shaft_Nm","after_N","bias_N",
        "high_wrong_rate","absolute_max_N","bound_point_abs_N","first_after_abs_N","late_N")
BAL_FROZEN=CH_FILES+BAL_FILES+("mx_dxchallenge.py","mx_dxbalance.py","dx_balancescore.py",
          DIR/"dxchallenge/summary/done.json",DIR/"dxbalance/summary/done.json",
          DIR/"dxtouchscore/ridge/done.json")
LEAPS=tuple(B_CASES.index(k)for k in ("higher","lower"))
INTERVALS=(("plain","plain_goal"),("plain_blind","plain"),("gravity_blind","gravity"),
          ("observer_blind","observer"),("aux_blind","aux"),("project_blind","project"),
          ("project","aux"),("project_blind","aux_blind"),("aux","observer"),
          ("aux_blind","observer_blind"),("observer_blind","plain_blind"),
          ("observer_blind","gravity_blind"),("observer_blind","ridge"),
          ("observer_blind","observer_physics"),("observer_blind","old_observer_pair"),
          ("project_blind","gravity_blind"),("project_blind","plain_blind"),("project_blind","ridge"),
          ("project_blind","observer_physics"),("project_blind","old_observer_pair"),
          ("old_observer_pair","old_raw_pair"),("ridge","old_observer_pair"),
          ("observer","plain"),("observer","gravity"),("observer","ridge"),("observer","observer_physics"))

def read_conditions(targets=False):
    # Make it impossible to request targets accidentally at inference.
    name="target.npz"if targets else "legal.npz"
    rows=defaultdict(list)
    for i in range(0,CH_N,BLOCK_CH):
        p=verify(DIR/f"dxchallenge/p{i}",False)
        with np.load(p/name)as record:
            if not targets:assert set(record)==set(KEEPNAMES)
            for key,v in record.items():rows[key].append(v)
    return {k:np.concatenate(v)for k,v in rows.items()}

def classical(inputs,ridge):
    X=inputs
    base=X["prior"][...,:14].copy()
    pure=base.copy();pure[...,:2]=X["baseline"][...,3:4]
    design0,_=design(X)
    return dict(observer_physics=base,static=pure,ridge=(base+design0@ridge).astype("f"))

@torch.no_grad()
def predict_model(m,inputs,rows=96):
    d={k:torch.as_tensor(v,dtype=torch.float32).flatten(0,1)for k,v in inputs.items()}
    n,c=inputs["x"].shape[:2]
    result0=[]
    for i in range(0,len(d["x"]),rows):
        p=m(**{k:v[i:i+rows]for k,v in d.items()})[0]
        result0.append(p)
    y=torch.cat(result0)
    short={k:v[:24]for k,v in d.items()}
    err=[];h=tare=None
    for j in range(LC):
        v=m(**{k:b[:,j:j+1]for k,b in short.items()},h=h,tare=tare)
        h,tare=v[-2:]
        err.append(float(abs(v[0][:,0]-y[:24,j]).max()))
    assert max(err)<5.e-5,err
    return y.numpy().reshape(n,c,LC,14),max(err)

def paired_gap(y):
    d=y[:,LEAPS[0],:CH_AT+1]-y[:,LEAPS[1],:CH_AT+1]
    assert abs(d).max()<5.e-5
    return float(abs(d).max())

def diagnostics(y,true):
    e=y.astype(float)-true
    f=e[:,:,:,0]
    def rms0(a):return np.sqrt(np.square(a).reshape(*a.shape[:2],-1).mean(-1))
    neg=true[:,:,:,0]<.05
    false=((y[:,:,:,0]>.30)&neg).sum(-1)/np.maximum(1,neg.sum(-1))
    return np.stack([rms0(f),rms0(f[:,:,FOCUS]),rms0(e[:,:,:,1]),rms0(e[:,:,:,2:8]),
                   rms0(e[:,:,:,8:14]),rms0(f[:,:,CH_AT:]),f.mean(-1),false,abs(f).max(-1),
                   abs(f[:,:,CH_AT]),abs(f[:,:,CH_AT+1]),rms0(f[:,:,CH_AT+2:46])],axis=-1)

def by_group(v):
    for j,k in enumerate(B_CASES):yield k,v[:,j]
    for name,members in (("environment",("weak","strong","spatial","absent","higher","lower")),
                         ("hardware_shift",("gain","conversion","sensor","rough")),
                         ("both_step",("higher","lower"))):
        yield name,v[:,[B_CASES.index(k)for k in members]].mean(1)
    yield "all",v.mean(1)

def cohorts(x):
    yield "all",x
    idx=np.arange(len(x))
    yield "familiar",x[idx%4<2]
    yield "novel",x[idx%4>=2]

def compare_states(permethod,out,contrasts=INTERVALS):
    results=[];tests=[]
    for name,v in permethod.items():
        for group,sub in by_group(v):
            for law,a in cohorts(sub):
                val=dict(zip(FIELDS,a.mean(0)))
                if name=="static":
                    # Speed, shaft and mean under this dummy holder do not constitute a static prediction.
                    for k in ("speed_rad_s","shaft_Nm","previous_N"):val[k]=""
                results.append(dict(method=name,group=group,drive=law,n=len(a),**val))
    for lhs,rhs in contrasts:
        for group,sub in by_group(permethod[lhs]-permethod[rhs]):
            for law,a in cohorts(sub):
                if law=="familiar"or (law=="novel"and group not in ("reference","lagged","all","environment","hardware_shift")):continue
                for j in (0,1,4,11):
                    tests.append((dict(method=lhs,base=rhs,group=group,drive=law,metric=FIELDS[j]),a[:,j]))
    lines=[]
    for k,d in tests:
        r=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        lines.append(dict(**k,n=len(d),delta=d.mean(),lo=d.mean()-r,hi=d.mean()+r,lower=int(sum(d<0))))
    export(out/"transfer.csv",results)
    export(out/"intervals.csv",lines)
    return len(tests)

def fork_stats(data,y):
    true=y[:,LEAPS,:,0].astype(float)
    pred=data[:,:,LEAPS,:,0].astype(float)
    assert pred.shape[:3]==(len(data),len(y),2)
    rows=[]
    for r in range(-1,9):
        k=r+CH_AT
        d=pred[:,:,:,k]-true[None,:,:,k]
        expected=true[:,0,k]-true[:,1,k]
        model=pred[:,:,0,k]-pred[:,:,1,k]
        rows.append(dict(offset_ms=50*r,n=len(y),expected_delta_N=expected.mean(),
                 response_N=model.mean(),effect_RMS_N=np.mean(np.sqrt(((model-expected)**2).mean(1))),
                 force_RMS_N=np.mean(np.sqrt((d**2).mean((1,2)))),force_MAE_N=np.mean(abs(d))))
    return rows
