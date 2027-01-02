"""Seal contact directions derived from current witnesses; no true outcomes or sibling identities in the optimizer."""
from mx_tpplan import (FILE,TOP,DIR,Task,verify,dep,result,tag,export,os,sys,np,Path,json,plant,T,packseq)
from tca_energy import init,sw_sample,observe,features,build,step,accept,R
from time import perf_counter
ROOTS=(4891031,4891032)
POP=tuple((r,i) for r in ROOTS for i in range(144)if i%4>=2)
RAYS=(("power",.20,True,True),("flat",.20,True,False),("physical",.20,False,True),
      ("priority",.03,True,True),("reserve",.65,True,True))
NAMES=("coarse","tiny",*(k for k,*_ in RAYS),"power_small","raw_signal","equal_old","equal_power")
F=tuple(dict.fromkeys(FILE+("mx_tpplan.py","mx_tpact.py","mx_tcaplan.py","mx_tcaexec.py","tca_energy.py",
    "ya_kin.py","wt_limit.py","wt_center.py","yc_solve.py","tc_score.py","yc_feedback.py",
    TOP/"experiments/r39/tca_design.md",DIR/"tpact/summary/done.json")))
def amplitude(a):return abs(T@a).max()
def proposed(x,states):
    begin=perf_counter()
    z=[build(*q,x["past"])for q in states]
    previous=x["alpha"][0]
    choices=[previous,.36*previous];logs=[]
    for k,rate,learn,curved in RAYS:
        p,fit=step(z,x,rate,learn,curved)
        a,nl=accept(states,x["past"],p)
        choices.append(a)
        logs.append(np.r_[fit,nl,amplitude(p),amplitude(a)])
    main=choices[2]
    peak=.36*min(amplitude(main),amplitude(previous))
    common=lambda a:a*peak/max(amplitude(a),1.e-12)
    choices.extend((main*.36,main.copy(),common(previous),common(main)))
    a=np.stack(choices)
    H=np.einsum("tja,na->ntj",x["joint_M"].astype(float),a)
    H[-3]=np.einsum("tja,a->tj",x["K"][:,49:].astype(float),a[-3])
    assert not H[:,:6].any() and abs(a@T.T).max()<=R+1.e-11
    assert abs(amplitude(a[-2])-amplitude(a[-1]))<1.e-11
    return dict(alpha=a,H=H,cmd=x["cmd"],raw=x["raw"],reference=x["references"],
                solve=np.stack(logs),check=np.array([max(q["gap"]for q in z),max(q["wave_gap"]for q in z),
                perf_counter()-begin]))
def run(r,i,nets=None,subset=None):
    core,nets=init()if nets is None else nets
    s=sw_sample(r,i);m,weights=core[:2];v=[]
    for j,w in enumerate(weights):
        for den in (2,4):
            if subset is not None and (j,den)not in subset:continue
            a,d,h=observe(s,m,w[0],r,i,den)
            x,_,geo,states,gap=features(a,d,h,core,nets)
            assert gap<=1.e-7
            v.append(proposed(x,states))
    plant.robot.cache_clear()
    return packseq(v)
def plan():
    q={tag(r,i):Task("mx_tcaplan.py",(r,i),files=F)for r,i in POP}
    q["summary"]=Task("mx_tcaplan.py",("summary",),tuple(q));return q
def report(out):
    records=[];checks=[]
    for r,i in POP:
        with np.load(dep(tag(r,i))/"sealed.npz")as f:
            records.append(f["solve"]);checks.append(f["check"])
    x=np.concatenate(records);t=np.concatenate(checks)
    rows=[]
    for j,(name,*_)in enumerate(RAYS):
        v=x[:,j]
        rows.append(dict(name=name,n=len(v),solved=int(v[:,0].sum()),accepted=int(v[:,7].sum()),
            median_seconds=np.median(v[:,6]),median_peak_rows=np.median(v[:,5]),mean_scale=v[:,8].mean(),
            mean_urad=1.e6*v[:,14].mean(),max_urad=1.e6*v[:,14].max(),predicted_suffix_mN=1.e3*v[:,11].mean(),
            min_margin=v[:,3].min(),max_error=v[:,4].max()))
    export(out/"planning.csv",rows)
    result(dict(n=len(POP),inputs=len(x),rms=float(t[:,1].max()),gradient=float(t[:,0].max()),seconds=float(np.median(t[:,2]))))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:
        r,i=map(int,sys.argv[1:]);v=run(r,i)
        assert len(v["check"])==6 and np.isfinite(v["solve"]).all()
        np.savez_compressed(out/"sealed.npz",**v)
        result(dict(root=r,parent=i,gradient=float(v["check"][:,0].max())))
