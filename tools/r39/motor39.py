"""TMotorCANControl public development trials. No ADC field in the predictor interface."""
from base39 import *
import records38 as src
import timing_records38 as old
from timing_records38 import ridge

D=OUT/"real"
D.mkdir(exist_ok=True)
SEEN=(0,1,2,3,5,10)
NAMES=("trial5","trial6","trial8","trial9-compensation")


def read_logs():
    src.check_public()
    public=src.motor_check.read(src.PUBLIC/"P11/tmotor")
    x={Path(k).stem:v[:,:6]for k,v in public.items()if Path(k).stem in NAMES}
    assert set(x)==set(NAMES)
    return x


def switches(x):
    p,g,truth,history=old.steps(x)
    d=g-p
    assert abs(d).min()>1.e-4
    return dict(prev=p,next=g,delta=d,history=history,truth=truth)


def centers(keys):
    return {k:keys[k] for k in ("prev","next","delta")}


def visible(x,n):
    return {**centers(x),"history":x["history"][:,:12+n].copy()}


def mixed(x):
    hist=x["history"]
    return np.column_stack([x["prev"],x["next"],hist[:,-1],hist[:,-3:].mean(1),hist[:,-1]-hist[:,-2]])


def normalized(x):
    data=x["history"]
    return (data[:,12:]-data[:,4:12].mean(1,keepdims=True))/x["delta"][:,None]


def conditional(x,z,q):
    if not x.shape[1]:
        return np.broadcast_to(z.mean(0),(len(q),z.shape[1]))
    # A standardized ridge cross-covariance. Recompute as a dual solve for audit.
    loc=x.mean(0)
    scale=x.std(0).clip(1.e-4)
    a=(x-loc)/scale
    b=(q-loc)/scale
    center=z.mean(0)
    cov=a.T@a/len(x)
    cross=a.T@(z-center)/len(x)
    h=np.linalg.solve(cov+.2*np.eye(x.shape[1]),cross)
    result=center+b@h
    dual=center+b@a.T@np.linalg.solve(a@a.T+(.2*len(x))*np.eye(len(x)),z-center)
    np.testing.assert_allclose(result,dual,rtol=1.e-10,atol=1.e-10)
    return result


def prediction(train,test,n):
    assert "truth"not in test and test["history"].shape[1]==12+n
    tr=visible(train,n)
    step=old.template((train["prev"],train["next"],train["truth"],train["history"]))
    wait,form=step
    h=np.arange(1,21)
    delay=lambda x:np.where(h<wait,x["prev"],x["next"])[:,n:]
    truth=train["truth"][:,n:]
    baseline=delay(test)
    residual=truth-delay(tr)
    result=dict(immediate=np.repeat(test["next"],20-n,axis=1),delay=baseline,
      shape=(test["prev"]+test["delta"]*form)[:,n:],
      command=baseline+ridge(mixed(tr)[:,:2],residual,mixed(test)[:,:2],.2),
      feedback=baseline+ridge(mixed(tr),residual,mixed(test),.2))
    target=(truth-tr["prev"])/tr["delta"]
    x,y=normalized(tr),normalized(test)
    result["unit_step"]=test["prev"]+test["delta"]*target.mean(0)
    for name,idx in [("i",[1]),("v",[2]),("motor",[0]),("iv",[1,2]),("all",[0,1,2])]:
        z=conditional(x[:,:,idx].reshape(len(x),n*len(idx)),target,y[:,:,idx].reshape(len(y),n*len(idx)))
        result[name]=test["prev"]+test["delta"]*z
    return result,wait


def streaming(x):
    # Input columns are command and measured drive torque, I and speed. No ADC or time index.
    assert x.shape[1]==4
    u,tau,i,w=x.T
    pos=np.arange(len(x))
    def taps(a,n,shift=0):
        return a[np.maximum(0,pos[:,None]-np.arange(n)-shift)]
    io=taps(i,6)
    v=taps(w,6)
    before=taps(u,6,1)
    a=np.column_stack([tau,i,w,i*abs(i),np.tanh(w/.1),abs(i)*np.tanh(w/.1)])
    return dict(linear_current=i[:,None],odd_friction=a,current_history=io,
        current_rate=np.column_stack([io,v]),command_history=before,
        combined=np.column_stack([io,v,before]),lagged_current=np.column_stack([io[:,1:],v[:,1:],before]))


def fit(waves,example):
    train=np.concatenate([a for a in waves])
    prior={k:np.concatenate([streaming(a[:,[1,3,4,5]])[k]for a in waves])for k in streaming(waves[0][:,[1,3,4,5]])}
    guess=streaming(example)
    result={"reported":example[:,1]}
    for k,a in prior.items():
        result[k]=ridge(a,-train[:,2:3],guess[k],.0001 if k=="linear_current"else .001).ravel()
    return result


def lock():
    x=read_logs()
    sets={k:switches(a)for k,a in x.items()}
    assert sum(len(v["prev"])for v in sets.values())==31
    records=[]
    for name in NAMES:
        for fold in ("loo","trial5"):
            if fold=="trial5"and name=="trial5":
                continue
            used=[k for k in NAMES if k!=name and (fold=="loo"or k=="trial5")]
            train={k:np.concatenate([sets[f][k]for f in used])for k in sets[name]}
            array=x[name][:,[1,3,4,5]]
            g=fit([x[k]for k in used],array)
            right=len(array)//2
            alt=array.copy()
            alt[right:,:]=10.
            for k,w in streaming(alt).items():
                np.testing.assert_array_equal(w[:right],streaming(array)[k][:right])
            for count in SEEN:
                query=visible(sets[name],count)
                preds,lag=prediction(train,query,count)
                hidden={**sets[name],"truth":None,"history":sets[name]["history"].copy()}
                hidden["history"][:,12+count:]=np.nan
                comparison,_=prediction(train,visible(hidden,count),count)
                for k,y in preds.items():
                    np.testing.assert_array_equal(y,comparison[k])
                    g[f"n{count}_{k}"]=y
            f=D/(fold+"_"+name+".npz")
            save(f,**g)
            records.append(dict(file=f.name,sha=sha(f),fold=fold,train=used,held=name,delay=lag))
    write(D/"motor_lock.json",dict(folds=records,source=signed(__file__,src.motor_check.__file__,old.__file__),
         input={k:v for k,v in src.motor_check.ref.items()if Path(k).stem in NAMES}))
    print(len(records),flush=True)


def report():
    x=read_logs()
    out,live,overall=[],[],[]
    prior=table(CODE/"experiments/r38/adc_steps.csv")
    same=table(CODE/"experiments/r38/adc_readout.csv")
    errors=[]
    for group in read(D/"motor_lock.json")["folds"]:
        f=D/group["file"]
        assert sha(f)==group["sha"]
        name=group["held"]
        fold=group["fold"]
        y=switches(x[name])["truth"]
        for key,a in load(f).items():
            if a.ndim==1:
                e=a+x[name][:,2]
                rms=float(np.sqrt(np.mean(e**2)))
                live.append(dict(fold=fold,held=name,rows=len(e),method=key,rmse_Nm=rms,mae_Nm=abs(e).mean(),
                     p99_Nm=np.quantile(abs(e),.99),peak_Nm=abs(e).max()))
                for r in same:
                    if (fold,name,key)==(r["fold"],r["held"],r["method"]):
                        errors.append(abs(rms-float(r["rmse_Nm"])))
                continue
            tag,method=key.split("_",1)
            n=int(tag[1:])
            b=y[:,n:]
            e=a-b
            rms=np.sqrt(np.mean(e**2))
            np.testing.assert_allclose(np.linalg.norm(e)/np.sqrt(e.size),rms,rtol=0.,atol=1.e-11)
            out.append(dict(fold=fold,held=name,steps=len(b),seen=n,first_ms=10*(n+1),last_ms=200,
                       method=method,rmse_Nm=rms,mae_Nm=abs(e).mean(),
                       peak_mae_Nm=abs(abs(a).max(1)-abs(b).max(1)).mean(),
                       worst_step_Nm=np.sqrt(np.mean(e**2,axis=1)).max()))
            for r in prior:
                if (fold,name,n,method)==(r["fold"],r["held"],int(r["seen"]),r["method"]):
                    errors.append(abs(rms-float(r["rmse_Nm"])))
    assert len(errors)==231 and max(errors)<1.e-9,(len(errors),max(errors))
    for mode,values in (("now",live),("ahead",out)):
        for fold in ("loo","trial5"):
            for seen in (SEEN if mode=="ahead"else (-1,)):
                selected=[a for a in values if a["fold"]==fold and a.get("seen",-1)==seen]
                for method in sorted({a["method"]for a in selected}):
                    v=[a for a in selected if a["method"]==method]
                    assert len(v)==(4 if fold=="loo"else 3)
                    overall.append(dict(mode=mode,fold=fold,seen=seen,method=method,records=len(v),
                       units=sum(a.get("steps",a.get("rows"))for a in v),rmse_Nm=np.mean([a["rmse_Nm"]for a in v]),
                       mae_Nm=np.mean([a["mae_Nm"]for a in v]),worst_file_Nm=max(a["rmse_Nm"]for a in v)))
    for name,rows in [("now",live),("later",out),("means",overall)]:
        export(D/f"motor_{name}.csv",rows)
    write(D/"motor_check.json",dict(errors=len(errors),largest_Nm=max(errors),counts=[len(live),len(out),len(overall)],
           lock=sha(D/"motor_lock.json")))
    print("checks",len(errors),max(errors))


if __name__=="__main__":
    lock()
    report()
