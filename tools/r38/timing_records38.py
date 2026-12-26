"""Force and time checks from existing trajectories. ADC is a target only."""
from pathlib import Path
import sys
import numpy as np
from records38 import AK, STORE, PUBLIC, export_csv, check_public, motor_check, records, wave, single
from core38 import read, write, signed, sha


def ridge(a, b, x, penalty=.02):
    center = a.mean(0)
    unit = a.std(0).clip(1e-4)
    norm = lambda u:np.column_stack((np.ones(len(u)),(u-center)/unit))
    z = norm(a)
    R = np.eye(z.shape[1])*(penalty*len(a))
    R[0,0] = 0.
    return norm(x) @ np.linalg.solve(z.T@z+R,z.T@b)


def steps(x):
    """At the switch, row i contains the old response and a new target recorded before dispatch."""
    old,now,y = motor_check.switches(x)
    cuts = np.flatnonzero(np.diff(x[:,1])!=0)+1
    j = cuts[:,None]+np.arange(-11,21)
    assert (j>=0).all()
    return old,now,y,x[j,3:6]


def template(block):
    prev,new,y,_ = block
    lag = min(range(9),key=lambda d:motor_check.rmse((prev,new,y),motor_check.lag((prev,new,y),d)))
    a = new-prev
    scale = (a*(y-prev)).sum(0)/(a*a).sum()
    scale[:max(lag-1,0)] = 0.
    return lag,scale


def tmotor():
    check_public()
    inputs = motor_check.read(PUBLIC/"P11/tmotor")
    keep = {Path(k).stem:steps(v) for k,v in inputs.items() if not k.startswith(("trial1","trial2","trial3"))}
    assert sum(len(b[0])for b in keep.values())==31
    out,static = [],[]
    for target,test in keep.items():
        for kind in ("trial5","loo"):
            if kind=="trial5" and target=="trial5":
                continue
            parts = [v for k,v in keep.items() if k!=target and (kind=="loo" or k=="trial5")]
            train = tuple(np.concatenate(z) for z in zip(*parts))
            lag,coef = template(train)
            prior,new,y,sensors = test
            iv = np.arange(1,21)
            base = np.where(iv<lag,prior,new)
            fir = prior+(new-prior)*coef
            if kind=="trial5":
                assert lag==2
            # Target-only and feedback-aware methods use exactly the same available suffixes.
            for n in (0,1,2,3,5,10):
                def features(b):
                    previous,desired,_,tape = b
                    received = tape[:,:12+n]
                    command = np.column_stack((previous,desired))
                    # Normalization by fixed units, not test statistics.
                    history = np.concatenate([received[:,-1],received[:,-3:].mean(1),
                                               received[:,-1]-received[:,-2]],axis=1)
                    return command,np.column_stack([command,history])
                a,b = features(train)
                c,d = features(test)
                # Perturb withheld observations and every ADC value. The input must be identical.
                future = sensors.copy()
                future[:,12+n:] = np.nan
                for v,w in zip((c,d),features((prior,new,y*np.nan,future))):
                    np.testing.assert_array_equal(v,w)
                train_ref = np.where(iv<lag,train[0],train[1])
                residual = train[2][:,n:]-train_ref[:,n:]
                guesses = dict(immediate=np.broadcast_to(new,y.shape)[:,n:],delay=base[:,n:],
                               shape=fir[:,n:],command=base[:,n:]+ridge(a,residual,c,.2),
                               feedback=base[:,n:]+ridge(b,residual,d,.2))
                scores = {}
                for m,pred in guesses.items():
                    err = pred-y[:,n:]
                    assert np.isfinite(err).all()
                    scores[m]=np.sqrt((err**2).mean(1))
                    out.append(dict(fold=kind,held=target,train_steps=len(a),held_steps=len(c),seen=n,
                                    first_ms=(1+n)*10,end_ms=200,delay=lag,method=m,
                                    rmse_Nm=float(np.sqrt((err**2).mean())),mae_Nm=float(abs(err).mean()),
                                    peak_mae_Nm=float(abs(abs(pred).max(1)-abs(y[:,n:]).max(1)).mean()),
                                    worse_than_delay=int((scores[m]>scores["delay"]+1e-8).sum())
                                    if "delay" in scores else int((scores[m]>np.sqrt(((base-y)[:,n:]**2).mean(1))+1e-8).sum())))
            # Current-moment task uses the current packet; this is not a future torque forecast.
            def aligned(a):
                tau,i,v = a[:,3:6].T
                return np.column_stack([tau,i,v,i*abs(i),np.tanh(v/.1),abs(i)*np.tanh(v/.1)])
            files = [v for k,v in inputs.items() if Path(k).stem in keep and Path(k).stem!=target
                     and (kind=="loo" or Path(k).stem=="trial5")]
            x = np.concatenate([v[:,:6] for v in files])
            q = inputs[target+".csv"]
            X,Y = aligned(x),aligned(q)
            for m,pred in [("reported",q[:,3]),("linear_current",ridge(X[:,1:2],-x[:,2],Y[:,1:2],.0001)),
                           ("odd_friction",ridge(X,-x[:,2],Y,.001))]:
                err = pred+q[:,2]
                static.append(dict(fold=kind,held=target,rows=len(q),method=m,
                                   rmse_Nm=float(np.sqrt(np.mean(err**2))),mae_Nm=float(abs(err).mean())))
    export_csv("adc_steps.csv",out)
    export_csv("adc_readout.csv",static)
    print("TMotor",len(out),len(static),flush=True)


def repeat():
    # This is the same disjoint cycle basis as P29, with a new recent-sensor intervention.
    single()
    data = list(records((AK/"P22/raw.log").read_bytes().splitlines(),"can1",104))
    rows = [v for v in data if v["kind"]=="status"]
    stamps = np.array([r["stamp_ns"]for r in rows])
    raw = np.array([[r[k]for k in ("position_29","speed_erpm","iq_feedback")]for r in rows])
    desc = wave.read(AK/"P22/legs.csv")
    assert len(desc)==108
    groups,run,labels,features = [],[],[],[]
    for v in desc:
        groups.append((v["group"],float(v["nominal_span_deg"]),v["direction"],int(v["setting_erpm"])))
        run.append(int(v["run"]))
        tx = int(v["first_tx_ns"])
        j = np.searchsorted(stamps,tx)
        end = np.searchsorted(stamps,tx+200000000,side="right")
        assert j+10==end and j>=12 and stamps[j-1]<tx<=stamps[j]
        y = raw[j:end].copy()
        assert abs(y[-1,0]-float(v["position_200ms_deg"]))<1.e-7
        y[:,0]-=raw[j-1,0]
        past = raw[j-12:j].copy()
        past[:,0]-=past[-1,0]
        features.append(np.concatenate([past[-1],past[-3:].mean(0),past.mean(0)]))
        labels.append(y)
    y = np.stack(labels)
    x = np.stack(features)
    g = np.array([sorted(set(groups)).index(z)for z in groups])
    run = np.array(run)
    out = []
    for held in [1,2,3]:
        train = run!=held
        avg = lambda v:np.stack([v[train&(g==i)].mean(0)for i in g])
        base = avg(y)
        res = (y-base).reshape(len(g),-1)
        f = x-avg(x)
        for method,pred in [("matched_mean",base),("recent",base+ridge(f[train],res[train],f,.2).reshape(y.shape))]:
            for family in ("amplitude","paired"):
                use = (~train)&np.array([z[0]==family for z in groups])
                d = y[use]-pred[use]
                err = np.sqrt(np.mean(d**2,(0,1)))
                out.append(dict(group=family,run=held,legs=int(use.sum()),method=method,q_deg=err[0],
                                q_mrad=err[0]*np.pi/.18,erpm=err[1],iq_A=err[2]))
    export_csv("return.csv",out)


def turn():
    events = wave.read(AK/"turn/events.csv")
    out = []
    for rep in [1,2,3]:
        v = [r for r in events if r["phase"]=="response" and r["event"]=="status" and int(r["repetition"])==rep]
        ts = np.array([int(r["stamp_ns"])for r in v])
        q = np.array([float(r["unwrapped_deg"])for r in v])
        speed = np.array([float(r["speed_erpm"])for r in v])
        assert (np.diff(ts)>0.).all() and (abs(np.diff(q))<=.50001).all()
        cuts = np.arange(12,len(v)-9,10)
        target = q[cuts[:,None]+np.arange(10)]-q[cuts-1,None]
        time = .020*np.arange(1,11)
        for key in ("raw","halfbin","slope4","slope10"):
            if key in ("raw","halfbin"):
                erpm = speed[cuts-1]
                slope = (erpm+(5.*np.sign(erpm) if key=="halfbin" else 0.))/14.
            else:
                k = int(key[5:])
                slope = (q[cuts-1]-q[cuts-1-k])/((ts[cuts-1]-ts[cuts-1-k])*1.e-9)
            err = slope[:,None]*time-target
            out.append(dict(run=rep,windows=len(cuts),method=key,
                            rmse_mrad=np.sqrt((err**2).mean())*np.pi/.18,
                            p95_mrad=np.quantile(np.sqrt((err**2).mean(1)),.95)*np.pi/.18))
    export_csv("turn.csv",out)
    print("turn",len(out))


if __name__=="__main__":
    tmotor()
    repeat()
    turn()
    write(STORE/"timing.json",dict(files={p:sha(STORE/p)for p in
          ["return.csv","turn.csv","adc_readout.csv","adc_steps.csv"]},source=signed(__file__)))
