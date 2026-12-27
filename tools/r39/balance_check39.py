"""Independent integration of the weak identity and parent-level history measurement scores."""
from base39 import *
import balance39 as flow
from balance39 import bench,CASES,K,J,B,LAGS,TICKS,ROOT,R
from jobs39 import job,run

LOCK=ROOT/"frozen.json"
FIELDS=("current_last_total","current_mean_total","weak_total","current_last_shaft","current_mean_shaft",
        "weak_shaft","known_friction_shaft","current_last_now","weak_now","temporal_gap","friction",
        "angle_noise_gain","age_s","interval_s","integration_error")


def math_test():
    rng=np.random.default_rng(391819)
    a0,w=np.polynomial.legendre.leggauss(5)
    errors=[]
    checks=[]
    for m in (2,3,5,9,19,50):
        tau=np.r_[0,np.cumsum(rng.uniform(.25,2.,m-1))]
        length=tau[-1]*.001
        points=tau/tau[-1]
        t=points[:-1,None]+np.diff(points)[:,None]*((a0+1.)/2.)
        weight=.5*w*np.diff(points)[:,None]
        x=rng.normal(0,.006,(48,m))+rng.normal(0,.10,(48,1))
        y=rng.normal(0,1.,(48,m))
        def integral(x,law):
            signal=x[:, :-1,None]+np.diff(x,axis=-1)[:,:,None]*(.5*(a0+1.))
            return (signal*law*weight).sum((1,2))
        iq=integral(y,flow.phi(t))
        first=integral(x,60.*t*(1.-t)*(1.-2.*t))
        second=integral(x,60.*(1.-6.*t+6.*t*t))
        exact=K*iq-J*second/length**2+B*first/length
        result=flow.linear(x,y,tau)[:,1]
        errors.extend(abs(exact-result))
        dx=rng.uniform(-1,1,x.shape)*1.e-4
        dy=rng.uniform(-1,1,y.shape)*.01
        observed=flow.linear(x+dx,y+dy,tau)[:,1]
        limit=K*.01+(40.*J/(np.sqrt(3.)*length**2)+3.75*B/length)*1.e-4
        checks.extend(abs(observed-result)/limit)
    assert max(errors)<2.e-8 and max(checks)<=1.
    write(R/"balance_numeric.json",dict(trials=len(errors),integration=max(errors),max_bound_fraction=max(checks),
           source=signed(__file__,flow.__file__)))
    print(len(errors),max(errors),max(checks),flush=True)


def closure():
    output=[]
    ledger={}
    for split,first in CASES:
        a,b,c=flow.files(split,first)
        q=read(c)
        assert q["observations"]==sha(a)and q["supervision"]==sha(b)and q["source"]==flow.source()
        ledger[c.name]=sha(c)
        output.append(dict(part=split,parent=first,**q["manifest"],**q["gaps"]))
    export(R/"balance_regression.csv",output)
    write(LOCK,dict(records=ledger,expected=40,matched=sum(x["identical"]for x in output),
                   inputs=sha(R/"balance_regression.csv"),source=signed(__file__,flow.__file__)))
    print(len(ledger),sum(x["identical"]for x in output),max(x["maximum"]for x in output),flush=True)


def calc(x,y,actual):
    last=x[...,4]
    amp=x[...,0]
    weak=x[...,1]
    total,shaft,friction=y[...,0],y[...,1],y[...,2]
    np.testing.assert_allclose(shaft+friction,total,atol=1.e-13,rtol=0.)
    X=weak-friction-shaft
    np.testing.assert_allclose(X,weak-total,atol=1.e-13,rtol=0.)
    length=x[...,7]*.001
    gain=40.*J/(np.sqrt(3.)*length**2)+3.75*B/length
    return (last-total,amp-total,weak-total,last-shaft,amp-shaft,weak-shaft,X,
            last-actual,weak-actual,shaft-actual,friction,gain,y[...,6]*.001,y[...,5]*.001,y[...,4])


def report():
    assert read(LOCK)["matched"]==len(CASES)
    out=[]
    for split,first in CASES:
        assert read(LOCK)["records"][flow.files(split,first)[2].name]==sha(flow.files(split,first)[2])
        x=flow.get(split,first)["projections"]
        label=flow.get(split,first,True)
        y=label["reference"]
        for i,name in enumerate(bench.VIEWS):
            for j,H in enumerate(LAGS):
                metric=calc(x[:,i,:,j],y[:,i,:,j],label["now"][...,3])
                vals=np.stack(metric,2).reshape(32,8,len(TICKS),len(metric))
                scores=np.mean(vals**2,(1,2))**.5
                for key in ("age_s","interval_s","angle_noise_gain"):
                    k=FIELDS.index(key)
                    scores[:,k]=vals[:,:,:,k].mean((1,2))
                for offset,row in enumerate(scores):
                    out.append(dict(split=split,parent=first+offset,view=name,window_ms=H,
                           **dict(zip(FIELDS,row,strict=True))))
    summary=[]
    deltas=[]
    checks=0
    for part in ("train","dev"):
        n=1024 if part=="train"else 256
        for H in LAGS:
            store={}
            for v in bench.VIEWS:
                cells=[x for x in out if x["split"]==part and x["view"]==v and x["window_ms"]==H]
                assert len(cells)==n and sorted(x["parent"]for x in cells)==list(range(n))
                signals={k:np.array([x[k]for x in cells])for k in FIELDS}
                summary.append(dict(split=part,view=v,window_ms=H,parents=n,
                     **{k:q.mean()for k,q in signals.items()},weak_total_p95=np.quantile(signals["weak_total"],.95),
                     weak_total_worst=signals["weak_total"].max(),weak_now_worst=signals["weak_now"].max()))
                store[v]=signals
                checks+=n
            for a,k,b,l in [("clock","weak_total","rotor","weak_total"),("clock","weak_total","clock","current_mean_total"),
                             ("clock","weak_shaft","clock","current_mean_shaft"),("clock","weak_now","clock","current_last_now"),
                             ("rotor","weak_now","rotor","current_last_now"),("rotor","weak_total","slow","weak_total")]:
                z=store[a][k]-store[b][l]
                deltas.append(dict(split=part,window_ms=H,first=a+"_"+k,second=b+"_"+l,parents=n,
                         difference=z.mean(),better=int((z<0.).sum()),maximum=z.max(),median=np.median(z)))
    assert checks==32000
    export(R/"balance_means.csv",summary)
    export(R/"balance_paired.csv",deltas)
    export(R/"balance_dev24.csv",[x for x in out if x["split"]=="dev"and x["window_ms"]==24])
    write(R/"balance_checked.json",dict(rows=len(out),queries_per_row=32,parents=1280,
         source=signed(__file__,flow.__file__),receipt=sha(LOCK)))
    print(checks,len(summary),len(deltas),flush=True)


def graph():
    keys=[]
    for part,start in CASES:
        name=f"{part}_{start:04d}"
        keys.append(name)
        yield job(name,["balance39.py",part,start],flow.files(part,start),
              sources=[Path(__file__),Path(bench.__file__),Path(flow.rk.SOURCE),Path(flow.rk.__file__),
                       flow.MANIFEST,Path(flow.measurement.__file__)],inputs=[R/"balance_numeric.json"])
    yield job("seal",["balance_check39.py","seal"],[LOCK,R/"balance_regression.csv"],deps=keys,
               sources=[Path(flow.__file__)])
    yield job("report",["balance_check39.py","report"],
           [R/q for q in ("balance_means.csv","balance_paired.csv","balance_dev24.csv","balance_checked.json")],
           deps=["seal"],sources=[Path(flow.__file__)])


if __name__=="__main__":
    if sys.argv[1]=="queue":
        run("balance",graph(),dict(cpu=3,gpu=1),check="--check"in sys.argv)
    else:
        {"numeric":math_test,"seal":closure,"report":report}[sys.argv[1]]()
