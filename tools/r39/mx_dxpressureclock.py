"""Measure contact control and execute only the accepted references.
All cases end normally; only the per-packet controller, not the tmux job, has a deadline.
"""
from dx_pressclock import *
from mx_dxpress import summarize_control
from mx_flow import statcpu
import json

PSEED=4017501
PN=96
PMETHOD=("physics","neural","noisy","early","early_noise")
def gather_timing(out):
    models=get_contact_models()
    rng=np.random.default_rng(PSEED)
    with ThreadPoolExecutor(4)as pool:
        pressfn();active_fn();predicted_contact()
        a=trial(PSEED+1,0,"play","linear");z,j=calibrate(a);obs,tape=restore_prefix(a,z,j)
        for k in PMETHOD:paced_contact(a,z,j,obs,k,models,pool,False)
        chunk=[]
        for i in range(PN):
            tr=trial(PSEED,i,C_DRIVER[i%4],C_MATERIALS[(i//4)%3])
            z,j=calibrate(tr)
            obs,tape=restore_prefix(tr,z,j)
            vals=[None]*len(PMETHOD)
            for k in rng.permutation(len(PMETHOD)):
                x,t=statcpu()
                r,u=paced_contact(tr,z,j,obs,PMETHOD[k],models,pool,True)
                a,b=statcpu()
                np.testing.assert_allclose(u,tape,rtol=0.,atol=1.e-10)
                vals[k]=dict(**r,load=(a-x)*1.e-6/(b-t))
            chunk.append(dict(**pack(vals),theta=z,mode=j))
            if i%4==3:
                x=pack(chunk)
                assert np.array_equal(x["late"],x["ms"].max(2)>50.)
                print(i,x["late"].sum(0),flush=True)
                save(out/f"p{i-3}.npz",**x);chunk=[]
            plant.robot.cache_clear()
    result(dict(seed=PSEED,n=PN,methods=PMETHOD,requests=PN*len(PMETHOD),periods=20))

def act(first,out):
    data=dict(np.load(dep("clock")/f"p{first}.npz"))
    rows=[]
    for i in range(first,first+4):
        tr=trial(PSEED,i,C_DRIVER[i%4],C_MATERIALS[(i//4)%3])
        j=i-first
        pkt,state,h=prefix_hold(tr,data["theta"][j],int(data["mode"][j]))
        u=np.concatenate([QBASE[None],data["action"][j],data["issued"][j]])
        rows.append(true_motion(tr,pkt,state,h,u))
        plant.robot.cache_clear()
    save(out/"performance.npz",v=np.stack(rows))
    result(dict(first=first,count=len(rows)))

def collect_clock(out):
    groups=list(range(0,PN,4))
    data=[dict(np.load(dep("clock")/f"p{i}.npz"))for i in groups]
    d={k:np.concatenate([x[k]for x in data])for k in data[0]}
    y=np.concatenate([np.load(dep(f"e{i}")/"performance.npz")["v"]for i in groups])
    timings=[];control=[]
    for j,policy in enumerate(PMETHOD):
        for tag,v in (("setup",d["setup_ms"][:,j]),("pre_900",d["ms"][:,j,:18].max(1)),
                      ("900",d["ms"][:,j,18]),("950",d["ms"][:,j,19]),
                      ("max",d["ms"][:,j].max(1)),("max_with_setup",np.maximum(
                          d["setup_ms"][:,j]+d["ms"][:,j,0],d["ms"][:,j].max(1)))):
            timings.append(dict(method=policy,slot=tag,n=PN,p50_ms=np.median(v),p95_ms=np.quantile(v,.95),
                    p99_ms=np.quantile(v,.99),max_ms=v.max(),over_50=int(sum(v>50.)),cores=d["load"][:,j].mean()))
        for k,boundary in enumerate(("ideal","paced","cold")):
            ix=1+j if k==0 else 1+len(PMETHOD)+j
            a=y[:,:,ix].copy();b=y[:,:,0]
            if k==2:
                fail=d["setup_ms"][:,j]+d["ms"][:,j,0]>50.
                a[fail]=b[fail]
            if k:np.testing.assert_array_equal(a[d["late"][:,j]],b[d["late"][:,j]])
            vals=joint_contact(a,b)
            good=vals["joint"].all(1)
            stats={k0:int(np.sum(x.any(1)if k0 in ("burden","over5")else x.all(1)))for k0,x in vals.items()}
            control.append(dict(method=policy,boundary=boundary,n=PN,
                  changed=int(np.sum((abs(a-b)>1e-10).any((1,2)))),**stats,
                  complete_gain_N=(b-a)[:,:,0].mean(),slide_gain_N=(b-a)[:,:,1].mean(),
                  above01_N=int(np.sum(good&((b-a)[:,:,1].min(1)>.01))),
                  delta_peak_current_A=(a-b)[:,:,28:34].max(),delta_peak_shaft_Nm=(a-b)[:,:,34:40].max()))
    export(out/"time.csv",timings)
    export(out/"control.csv",control)
    result(dict(seed=PSEED,n=PN,methods=PMETHOD,material_count=len(C_MATERIALS),driver_count=len(C_DRIVER),
                sensor="joint position and current only",requests=PN*len(PMETHOD)))

def plan():
    verify_graph("dxpress",True)
    jobs={"clock":Task("mx_dxpressureclock.py",("clock",),files=PCLK+("mx_dxpress.py",),cpu=5)}
    for i in range(0,PN,4):jobs[f"e{i}"]=Task("mx_dxpressureclock.py",(i,),("clock",))
    jobs["summary"]=Task("mx_dxpressureclock.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="clock":gather_timing(out)
    elif k=="summary":collect_clock(out)
    else:act(int(k),out)
