"""Replay archived wires without optimization; estimate the observed posture and lever-arm excursion."""
from mx_ylexec import POP,tag,LABELS,POL,sw_sample,plant,DIR,verify,dep,Task,Path,result,os,sys,json,np
from mx_yaports import readings,cost
from zs_basis import IDX
from mx_flow import TOP
from zk_io import init_world
from qx_stats import export
from mx_ylgrade import bootstrap,groups
from dx_contactctl import joint_contact
MODES=("coarse","equal")
N=6
FILES=("mx_ywposture.py","mx_ylexec.py","mx_ylgrade.py","mx_yaports.py","mx_core.py","zk_io.py",
       "jx_episode.py","dx_temporal.py","dx_contactctl.py","qx_stats.py",TOP/"experiments/r39/yw_posture.md",
       DIR/"ylgrade/summary/done.json")
def mechanics(geo,hold,alt):
    # End of every command period within the controlled part of the slide.
    ids=np.arange(5,21)*50+49
    q0=hold[ids,12:18];q=alt[ids,12:18]
    def forward(a):
        t=[geo.terms(u)for u in a]
        return np.stack([v[3]for v in t]),np.stack([v[4]for v in t])
    J,p=forward(q0);K,f=forward(q)
    G=np.eye(6)-np.linalg.pinv(J,rcond=1.e-9)@J
    dq=q-q0
    apply=lambda A,v:np.einsum("sij,sj->si",A,v)
    null=apply(G,dq);task=dq-null
    Z,z=forward(q0+null)
    lever=lambda d:abs(d[:,2]).max(1)
    norm=lambda x:np.linalg.norm(x,axis=1)
    rms=lambda x:np.sqrt((x*x).mean())
    diff=lever(K)-lever(J);component=lever(Z)-lever(J)
    # Kinematic geometry is computed from a permitted prior; compare it to the logged positions.
    geom=max(abs(f-alt[ids,44:47]).max(),abs(p-hold[ids,44:47]).max())
    projection=max(abs(J@G).max(),abs(np.trace(G,axis1=1,axis2=2)-3.).max())
    assert projection<1.e-8 and geom<1.e-6,(projection,geom)
    work=lambda v:float(np.mean(np.sum(v*v,axis=1)))
    power=work(dq);a=work(null);b=work(task)
    assert abs(a+b-power)<1.e-14
    return dict(angular_mrad=1000.*np.sqrt(power),null_mrad=1000.*np.sqrt(a),task_mrad=1000.*np.sqrt(b),
      max_joint_mrad=1000.*abs(dq).max(),relative_energy=a/max(power,1.e-24),total_power=power,null_power=a,
      motion_um=1.e6*rms(norm(f-p)),linear_error_um=1.e6*rms(norm(f-p-apply(J,dq))),null_drift_um=1.e6*rms(norm(z-p)),
      lever_mm=1000.*lever(J).mean(),lever_change_um=1.e6*diff.mean(),lever_abs_um=1.e6*abs(diff).mean(),
      posture_change_um=1.e6*component.mean(),posture_abs_um=1.e6*abs(component).mean(),
      posture_peak_um=1.e6*abs(component).max(),fractional_change_pct=100.*np.mean(abs(component)/np.maximum(1.e-9,lever(J)))),[geom,projection]
def case(r,i):
    s=sw_sample(r,i);geo=s[0]["geo"];req=s[0]["ref"]["request"]
    with np.load(verify(DIR/"ylexec"/tag(r,i))/"control.npz")as f:
        y=f["y"];hold=f["hold"];change=f["changed"]
    checks=[];values=[]
    for h in range(3):
        for t,(rep,den)in enumerate(((0,2),(0,4),(1,2),(1,4))):
            env=init_world(s,r,i,den,rep);u=hold[h,t]
            try:
                v=np.vstack([env.advance(k,c)for k,c in enumerate(u[:25])])
                prior=readings(v,req[:1250],u[:25]);initial=env.o.state()
                assert not env.c.get("dynamic",False)
                for axis in ("kp","kt"):
                    arr=env.c[axis][25:64]
                    assert np.array_equal(arr,np.broadcast_to(arr[0],arr.shape))
                def play(issued):
                    env.o.restore(initial)
                    z=env.o.step(np.repeat(issued,50,axis=0),env.c["env"][1250:3200])
                    b=readings(z,req[1250:],issued)
                    return z,cost(b,prior,z[1650:,50].max())
                base,q=play(u[25:]);gap=float(abs(q-y[h,t,0,IDX]).max())
                items=[]
                for k in MODES:
                    d=change[h,t,POL.index(k)].astype(float);assert not d[:5].any()
                    z,c=play(u[25:]+d)
                    error=float(abs(c-y[h,t,LABELS.index(k),IDX]).max())
                    data,b=mechanics(geo,base,z)
                    checks.append([gap,error,*b]);items.append(data)
                values.append(items)
            finally:env.reset_parameters()
    plant.robot.cache_clear()
    m=np.asarray(checks);assert len(m)==24 and np.isfinite(m).all() and m[:,0].max()<1.e-7
    vec=np.array([[[v[f]for f in items[0]]for v in a]for a in values])
    assert np.isfinite(vec).all()
    return tuple(items[0]),vec.mean(0),m.max(0)
def blocks():return list(range(0,len(POP),N))
def name(j):return "b"+str(j)
def plan():
    q={name(j):Task("mx_ywposture.py",(j,),files=FILES+tuple(DIR/"ylexec"/tag(r,i)/"done.json"for r,i in POP[j:j+N]))for j in blocks()}
    q["summary"]=Task("mx_ywposture.py",("summary",),tuple(q));return q
def report(out):
    z=[dep(name(j))for j in blocks()]
    features=json.loads((z[0]/"result.json").read_text())["headers"]
    X=np.concatenate([np.load(p/"pose.npz")["x"]for p in z])
    err=np.concatenate([np.load(p/"pose.npz")["err"]for p in z]).max(0)
    vals=[];paired=[]
    for g,I in groups(POP):
        for i,k in enumerate(MODES):
            for f,v in enumerate(features):
                x=X[I,i,f]
                vals.append(dict(group=g,method=k,n=len(x),metric=v,mean=x.mean(),median=np.median(x),p95=np.quantile(x,.95),maximum=x.max()))
        if g not in ("all","new_family","fit_family"):continue
        D=X[:,0]-X[:,1];ci=bootstrap(D,I,68438)
        for j,k in enumerate(features):
            paired.append(dict(group=g,metric=k,method=MODES[0],reference=MODES[1],n=len(I),delta=D[I,j].mean(),low=ci[0,j],high=ci[1,j]))
    export(out/"posture.csv",vals);export(out/"paired.csv",paired)
    result(dict(n=len(X),controls=len(MODES),cells=12*len(POP),replays=3*12*len(POP),checks=2*12*len(POP),
      origin=err[0],from_float=err[1],position=err[2],projection=err[3],share=(X[:,:,features.index("null_power")].sum(0)/
         X[:,:,features.index("total_power")].sum(0)).tolist()))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:
        j=int(sys.argv[1]);a=[case(*p)for p in POP[j:j+N]]
        np.savez(out/"pose.npz",x=np.stack([v[1]for v in a]),err=np.stack([v[2]for v in a]))
        result(dict(j=j,headers=a[0][0],n=N))
