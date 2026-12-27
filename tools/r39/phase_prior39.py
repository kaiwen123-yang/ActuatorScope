"""Audit information use and current state after the second lock, without reading 20-step future outcomes."""
from base39 import *
from jobs39 import job,run
import phase_policy39 as rule
from phase_policy39 import pred,train,sim,data,CHOICES,FIRST,AFTER,CASES,MEMBERS,TEST,CONDITIONS,R,d
STATIC=[Path(q.__file__)for q in (rule,pred,train,sim,data)]
LOCK=R/"phase_prior_check.json"


def source():
    return {**rule.source(),**signed(__file__,*STATIC)}


def run_counts():
    assert read(AFTER)["first"]==sha(FIRST)
    rows=[]
    sensors=[]
    for name in CASES:
        for k in TEST:
            plans=rule.before(k,name)
            v=plans["arrival"]
            n=len(v["choice"])
            r=np.arange(n)
            assert n==512
            active,direct=v["choice"][:,:2].T
            change=active!=direct
            assert np.array_equal(change,v["benefit"]>rule.LIMIT)
            assert (v["informed"][r,active]>=v["informed"][r,direct]-1.e-12).all()
            plate=dict(version=name,group=k,program=d.KINDS[k],parents=n)
            rows.append(dict(**plate,different=int(change.sum()),active=int((active!=0).sum()),
                direct=int((direct!=0).sum()),information=int(v["choice"][0,3]),predicted=v["benefit"].mean(),
                used_predicted=(v["informed"][r,active]-v["informed"][r,direct]).mean(),
                **{"active_"+str(i):int((active==i).sum())for i in range(7)},
                **{"direct_"+str(i):int((direct==i).sum())for i in range(7)}))
            forecast=pred.get(k,name,"arrival")
            for c in CONDITIONS:
                post=rule.after(k,name,c)["arrival"]
                real=sim.prefix(k,name,c,False)
                z=data.plant(k,name,c)["z"]
                if c=="late":
                    np.testing.assert_array_equal(post["mass"][:,:,0],post["mass"][:,:,1])
                for j,m in enumerate(CHOICES):
                    p=v["choice"][:,j]
                    w=post["mass"][r,p]
                    assert (w>0).all()and(w<1).all()
                    p0=forecast["end"][r,p,:,2].astype(float)
                    target=real["end"][r,p,:,2]
                    def angle(prob):
                        return np.mean(abs(p0[:,:1]+prob*(p0[:,1:]-p0[:,:1])-target))*1000.
                    delay=name=="delay"
                    lo,hi=pred.DELAY if delay else pred.LOADS
                    which=np.where(z[...,16]<=168,z[...,22 if delay else 15],z[...,6 if delay else 0])
                    def parameter(prob):
                        return np.mean(abs(lo+prob*(hi-lo)-which))
                    sample=real["sensor"][r,p]
                    linked=(sample[:,0]==sample[:,1]).all(axis=(1,2))
                    np.testing.assert_array_equal(w[linked,0],w[linked,1])
                    mass=w-np.array([0.,1.])
                    brier=(mass**2).mean()
                    if c in ("late","none"):
                        assert brier>=.25-1.e-12 and linked.all()
                    pred2=post["selected"][r,p]
                    masked=v["masked"][r,p,:,None]
                    sensors.append(dict(**plate,case=c,policy=m,coincident=int(linked.sum()),
                        class_brier=brier if c!="none"else "",
                        class_error=(np.mean((w[:,0]>.5)+(w[:,0]==.5)*.5)+
                                    np.mean((w[:,1]<.5)+(w[:,1]==.5)*.5))*.5 if c!="none"else "",
                        shift_posterior=abs(w-.5).mean(),changed=(pred2!=masked).any(2).mean(),
                        prior_angle_mrad=angle(.5),after_angle_mrad=angle(w),
                        unit="ms"if delay else"kg m^2",prior_parameter=parameter(.5),after_parameter=parameter(w)))
    totals=[]
    for name in CASES:
        for c in CONDITIONS:
            for m in CHOICES:
                v=[x for x in sensors if x["version"]==name and x["case"]==c and x["policy"]==m]
                assert len(v)==8
                z={k:np.mean([u[k]for u in v]) if v[0][k]!=""else ""for k in list(v[0])[7:]if k!="unit"}
                totals.append(dict(version=name,case=c,policy=m,parents=4096,coincident=sum(x["coincident"]for x in v),
                                   unit=v[0]["unit"],**z))
    for key,q in (("choices",rows),("sensors",sensors),("posterior",totals)):
        export(R/f"phase_{key}.csv",q)
    write(LOCK,dict(source=source(),first=sha(FIRST),response=sha(AFTER),observed=sha(sim.RECEIVED),
          conditions=len(totals),groups=len(rows),parents=4096))
    print(len(rows),len(sensors),len(totals),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="counts":
        run_counts()
    else:
        items=[job("reception",["phase_prior39.py","counts"],[LOCK,*[R/f"phase_{k}.csv"for k in
                      ("choices","sensors","posterior")]],sources=STATIC,inputs=[FIRST,AFTER,sim.RECEIVED,pred.LOCK])]
        run("phaseprior",items,dict(cpu=1,gpu=1),check="--check"in sys.argv)
