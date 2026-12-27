"""Keep unchanged feedback, indistinguishable torque, calibration effort and absolute-cap risk distinct."""
from base39 import *
from scipy.stats import t as student
from collections import defaultdict
import scale_data39 as d
import scale_decide39 as plan
import scale_execute39 as act
from scale_decide39 import G,TEST,PILOT,SPEC,SCALES,METHODS,CASES,CAPS,EPS

R=G/"report"
CHECKS=("middle","low","high","hold400","true")
PRIMARY=("ext_mae_Nm","shaft_rms_Nm","over","qualified_mrad","gain_mrad")
SCOPES=("endpoints","interior")
TABLES=("calibration","absolute","budget","opportunity","scales","forecast","paired","integrity")


def source():
    return {**act.source(),**signed(__file__)}


def rms(x):
    return np.sqrt(np.mean(x*x,axis=(-2,-1)))


def mean(q,mask):
    return float(q[mask].mean())if mask.any()else ""


def summary(a):
    return {k:float(v.mean())for k,v in a.items()}


def calibration(tag):
    r=d.read_anchor(tag)
    arm=d.read_anchor(tag,True)["energy"]
    ratios=d.estimate(r["reading"])
    np.testing.assert_array_equal(ratios,r["estimate"])
    out=[]
    for j,s in enumerate(SCALES):
      for k,name in enumerate(d.CONDITIONS):
        for t,(end,width) in enumerate(d.WINDOWS):
            point,raw,signal=ratios[:,j,k,t].T
            ok=signal>0.
            g=arm[:,j,k,:,t]
            out.append(dict(group=tag,driver=d.KINDS[tag],family=SPEC[tag][3],scale=s,probe=name,at=end,
                averaged=width,seconds_both=.04*end,parents=len(signal),
                average=point.mean(),mae=abs(point-s).mean(),rms=np.mean((point-s)**2)**.5,
                nonpositive=int((~ok).sum()),below=int((ok&(raw<1.)).sum()),above=int((ok&(raw>2.)).sum()),
                raw_mae=mean(abs(raw-s),ok),slope_mean=(signal*s/(2.*d.WIDTH)).mean(),
                excess_bias=point.mean()-s,
                current_max_A=g[...,0].max(),current_rms_A=np.sqrt((g[...,1]**2).mean(1)).mean(),
                shaft_max_Nm=g[...,2].max(),shaft_rms_Nm=np.sqrt((g[...,3]**2).mean(1)).mean(),
                current_square_A2s=g[...,4].sum(1).mean()))
    return out


def task(tag):
    arm=d.get(tag,True)
    truth=act.get(tag)
    c=truth["price"]
    rows=len(arm["z"])
    goal=c[...,0]
    gain=goal[:,:,:1]-goal
    increase=c[...,1:]-c[:,:,:1,1:]
    eligible=(increase<=EPS).all(-1)
    exact=(increase<=0.).all(-1)
    np.testing.assert_array_equal(exact[:,0],exact[:,1])
    np.testing.assert_array_equal(gain[:,0],gain[:,1])
    valid=c[...,11,None]<=CAPS
    qualified=np.where(valid&eligible[...,None],gain[...,None],0.)
    best=qualified.max(2)
    true_ext=arm["z"][:,23,None]*SCALES
    physical=truth["time"]
    paired=physical[:,1]-physical[:,0]
    effect=lambda z:z[:,:,1:]-z[:,:,:1]
    limit_ext=abs(true_ext[:,0]-true_ext[:,1])*.5
    low_tau=.5*rms(paired[...,1])
    low_delta=.5*rms((effect(physical)[:,1]-effect(physical)[:,0])[...,1])
    result=defaultdict(list)
    result["calibration"]=calibration(tag)
    identify=dict(group=tag,driver=d.KINDS[tag],family=SPEC[tag][3],parents=rows)
    rates=read(act.files(tag)[1])["rates"]
    for j,item in enumerate(rates):
        result["integrity"].append(dict(**identify,scale=SCALES[j],**item))
    for j,cap in enumerate(CAPS):
        first=best[:,:2,j].mean(1)
        match=qualified[:,:2,:,j].mean(1).max(1)
        gap=first-match
        assert gap.min()>=-1.e-10
        result["opportunity"].append(dict(**identify,cap_Nm=cap,current_lower_bound_Nm=limit_ext.mean(),
            shaft_lower_bound_Nm=low_tau.mean(),action_lower_bound_Nm=low_delta.mean(),
            pairs=rows*17,rel0_changed=int(np.sum(exact[:,0]!=exact[:,1])),
            relEPS_changed=int(np.sum(eligible[:,0]!=eligible[:,1])),
            cap_changed=int(np.sum(valid[:,0,:,j]!=valid[:,1,:,j])),
            separate_mrad=first.mean(),shared_mrad=match.mean(),information_mrad=gap.mean(),
            unique_required=int((gap>1.e-10).sum())))
    contrasts={}
    for m in METHODS:
        stored=plan.fetch(tag,m)
        for field,value in plan.choose(stored["price"],stored["unit"]).items():
            np.testing.assert_array_equal(stored[field],value)
        nominal=stored["motion"].astype("d")
        z=stored["state"].astype("d")
        np.testing.assert_array_equal(nominal[:,0],nominal[:,1])
        for k,case in enumerate(CASES):
            est=stored["unit"][:,:,k]
            shaft=nominal[...,1]*est[...,None,None]
            ext=abs(est*z[...,3]-true_ext)
            tau_err=rms(shaft-physical[...,1])
            tau_act=rms(effect(shaft)-effect(physical[...,1]))
            forecasts=dict(ext_mae_Nm=ext,shaft_rms_Nm=tau_err,action_rms_Nm=tau_act,
                    load_state_mrad=1000.*abs(z[...,0]-arm["state"][...,2]),
                    velocity_state=abs(z[...,1]-arm["state"][...,3]),
                    current_state_A=abs(z[...,2]-arm["state"][...,4]),
                    load_rms_mrad=1000.*rms(nominal[...,0]-physical[...,0]),
                    current_rms_A=rms(nominal[...,2]-physical[...,2]),
                    scale_mae=abs(est-SCALES[None]))
            if k<3:
                for observed,theory in ((ext,limit_ext),(tau_err,low_tau),(tau_act,low_delta)):
                    assert np.all(observed[:,:2].mean(1)>=theory-1.e-10)
            for scope,part in zip(SCOPES,(slice(2),slice(2,3)),strict=True):
                result["forecast"].append(dict(**identify,method=m,case=case,scope=scope,
                        **summary({k:a[:,part]for k,a in forecasts.items()})))
            for j,cap in enumerate(CAPS):
                pick=stored["choice"][:,:,k,j]
                ok=stored["predicted_ok"][:,:,k,j]
                pos=np.arange(rows)[:,None],np.arange(3)[None],pick
                over=~valid[...,j][pos]
                bad=~eligible[pos]
                active=truth["action"][pos]
                no=pick==0
                value=qualified[...,j][pos]
                assert (value<=best[...,j]+1.e-10).all()
                metrics=dict(gain_mrad=gain[pos],qualified_mrad=value,
                    over=over,nominal_over=~ok,missed=ok&over,extra_bad=bad,actual_changed=active,
                    lost_mrad=best[...,j]-value,fallback=no,unsafe_fallback=over&no,
                    changed_and_over=over&active,baseline_over=~valid[:,:,0,j],
                    increase_Nm=c[...,11][pos]-c[:,:,0,11],additional_over=over&valid[:,:,0,j],
                    excess_Nm=np.maximum(0.,c[...,11][pos]-cap))
                for scope,part in zip(SCOPES,(slice(2),slice(2,3)),strict=True):
                    result["absolute"].append(dict(**identify,method=m,case=case,cap_Nm=cap,scope=scope,
                         **summary({name:a[:,part]for name,a in metrics.items()})))
                if m=="joint"and cap==1.:
                    whole={**forecasts,**metrics}
                    contrasts[case]=np.column_stack([whole[k][:,:2].mean(1)for k in PRIMARY])
                    for r,s in enumerate(SCALES):
                        result["scales"].append(dict(**identify,case=case,scale=s,
                                  **summary({k:v[:,r]for k,v in whole.items()})))
    return result,contrasts


def totals(pilot):
    tags=(PILOT,)if pilot else TEST
    data=defaultdict(list)
    pairs=[]
    for tag in tags:
        report,contrasts=task(tag)
        for name,rows in report.items():
            data[name].extend(rows)
        pairs.append(contrasts)
        print(tag,"scored",flush=True)
    for key in CHECKS:
        v=np.stack([item["osc400"]-item[key]for item in pairs])
        k,n,_=v.shape
        assert (k,n)==((1,64)if pilot else (8,512))
        center=v.mean((0,1))
        error=np.sqrt(v.var(1,ddof=1).sum(0)/n)/k
        margin=error*student.isf(.025/25.,n-1)
        for j,name in enumerate(PRIMARY):
            data["paired"].append(dict(model="joint",cap_Nm=1.,first="osc400",versus=key,
                groups=k,parents=k*n,metric=name,estimate=center[j],
                lower=center[j]-margin[j],upper=center[j]+margin[j],family=25,degenerate=int(margin[j]==0.)))
    for name in ("absolute","forecast"):
        groups=defaultdict(list)
        fields=("method","case","scope")+(("cap_Nm",)if name=="absolute"else ())
        for r in data[name]:
            groups[tuple(r[k]for k in fields)].append(r)
        for key,rows in groups.items():
            val={k:np.mean([v[k]for v in rows])for k in rows[0]
                   if k not in ("group","family","driver","parents",*fields)}
            val.update(cap_Nm=rows[0].get("cap_Nm",""),table=name,method=key[0],case=key[1],scope=key[2],
                       groups=len(rows),parents=sum(v["parents"]for v in rows))
            data["budget"].append(val)
    keys=sorted(set().union(*(r.keys()for r in data["budget"])))
    head=["table","method","case","scope","cap_Nm","parents","groups"]
    data["budget"]=[{k:r.get(k,"")for k in [*head,*[v for v in keys if v not in head]]}for r in data["budget"]]
    assert set(data)==set(TABLES)
    prefix="pilot_scale" if pilot else "scale"
    manifest={}
    for key in TABLES:
        file=R/f"{prefix}_{key}.csv"
        export(file,data[key])
        manifest[key]=dict(records=len(data[key]),sha=sha(file),bytes=file.stat().st_size)
    write(R/f"{prefix}_check.json",dict(roots=len(tags),parents=sum(SPEC[k][1]for k in tags),
        forecast_lock=None if pilot else sha(plan.LOCK),source=source(),tables=manifest,
        sim_episodes=sum(read(act.files(tag)[1])["cases"]for tag in tags)))
    print("tables",{k:r["records"]for k,r in manifest.items()},flush=True)


if __name__=="__main__":
    assert sys.argv[1]in ("pilot","full")
    totals(sys.argv[1]=="pilot")
