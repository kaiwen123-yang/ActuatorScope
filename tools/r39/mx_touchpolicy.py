"""No independent force input. Fit B and then choose preparation and control from lawful histories."""
from mx_calibrate import *
from mx_tasks import rms
from mx_counts import BURDEN
import csv
import json

CSET=("feedback","update","damped")
READS=("nominal","projection","plain","compensated","masked","known_k")
SIZE=8
SOURCES=FILES+tuple(f"mx_{n}.py" for n in ("touch","calibrate","counts","train","pack","linear","belief","roll"))
SOURCES+=tuple(DIR/k/"summary/done.json"for k in ("touch","calibrate"))

def follow(tr,pref,noise_input,khat,method):
    sensors,u,arm,prior,base,oldclips=pref
    ctrl=Pad(arm.geo,method,tr.target[:,3],False,.90)
    # Correct the measurement branch only, not the inverse geometry or desired force.
    ctrl.sensor=True
    ctrl.last=prior.last.copy();ctrl.prev=prior.prev.copy()
    ctrl.fprev=prior.fprev;ctrl.I=prior.I
    stored=arm.state()
    e=tr.e
    out=[base];clips=oldclips;seen=[]
    for j in range(START//50,len(e)//50):
        q=arm.x[12:18]+noise_input[j,:6]
        i=arm.x[24:30]+noise_input[j,6:]
        depth=arm.geo.p0[2]-arm.geo.terms(q)[4][2]
        f=khat*max(depth,0.)
        a,limited,note=ctrl.act(j*50,q,i,f)
        z=arm.step(a,e[j*50:j*50+50])
        out.append(z)
        clips+=int(limited)
        seen.append([f,ctrl.estimate,khat])
    arm.restore(stored)
    return np.concatenate(out),clips,np.asarray(seen)

def cost(tr,history,clips,seen):
    z=history
    err=z[:,50]-tr.target[:,3]
    xy=np.linalg.norm(z[:,44:46]-tr.target[:,:2],axis=1)*1000
    leg=slice(2400,3800)
    row=dict(all_N=rms(err),pre_N=rms(err[:900]),first_N=rms(err[900:2400]),post_N=rms(err[leg]),
             peak_N=z[:,57].max(),post_peak_N=z[leg,57].max(),xy_mm=rms(xy),post_xy_mm=rms(xy[leg]),
             zero_ms=int(np.sum(z[leg,50]<1.e-6)),clip=clips,
             over_ms=z[:,71].sum(),estimated_F_N=rms(seen[:,0]-z[900::50,50]),
             estimated_W_N=rms(seen[:,1]-tr.e[900::50,1]))
    for name,v in (("win",z[leg]),("all",z)):
        for tag,raw,pk in (("I",v[:,24:30],v[:,59:65]),("T",v[:,32:38],v[:,65:71])):
            for key,values in (("peak",pk.max(0)),("rms",rms(raw,0))):
                for ax,x in enumerate(values):
                    row[f"{name}_{tag}{ax+1}_{key}"]=x
    return np.array([row[k] for k in KEYS])
KEYS=("all_N","pre_N","first_N","post_N","peak_N","post_peak_N","xy_mm","post_xy_mm",
      "zero_ms","clip","over_ms","estimated_F_N","estimated_W_N",*BURDEN)

def read_scale(scope):
    with np.load(verify(DIR/"calibrate/summary")/(scope+".npz"))as f:b=dict(f)
    mask=b["compensated"][:,:,0]
    np.testing.assert_array_equal(mask,np.repeat(mask[:,0:1],3,axis=1))
    vals=np.stack([900.+np.zeros_like(mask),b["projection"][:,:,1],b["plain"][:,:,1],
            b["compensated"][:,:,1],mask],-1)
    assert vals.min()>=450. and vals.max()<=1450.
    return vals

def execute(scope,start,out):
    # First the training counterfactuals; fresh is evaluated only after the policy file is signed.
    seed=SELECT if scope=="select" else FRESH
    data=read_samples(scope)
    estimates=read_scale(scope)
    rows=[]
    for i in range(start,start+SIZE):
        q0,delta,k0,mass=conf(seed,i)
        noise_mat=noise(seed,i)
        for ki,k in enumerate(test_grid(seed,i)):
            idx=i if scope=="select" else i*3+ki
            tr=schedule("pad",q0,delta,mass,"handover",k)
            pair=[schedule("pad",q0,delta,mass,s,k) for s in ("carry","handover")]
            for j in range(3):
                pref=prefix(tr,j,noise_mat)
                np.testing.assert_array_equal(pref[0],data["x"][idx,j])
                for b in ([3] if scope=="select" else range(len(READS))):
                    khat=k if b==5 else estimates[idx,j,b]
                    for c,method in enumerate(CSET):
                        values=[]
                        for rank,r in enumerate(pair):
                            y,n,v=follow(r,pref,noise_mat,khat,method)
                            if rank==0:previous=y[:2400].copy()
                            else:np.testing.assert_array_equal(previous,y[:2400])
                            values.append(cost(r,y,n,v))
                        rows.append(values)
        print(scope,i,flush=True)
    arr=np.array(rows).reshape(-1,3,1 if scope=="select" else len(READS),3,2,len(KEYS))
    assert np.isfinite(arr).all()
    save(out/"outcome.npz",values=arr)
    result(dict(scope=scope,parent=SIZE,trajectories=int(np.prod(arr.shape[:-1]))))

def features(scope):
    data=read_samples(scope)
    estimate=read_scale(scope)
    # No command after 250ms or known true load is supplied to the prefix choice.
    q=data["q0"]
    a=estimate[:,0,4]
    np.testing.assert_array_equal(data["x"][:,0,:6],data["x"][:,1,:6])
    pre=np.column_stack([a/200.,q])
    late=[np.column_stack([estimate[:,j,3]/160.,q]) for j in range(3)]
    return pre,late

def joined(scope):
    count=NSEL if scope=="select" else NEVAL
    arrays=[]
    for i in range(0,count,SIZE):
        with np.load(dep(scope+str(i))/"outcome.npz")as f:arrays.append(f["values"])
    return np.concatenate(arrays)

def nearest(a,b,labels,n=32):
    # Nominal k estimate and pose are in the same units for all methods.
    d=np.sum((a[:,None,:]-b[None,:,:])**2,-1)
    ind=np.argpartition(d,n-1,axis=1)[:,:n]
    return labels[ind].mean(1)

def lock(out):
    source=joined("select")[:,:,0]
    a,b=features("select");x,z=features("fresh")
    # Conditional post-task means resolve two release alternatives separately.
    J=source[...,0]+.10*np.maximum(source[...,4]-2.2,0.)+.1*source[...,6]
    # Identical feedback mechanisms and motions. Exposure to pressure peaks is not traded in the primary verdict.
    pre=nearest(x,a,J)
    future=np.stack([nearest(z[j],b[j],J[:,j])for j in range(3)],1)
    active=pre.mean(-1).min(-1).argmin(1)
    robust=pre.max(-1).min(-1).argmin(1)
    c=future.mean(-1).argmin(-1)
    worst=future.max(-1).argmin(-1)
    assert active.shape==robust.shape==(NEVAL*3,) and c.shape==worst.shape==(NEVAL*3,3)
    save(out/"decisions.npz",active=active,robust=robust,c=c,worst=worst,pre=pre,future=future)
    result(dict(train=NSEL,test=NEVAL,actions=np.bincount(active,minlength=3).tolist()))

def assess(out):
    values=joined("fresh")
    with np.load(dep("lock")/"decisions.npz")as file:d=dict(file)
    idx=np.arange(len(values))
    assert len(idx)==3*NEVAL
    policies={}
    zero=np.zeros_like(idx)
    for b,name in enumerate(READS):
        for c,method in enumerate(CSET):
            policies[name+"_"+method]=values[idx,0,b,c]
    for prep,v in (("passive",zero),("push",zero+1),("ease",zero+2),("active",d["active"]),("robust",d["robust"])):
        c=d["worst" if prep=="robust" else "c"][idx,v]
        for meaning,b in (("read",3),("mask",4)):
            # Fix controller type to isolate the same estimator's response content;
            # c is conditioned on read observations and thus is NOT used for masked attribution.
            policies[prep+"_feedback_"+meaning]=values[idx,v,b,0]
            policies[prep+"_damped_"+meaning]=values[idx,v,b,2]
        policies[prep+"_learned"]=values[idx,v,3,c]
    summary=[];pairs=[];probe=[]
    for suffix,arm in (("carry",0),("handover",1),("mix",None)):
        def avg(x):
            v=x.mean(1) if arm is None else x[:,arm]
            return v.reshape(NEVAL,3,*v.shape[1:]).mean(1)
        for name,a in policies.items():
            metric=avg(a).mean(0)
            summary.append(dict(suffix=suffix,policy=name,n=NEVAL,**dict(zip(KEYS[:13],metric[:13]))))
            for base in ("nominal_feedback","passive_feedback_read","passive_learned"):
                if name==base:continue
                b=policies[base]
                changed=a-b
                cost=avg(changed[:,:,0])
                inc=(changed[:,:,13:]>1.e-7).any(2)
                excess=changed[:,:,4]>1.e-7
                win=(changed[:,:,0]<-1.e-7)&~(inc|excess)
                pairs.append(dict(suffix=suffix,policy=name,base=base,n=NEVAL,diff_N=cost.mean(),
                    se=cost.std(ddof=1)/np.sqrt(NEVAL),wins=(cost< -1.e-7).sum(),
                    peak_diff_N=avg(changed[:,:,4]).mean(),post_diff_N=avg(changed[:,:,3]).mean(),
                    post_peak_N=avg(changed[:,:,5]).mean(),more=avg(inc).mean(),qualified=avg(win).mean()))
        for c in ("feedback","damped"):
            gain=lambda p:avg(policies[p+"_"+c+"_mask"][:,:,0]-policies[p+"_"+c+"_read"][:,:,0])
            for action in ("passive","push","ease","active","robust"):
                total=avg(policies["passive_"+c+"_read"][:,:,0]-policies[action+"_"+c+"_read"][:,:,0])
                physical=avg(policies["passive_"+c+"_mask"][:,:,0]-policies[action+"_"+c+"_mask"][:,:,0])
                info=gain(action)-gain("passive")
                np.testing.assert_allclose(total,physical+info,atol=1.e-12)
                probe.append(dict(suffix=suffix,controller=c,action=action,n=NEVAL,net_N=total.mean(),
                        extra_information_N=info.mean(),physical_N=physical.mean(),read_gain_N=gain(action).mean()))
    from scipy.stats import t
    for r in pairs:
        h=t.ppf(1-.025/len(pairs),NEVAL-1)*r["se"]
        r.update(low=r["diff_N"]-h,high=r["diff_N"]+h)
    export(out/"pressure.csv",summary);export(out/"pressure_pairs.csv",pairs);export(out/"pressure_info.csv",probe)
    result(dict(comparisons=len(pairs),test_parents=NEVAL,select=NSEL,readings=len(READS),policies=len(policies),
                legs=int(np.prod(values.shape[:-1]))))

def plan():
    verify_graph("calibrate",True)
    jobs={f"select{i}":Task("mx_touchpolicy.py",("select",i),files=SOURCES) for i in range(0,NSEL,SIZE)}
    select=tuple(jobs)
    jobs["lock"]=Task("mx_touchpolicy.py",("lock",),select)
    for i in range(0,NEVAL,SIZE):
        jobs[f"fresh{i}"]=Task("mx_touchpolicy.py",("fresh",i),("lock",))
    jobs["summary"]=Task("mx_touchpolicy.py",("score",),tuple(k for k in jobs if k not in select))
    return jobs

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="lock":lock(out)
    elif sys.argv[1]=="score":assess(out)
    else:execute(sys.argv[1],int(sys.argv[2]),out)
