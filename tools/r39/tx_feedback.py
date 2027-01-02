"""Route only current causal force estimates into existing servo algorithms. No simulator state crosses online()."""
from tl_plant import (TASKS,LENGTH,CONTROL,plant,law,Causal,material,noise,system,labels,task_axis,np,
                      clip_command,step_command,play)
from mx_toshift import moved
from mx_yadirect import bound
from mx_trfit import seed,model,torch
from tm_program import score
from types import SimpleNamespace
NAMES=("hold","direct","coupled","aux","junction","exact","observed")
def init(names=NAMES):
    seed(88932)
    return {k:model(k) for k in names if k not in ("hold","observed")}
def config(r,i,j,h,shift,split):
    tr,profile,gain=material(r,i,TASKS[j],h,split)
    if shift:tr,_=moved(tr,r,i)
    return tr,profile,gain
def measurement(r,i,n,shift):
    return (2. if shift else 1.)*noise(r,i,n)
def setup(r,i,j,h,shift,split,key):
    tr,p,g=config(r,i,j,h,shift,split)
    sys=system(tr,p,r,i,2)
    sensor=(key!="hold"and j!=0)
    ctrl=law(tr,CONTROL[j],sensor=sensor,rate=.35)
    return SimpleNamespace(r=r,i=i,j=j,h=h,tr=tr,profile=p,gain=g,body=sys,policy=ctrl,
         eta=measurement(r,i,LENGTH[j],shift),reader=Causal(tr.q0,tr.task,task_axis(tr)),u=tr.q0.copy(),
         limits=(.32,.036) if j==3 else (.12,.025),mass=[],cmd=[],cost=[],hit=[],diff=[],hist=[],pred=[])
def online(ctrl,j,k,y,u,limits,mass,measured):
    # The interface called "seen" in the old control code now receives an estimate.
    # No true mass is supplied. Use the same six packet times as the static baseline.
    if j==0 and measured is not None:
        if 3<=k<9:mass.append(float(np.clip(measured/9.81,0.,.85)))
        if k>=9:
            assert len(mass)==6
            ctrl.true_mass=float(np.median(mass))
    cmd,limited,_=ctrl.act((k+1)*50,y[:6],y[6:],measured)
    cmd,hit=clip_command(cmd,u,ctrl.g.q0,*limits)
    ctrl.last=cmd.copy()
    return cmd,limited or hit
@torch.no_grad()
def infer(j,models,v,h):
    x,p,g=[torch.as_tensor(np.stack(a),dtype=torch.float32)[:,None] for a in zip(*v)]
    key=torch.full((len(x),),j,dtype=torch.long)
    q=[m(x,p,g,key,t)for m,t in zip(models,h)]
    prediction=torch.stack([a[0][:,0]for a in q]).mean(0).numpy().astype(float)
    assert np.isfinite(prediction).all()
    return prediction,[a[2]for a in q]
def rollout(cases,j,key,nets,split="dev",check=False):
    people=[setup(r,i,j,h,shift,split,key)for r,i,h,shift in cases]
    learned=key not in ("hold","observed");hs=[None]*len(nets)if learned else None
    length=LENGTH[j]
    for k in range(length):
        batch=[];received=[]
        for a in people:
            sys=a.body
            if k==2:sys.args[0][30:36]*=a.gain
            y=np.r_[sys.x[12:18],sys.x[24:30]]+a.eta[k]
            received.append(y)
            if learned:
                v=a.reader.measure(k,y,a.u,a.tr.target[50*k])
                batch.append(v)
                if check:a.hist.append(v)
        if learned:zh,hs=infer(j,nets,batch,hs)
        for l,(a,y)in enumerate(zip(people,received)):
            now=a.u.copy();a.cmd.append(now)
            force=float(zh[l,15])if learned else None
            if k+1<length and key!="observed":
                a.u,clip=online(a.policy,j,k,y,now,a.limits,a.mass,force)
            else:clip=False
            # The reference with an observed force uses only the first, pre-transition sample.
            v=a.body.step(now,a.tr.e[k*50:k*50+50])
            truth=labels(a.body,a.tr,v[:1])
            if learned:
                err=abs(zh[l]-truth)
                a.diff.append((err[15],err[:6].mean()*1000.,err[6:12].mean()*1000.))
                if check:a.pred.append(zh[l].copy())
            elif key=="observed" and k+1<length:
                a.u,clip=online(a.policy,j,k,y,now,a.limits,a.mass,float(truth[15]))
            a.cost.append(v);a.hit.append(clip)
    result=[];error=[];gap=0.
    for a,case in zip(people,cases):
        cost=score(a.tr,np.concatenate(a.cost),np.array(a.hit))
        if key=="hold"and check:
            mult=2. if case[-1]else 1.
            op=bound(play,noise=lambda *args,**kwargs:mult*noise(*args,**kwargs))
            d,y,clip=op(a.tr,a.profile,a.gain,a.r,a.i,0.,raw=True)
            np.testing.assert_array_equal(np.stack(a.cmd),d["cmd"][:length])
            gap=max(gap,float(abs(score(a.tr,y,clip)-cost).max()))
            assert gap<1.e-10
        if learned and check:
            with torch.no_grad():
                x,p,g=[torch.as_tensor(np.stack(t),dtype=torch.float32)[None] for t in zip(*a.hist)]
                role=torch.tensor([j])
                ref=torch.stack([m(x,p,g,role)[0][0]for m in nets]).mean(0).numpy()
                v=float(abs(ref-np.stack(a.pred)).max())
                assert v<.002,v
                gap=max(gap,v)
        error.append(np.mean(a.diff,0) if learned else np.zeros(3))
        result.append(cost)
    plant.robot.cache_clear()
    return np.stack(result),np.stack(error),gap
