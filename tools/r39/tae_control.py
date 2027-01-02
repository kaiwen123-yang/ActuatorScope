"""Move within the already executable braking family. Ask which movement provides downstream authority."""
from tae_information import *
from taa_control import belief,network,front,plant,material,context,passage,pack
from tq_control import later,recovery
from tt_repair import infer
from tn_solver import simulate,positions
from ty_forecast import coefficients,load_z
from tm_program import score
from time import perf_counter
from types import SimpleNamespace
ACTIONS=("wait","standard","seek","reverse","sham","small")
READ=("masked","seen")
LABELS=("hold",*(k+"_"+r for k in ACTIONS for r in READ),
       "tracking","tracking_masked","active","active_masked")
def restricted_baseline(d,co,nets,mode="partial"):
    b,x=belief(d,co,nets,steps=1,mode=mode)
    worlds=[geometry(d,p,co,FIRST)for p,s in b]
    return b,worlds
def impulses(d,co,b,worlds):
    obj=design(d,co,b[1],2)
    g,params,eta=gradient(d,co,obj,worlds[0]["B"])
    # A fixed, task-independent perturbation in the same active command coefficient space.
    rnd=np.random.default_rng(95801).normal(size=48)
    active=(worlds[0]["B"][:OBSERVE]!=0.).any(0)
    rnd[~np.repeat(active,6)]=0.
    rnd-=g*(rnd@g)/max(1.e-12,g@g)
    blank=np.zeros_like(d.cmd)
    first=[blank];cert=[np.zeros(7)]
    for ray,force in ((g,0.),(g,1.5),(g,-1.5),(rnd,1.5)):
        delta,info=propose(d,co,worlds,ray,force)
        first.append(delta);cert.append(info)
    first.append(.36*first[1]);cert.append(cert[1].copy())
    reports=[];progress=[]
    for j,u in enumerate(first):
        preds=[]
        for w in worlds:
            z=simulate(w["par"],co,d.cmd+u,d.goal)
            assert abs(z["U"]-d.cmd-u).max()<1.e-10
            preds.append(positions(d,z)-w["y"])
        preds=np.stack(preds)
        gain=float(-preds[:,0].max())
        accepted=np.max(preds[:,1:])<=1.e-7 and (gain>1.e-7 or not u.any())
        info=information(d,co,obj,d.cmd+u)
        progress.append(max(gain,0.) if accepted else -np.inf)
        reports.append([int(accepted),gain,float(abs(u).max()),*info,np.linalg.norm(g),obj["old"],obj["task"],
                      float((u[:OBSERVE]**2).sum()),float(preds[:,1:].max())])
    reports=np.array(reports)
    standard=int(np.argmax(progress));floor=.8*progress[standard]
    feasible=[j for j,v in enumerate(progress)if v>=floor and (v>0. or j==standard)]
    selected=max(feasible,key=lambda j:(reports[j,3],progress[j],-j))
    return np.stack(first),np.stack(cert),reports,np.array([standard,selected]),obj
def revise(d,co,base,old,seeing):
    # Same one-step proximal update with matched available data, fixed future plan in both arms.
    bank=[infer(d,co,None,m,old[j][1]["z"],1)for j,m in enumerate((0,2))]
    op=bound(recovery,START=UPDATE)
    return op(d,base,co,[p for p,x in bank]),bank
def response(d,co,bank,actual):
    # Use only the action sequence that would be committed. Estimates at 24 and 30 and later forecasts.
    p,meta=bank[1]
    pred=forecast_native(p,co,schedule_open(actual),0,refresh=3,traces=True)
    v=pred["tr"][::50]
    torque=v[:,42:48];f=load_z(v,p[108],coefficients(co))
    return np.column_stack((v[OBSERVE:,12:30],torque[OBSERVE:],f[OBSERVE:])),meta["z"]
def batch(r,i,h,den,rep,nets,group="dev",mode="partial"):
    tr,pr,gain=material(r,i,"brake",h,group)
    d,co=context(r,i,h,den,rep=rep,case=group,cut=CUT)
    t=perf_counter()
    b,worlds=restricted_baseline(d,co,nets,mode)
    moves,cert,info,choice,obj=impulses(d,co,b,worlds)
    duration=perf_counter()-t
    history=[];wave=[];record=[];pred=[];vectors=[];spent=[]
    for u in moves:
        obs=passage(tr,pr,gain,r,i,den,rep,d.cmd+u,OBSERVE)
        history.append(obs["obs"])
        seen=later(d,obs,u);off=SimpleNamespace(**dict(vars(d),cmd=d.cmd+u))
        for j,ctx in enumerate((off,seen)):
            t=perf_counter()
            (v,test),bank=revise(ctx,co,d.cmd,b,j)
            spent.append(perf_counter()-t)
            assert not v[:UPDATE].any()
            total=u+v
            forecast,z=response(d,co,bank,d.cmd+total)
            wave.append(total);record.append(test);pred.append(forecast);vectors.append(z)
    w=np.stack(wave)
    assert not w[:,:FIRST].any() and abs(w).max()<.001500001
    assert abs(np.diff(d.cmd+w,axis=1)).max()<.025000001 and abs(d.cmd+w-d.q).max()<.120000001
    np.testing.assert_array_equal(w[::2,:UPDATE],w[1::2,:UPDATE])
    return dict(wire=w,base=d.cmd,prefix=np.stack(history),pred=np.stack(pred),parameters=np.stack(vectors),
                choice=choice,report=info,cert=cert,late=np.stack(record),times=np.r_[duration,spent])
def execute(r,i,h,den,rep,z,group="dev"):
    from tn_arm import system,noise
    tr,pr,gain=material(r,i,"brake",h,group)
    sys=system(tr,pr,r,i,den);base=z["base"]
    kp=sys.args[0][30:36].copy()
    warm=sys.step(np.repeat(base[:2],50,0),tr.e[:100])
    sys.args[0][30:36]=kp*gain
    early=sys.step(np.repeat(base[2:FIRST],50,0),tr.e[100:50*FIRST])
    snap=sys.state();eta=noise(r,i,48,rep,after=15)
    rows=[];errors=[];gap=0.;cache={};safety=[]
    for j,u in enumerate([base,*list(base+z["wire"])]):
        key=u.tobytes()
        if key not in cache:
            sys.restore(snap)
            tail=sys.step(np.repeat(u[FIRST:],50,0),tr.e[50*FIRST:])
            v=np.vstack((warm,early,tail))
            y=score(tr,v,np.zeros(48))[:-1]
            observed=v[:1250:50,np.r_[12:18,24:30]]+eta[:25]
            sample=v[OBSERVE*50::50];future=np.column_stack((sample[:,12:30],sample[:,32:38],-sample[:,89]))
            # Earliest possible unavoidable peak relative to hold's complete joint envelope.
            cache[key]=(y,observed,future,v[:UPDATE*50,59:71].max(0))
        y,x,fut,prefix_peak=cache[key]
        rows.append(y)
        if not j:continue
        target=z["prefix"][(j-1)//2]
        gap=max(gap,float(abs(x-target).max()))
        err=z["pred"][j-1]-fut
        zz=z["parameters"][j-1]
        gain_est=np.mean(abs(1.+.18*zz[1:7]-(1.+tr.delta[0])*gain))*100.
        def measure(e):
            return np.r_[1000.*abs(e[...,:6]).mean(),1000.*abs(e[...,6:12]).mean(),1000.*abs(e[...,12:18]).mean(),
                         1000.*abs(e[...,18:24]).mean(),abs(e[...,24]).mean()]
        errors.append(np.r_[gain_est,measure(err[0]),measure(err[6:])])
        safety.append([int((prefix_peak>rows[0][18:30]+1.e-7).any()),int((prefix_peak>1.05*rows[0][18:30]+1.e-7).any())])
    assert gap<1.e-12,gap
    q=np.stack(rows);e=np.stack(errors);s=np.stack(safety)
    sel=np.array([2*j+b for j in z["choice"]for b in (1,0)])
    full=np.concatenate((q,q[sel+1]))
    return full,np.concatenate((e,e[sel])),np.concatenate((s,s[sel])),len(cache),gap
