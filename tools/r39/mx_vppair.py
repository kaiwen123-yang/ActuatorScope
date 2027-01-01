"""Corrected late/rolling indices 3/2 for both prefix assertions. Reconstruct the arrived prefix, predict a fixed trajectory pair, then compare with independent nonlinear replays."""
from vd_run import *
from vd_world import world_set,simulate,cost,PEAK
from vb_signal import sense
from mx_vbfit import infer
from zk_io import controller,init_world,envelope_fit
from scipy.stats import binomtest
SET=("zero","first","central","mean","physical","gru","single","worst")
M=("paired","physical","gru","single")
# Values match the virtual 31-output suffix convention, with whole-episode peak competition.
def actual(v,goal):
    e=v[1650:,50]-goal[1650:,3]
    p=np.linalg.norm(v[1650:,44:46]-goal[1650:,:2],axis=1)*1000.
    rms=lambda q:np.sqrt(np.mean(q*q,0))
    return np.r_[rms(e),rms(e[:650]),rms(p),rms(p[:650]),v[:,57].max(),v[2900:,50].max(),
            rms(v[1650:,24:30]),rms(v[1650:,32:38]),v[:,59:71].max(0)]
def predictions(a,hist,b,z0,z1):
    x=np.stack(hist);assert x.shape==(33,178)
    z=x[:,53:66];past=np.r_[abs(z[:,0]).max(),abs(x[:,35:41]).max(0),abs(z[:,7:]).max(0)]
    runs=[];derivative=[];err=0.
    for mode in M:
        if mode=="physical":
            mu=np.zeros(91);sd=mu.copy()
            mat=envelope_fit(a.ref["nominal"],a.ref["nominal"]-x[:,5]*.001,x[:,6],x[:,53],"observer_pair")["model"]
        else:
            v,t,_=infer(x[None],b[mode]);mu=v[0,-1];sd=t[0,-1];mat=None
        worlds=world_set(a,32,mu,sd,mat,mode)
        B=worlds[0]["basis"]
        alpha=np.linalg.lstsq(B,z1-z0,rcond=None)[0]
        err=max(err,float(abs(B@alpha-(z1-z0)).max()))
        scores=[]
        for w in worlds:
            y,g=cost(simulate(w,z0,mode=="paired"),past)
            y1=cost(simulate(w,z1),past)[0]
            scores.append(np.stack((y[:30],y1[:30])))
            if mode=="paired":derivative.append(g@alpha.ravel())
        runs.append(np.stack(scores))
    assert err<1.e-10
    full=np.stack(runs);d=full[:,:,1]-full[:,:,0]
    return np.stack([d[0,0]*0,np.mean(derivative,0),d[0,0],*d.mean(1),d[0].max(0)]),full[0],err
def test(r,i,b):
    m,weights,nets=b;s=sw_sample(r,i);a=[];error=0.;replay=0.;count=0
    with np.load(verify(DIR/"vdmain"/tag(r,i))/"live.npz")as file:inputs=dict(file)
    for h,w in enumerate(weights):
        for rep in (0,1):
            wire,plan=[inputs[k][h,rep*2,[3,2]]for k in ("wire","z")]
            assert np.array_equal(wire[0,:38],wire[1,:38])and np.array_equal(plan[0,:38],plan[1,:38])
            active=bool(abs(plan[0]-plan[1]).max()>1.e-10)
            if not active:
                assert np.array_equal(wire[0],wire[1])
                continue
            count+=1;actor=controller(s,m,w[0],geometry=False);env=init_world(s,r,i,2,rep)
            prefix=[];obs=[]
            try:
                for k in range(33):
                    y=env.sensed(k)
                    if not k:actor.start_step(y,s[0]["d"]["m0"],s[3])
                    actor.ctrl.pi.committed=wire[0,k].copy()
                    u=actor.step(k,y)[0]
                    obs.append(sense(actor,k,y,u));prefix.append(env.advance(k,u))
                np.testing.assert_array_equal(np.stack(obs)[:,53],inputs["estimate"][h,rep*2,2,:33])
                np.testing.assert_array_equal(inputs["estimate"][h,rep*2,2,:33],inputs["estimate"][h,rep*2,3,:33])
                forecasts,paired,gap=predictions(actor,obs,nets,plan[0,33:],plan[1,33:])
                state=env.o.state();true=[]
                for j in range(2):
                    env.o.restore(state)
                    logs=list(prefix)
                    for k in range(33,64):logs.append(env.advance(k,wire[j,k]))
                    v=np.vstack(logs)
                    replay=max(replay,float(abs(v[::50,50]-inputs["truth"][h,rep*2,3-j]).max()))
                    true.append(actual(v,actor.ref["request"]))
            finally:env.reset_parameters()
            a.append(dict(h=h,rep=rep,pred=forecasts,pair=paired,actual=np.stack(true),size=abs(plan[0]-plan[1]).max()))
            error=max(error,gap)
    plant.robot.cache_clear()
    assert replay<1.e-8
    return a,dict(i=i,r=r,active=count,wire=error,physical=replay)
def plan():
    f=FILES+("mx_vppair.py","mx_vdmain.py","mx_vfpaired.py",TOP/"experiments/r39/vp_test.md",DIR/"vorecheck/summary/done.json",DIR/"vdmain/summary/done.json")
    q={tag(r,i):Task("mx_vppair.py",(r,i),files=f+(DIR/"vdmain"/tag(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_vppair.py",("summary",),tuple(q));return q
def summarize(out):
    records=[];parts=[];parents=[]
    for p,(r,i)in enumerate(POP):
        a=dep(tag(r,i));v=json.loads((a/"result.json").read_text());records.append(v)
        if v["active"]:
            parents.extend([p]*v["active"]);parts.append(dict(np.load(a/"trial.npz")))
    d={k:np.concatenate([x[k]for x in parts])for k in parts[0]};ids=np.array(parents)
    truth=d["actual"][:,1]-d["actual"][:,0]
    V=d["pair"].mean(1)-d["actual"];rows=[];power=[];risk=[]
    families={"force":[0,1],"xy":[2,3],"pressure":[4],"I_rms":list(range(6,12)),"T_rms":list(range(12,18)),
         "I_peak":list(range(18,24)),"T_peak":list(range(24,30)),"T1_peak":[24]}
    for group,I in (("all",ids>=0),("known",ids%4<2),("novel",ids%4>=2)):
        n=int(I.sum());p=ids[I];unique=np.unique(p)
        def avg(x):
            q=x.reshape(len(p),-1).mean(1)
            return float(np.mean([q[p==h].mean()for h in unique]))
        for title,k in families.items():
            t=truth[I][:,k];e=V[I][:,:,k];u=avg(e**2);common=avg(e.mean(1)**2);spec=avg((e-e.mean(1,keepdims=True))**2)
            assert abs(common+spec-u)<1.e-10
            power.append(dict(group=group,cost=title,n=len(unique),pairs=n,energy=u,common=common,specific=spec,delta=avg(t**2)))
            for j,name in enumerate(SET):
                f=d["pred"][I,j][:,k]
                rows.append(dict(group=group,cost=title,n=len(unique),pairs=n,method=name,mae_milli=1000.*avg(abs(f-t)),
                    error=avg((f>1.e-7)!=(t>1.e-7)),miss=avg((f<=1.e-7)&(t>1.e-7)),increase=avg(t>1.e-7)))
        for j,name in enumerate(SET):
            t=truth[I,6:].max(-1)>1.e-7;f=d["pred"][I,j,6:].max(-1)>1.e-7
            risk.append(dict(group=group,method=name,n=len(unique),pairs=n,raised=int(t.sum()),clear=int((~f).sum()),
                false_clear=int((t&~f).sum()),false_alarm=int((~t&f).sum())))
    for k,v in (("errors",rows),("energy",power),("risk",risk)):export(out/(k+".csv"),v)
    result(dict(n=len(records),active=len(ids),systems=len(set(ids)),total=144*6,wire=max(v["wire"]for v in records),physical=max(v["physical"]for v in records)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":summarize(out)
    else:
        a,b=test(*map(int,sys.argv[1:]),bank())
        if a:np.savez(out/"trial.npz",**packseq(a))
        result(b)
