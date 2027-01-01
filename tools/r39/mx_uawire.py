"""Four command substitutions on the 833 matched decisions. Labels only, never deployed."""
from mx_vfpaired import (FILES,POP,DIR,TOP,Task,dep,verify,result,tag,Path,np,os,json,sys,packseq,export,
    controller,init_world,bank,actual,sw_sample,plant,sense)
from vi_direct import model,evaluate,simulate,cost
from dx_phase import clip_command
NAMES=("original","true_level","true_change","true_both","true_history","true_wire_history","actual_plant")
F=FILES+("uc_queue.py","mx_vfpaired.py","mx_vdmain.py","vi_direct.py","mx_uawire.py",TOP/"experiments/r39/ua_plan.md",
         DIR/"vfpaired/summary/done.json")
def bounded(u,p,q):
    taps=[]
    for a in u:
        p,_=clip_command(a,p,q);taps.append(p)
    return np.stack(taps)
def compare(system,epoch):
    m,weights,nets=epoch;r,i=system;idx=tag(r,i)
    with np.load(verify(DIR/"vdmain"/idx)/"live.npz")as f:data=dict(f)
    vf=verify(DIR/"vfpaired"/idx)
    if not (vf/"trial.npz").exists():return [],dict(count=0,check=0.)
    with np.load(vf/"trial.npz")as f:older=dict(f)
    s=sw_sample(r,i);err=0.;obs=[]
    for u,(h,rep)in enumerate(zip(older["h"],older["rep"])):
        wire,z=[data[k][h,2*rep,[1,0]]for k in ("wire","z")]
        assert np.array_equal(wire[0,:38],wire[1,:38])
        a=controller(s,m,weights[h][0],geometry=False);env=init_world(s,r,i,2,int(rep));logs=[];x=[]
        try:
            for k in range(33):
                y=env.sensed(k)
                if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
                a.ctrl.pi.committed=wire[0,k].copy();cmd=a.step(k,y)[0]
                x.append(sense(a,k,y,cmd));logs.append(env.advance(k,cmd))
            W,past=model(a,32,x,nets["paired"])
            prefix=np.vstack(logs);observed=np.r_[prefix[:,57].max(),prefix[:,59:71].max(0)]
            state=env.o.state();real=wire[:,33:];du=real[1]-real[0];truth=[];traces=[]
            for j in range(2):
                env.o.restore(state)
                y=np.vstack([prefix,*[env.advance(k,v)for k,v in enumerate(real[j],33)]])
                truth.append(actual(y,a.ref["request"]));traces.append(y)
            truth=np.stack(truth);traces=np.stack(traces)
            err=max(err,float(abs(truth-older["actual"][u]).max()))
            rows=[];werr=[];peak=[]
            for j,w in enumerate(W):
                branch=[simulate(w,v[33:],trace=True)for v in z]
                cmd0,cmd1=[v["history"][::50,6:12].copy()for v in branch]
                v=cmd1-cmd0;werr.append([np.mean((cmd0-real[0])**2),np.mean((v-du)**2)])
                pre=np.stack([cost(p,past)[0][:30]for p in branch])
                err=max(err,float(abs(pre-older["pair"][u,j]).max()))
                def replay(base,add,history):
                    return np.stack([cost(evaluate(w,base,delta,False),history)[0][:30]for delta in (np.zeros_like(add),add)])
                check=replay(cmd0,v,past)
                err=max(err,float(abs(check-pre).max()))
                table=[pre,replay(real[0],v,past),replay(cmd0,du,past),replay(real[0],du,past),
                    np.stack([cost(p,observed)[0][:30]for p in branch]),replay(real[0],du,observed)]
                # Perfect plant and initial state on the true old command plus predicted delta.
                alt=bounded(real[0]+v,wire[0,32],a.ref["q"])
                env.o.restore(state)
                y=np.vstack([prefix,*[env.advance(t,c)for t,c in enumerate(alt,33)]])
                table.append(np.stack((truth[0],actual(y,a.ref["request"]))))
                rows.append(np.stack(table))
            P=np.array(rows);t=truth[1]-truth[0]
            raw=traces[:,:,np.r_[24:30,32:38]]
            sep=traces[:,:,59:71]
            assert abs(sep.max(1)-truth[:,18:30]).max()<1.e-9
            q0,q1=raw[:,1650:];d=q1-q0
            linear=2*np.mean(q0*d,0);curved=np.mean(d*d,0)
            err=max(err,float(abs(truth[1,6:18]**2-truth[0,6:18]**2-linear-curved).max()))
            loc=sep[0].argmax(0);now=sep[1].argmax(0)
            fixed=sep[1,loc,np.arange(12)]-truth[0,18:]
            switch=t[18:]-fixed
            assert switch.min()>=-1.e-9
            obs.append(dict(h=h,rep=rep,pred=P[:,: ,1]-P[:,:,0],actual=truth,wire=werr,linear=linear,curve=curved,
                oldpeak=fixed,switch=switch,loc=loc,now=now))
        finally:env.reset_parameters()
    plant.robot.cache_clear()
    assert err<1.e-7,err
    return obs,dict(count=len(obs),check=err)
def plan():
    q={tag(r,i):Task("mx_uawire.py",(r,i),files=F+tuple(DIR/g/tag(r,i)/"done.json"for g in ("vdmain","vfpaired")))for r,i in POP}
    q["summary"]=Task("mx_uawire.py",("summary",),tuple(q));return q
def join(out):
    ids=[];t=[];errors=[]
    for n,(r,i)in enumerate(POP):
        p=dep(tag(r,i));d=json.loads((p/"result.json").read_text());errors.append(d["check"])
        if d["count"]:t.append(dict(np.load(p/"test.npz")));ids.extend([n]*d["count"])
    z={k:np.concatenate([a[k]for a in t])for k in t[0]};ids=np.array(ids)
    assert len(ids)==833
    target=z["actual"][:,1]-z["actual"][:,0];level=z["actual"][:,0]
    summaries=[];rows=[]
    for g,I in (("all",ids>=0),("known",ids%4<2),("novel",ids%4>=2)):
        q=target[I,6:];v=level[I,6:]
        truth=(q>1.e-7).any(1);high=(q>v*.05+1.e-7).any(1)
        a=(q[:,:12]>1.e-7);b=(q[:,12:]>1.e-7)
        linear=z["linear"][I];fixed=z["oldpeak"][I]
        summaries.append(dict(group=g,n=len(q),parents=len(set(ids[I])),fail=int(truth.sum()),high=int(high.sum()),
          rms=int(a.any(1).sum()),peaks=int(b.any(1).sum()),both=int((a.any(1)&b.any(1)).sum()),
          rms_rows=int(a.sum()),quadratic_required=int((a&(linear<=0)).sum()),peak_rows=int(b.sum()),
          switch_required=int((b&(fixed<=1.e-7)).sum()),new_stamp=int((b&(z["loc"][I]!=z["now"][I])).sum()),
          wire_level_urad=np.sqrt(z["wire"][I,:,0].mean())*1.e6,wire_delta_urad=np.sqrt(z["wire"][I,:,1].mean())*1.e6))
        for j,name in enumerate(NAMES):
            estimates=z["pred"][I,:,j,6:];p=estimates.mean(1);raised=(p>1.e-7).any(1)
            rows.append(dict(group=g,version=name,n=len(q),parents=len(set(ids[I])),alert=int(raised.sum()),correct=int((raised&truth).sum()),
              false_alarm=int((raised&~truth).sum()),miss=int((~raised&truth).sum()),miss_high=int((~raised&high).sum()),
              robust_miss=int((truth&(estimates<=1.e-7).all((1,2))).sum()),
              current_mA=1000.*np.abs((p-q)[:,np.r_[0:6,12:18]]).mean(),shaft_mNm=1000.*np.abs((p-q)[:,np.r_[6:12,18:24]]).mean(),
              channel_error=float(((p>1.e-7)!=(q>1.e-7)).mean())))
    assert summaries[0]["fail"]==rows[0]["miss"]==775
    export(out/"effects.csv",rows);export(out/"cause.csv",summaries)
    result(dict(pairs=len(ids),parents=len(set(ids)),gap=max(errors)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":join(out)
    else:
        d,b=compare(tuple(map(int,sys.argv[1:])),bank())
        if d:np.savez(out/"test.npz",**packseq(d))
        result(b)
