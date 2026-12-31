"""2x2 diagnostic, shared k=24 packet; privileged worlds never enter the selector."""
import sys,os,time,json
from pathlib import Path
import numpy as np
from mx_qxmenu import (ROOTS,ids,name,load_control,weigh,sw_sample,controller,
                     init_world,HYPOTHESES,plant,CINPUT)
from mx_flow import Task,DIR,verify,verify_graph,result
from dx_contact import ResponseArm,OBS
from dx_contactbelief import predicted_contact,environments,envelope_fit
from dx_surface import static_force
from of_policy import intervene,execute
from jx_episode import evaluate_contact
from dx_duet import pack,save
CASES=("truth_full","truth_proxy","estimate_full","estimate_proxy")
CROSS_SLOTS=(0,1,2)
CF=CINPUT+("mx_qxmenu.py","kv_bank.py","mx_kvmatch.py","dx_contactbelief.py","dx_ratemetrics.py")
def coeff():
    return np.load(verify(DIR/"jxcal2/fuse")/"params.npz")["effects"]
def front(a,m,sub):
    # Only recovered state, legal k<=24 and estimated contact. No simulated object in this interface.
    d=a.obs.filter.obs.device.o
    clone=ResponseArm(a.ref["q"],a.coef,a.j,True)
    clone.restore(d.state());clone.sub=sub;clone.fn=predicted_contact()
    h=a.infer(m[2]);clone.args[0][30:36]*=1.+HYPOTHESES[h]
    mat=envelope_fit(a.ref["nominal"],np.array(a.positions),np.array(a.rates),np.array(a.reports),"observer_pair")["model"]
    return clone,environments(mat,50)
def run(s,m,w,r,i,move,fb,which,cw,sub=2,repeat=0,replay_noise=False):
    approx=which.endswith("proxy");est=which.startswith("estimate")
    a=controller(s,m,w,geometry=False)
    env=init_world(s,r,i,sub,repeat)
    if not replay_noise:env.c["noise"][25:]=0.
    log=[];cmd=[];sig=[];mask=[];pred=[];old=None;state=None
    try:
        for k in range(64):
            if k<=24 or not est:y=env.sensed(k)
            else:y=dev.x[OBS].copy()
            if k==0:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==24:intervene(a,move,fb)
            p=a.ctrl.pi;prev=(p.integral,p.previous_error,a.ctrl.adjust)
            u,f,signal,hit=a.step(k,y)
            if k==24 and est:dev,e=front(a,m,sub)
            # Compute a one-step diagnostic under exactly the same arrived report as full.
            if k>=24:
                static,point=static_force(a.geom,p.pair,p.mass,y)
                if est:
                    q=dev.x[12:18];vel=dev.x[18:24];_,_,_,J,pos=a.geom.terms(q,vel)
                    depth=e[0,2]-pos[2]
                    normal=max(0.,e[0,3]*depth*(1.+e[0,5]*depth/.003)-e[0,4]*(J[2]@vel)) if depth>0 else 0.
                else:normal=env.truth(k)[0][0]
                if old is None:old=(static,normal)
                pred5=float(cw@np.r_[1.,static,normal,old])
                old=static,normal
                pred.append((signal,pred5))
                # Change only the signal sent to the PI integral. Keep gravity adaptation and delay.
                if approx and k>=25:
                    from jx_episode import clip_command
                    err=pred5-a.ref["request"][50*k,3]
                    p.integral=float(np.clip(.992*prev[0]+np.clip(p.ki*err+p.diff*(err-prev[1]),-.38,.38),-2.8,2.8)) if k<54 else prev[0]*.72
                    p.previous_error=err
                    nxt=min(k+1,63)
                    raw=p.preview[k]+a.ref["axis"][nxt]*p.integral
                    raw+=p.lateral*(a.ref["map"][:,:2]@(a.ref["request"][50*k,:2]-point[:2]))
                    g=1.+.7*np.sign(a.ctrl.adjust)*max(abs(a.ctrl.adjust)-.055,0.)
                    raw+=np.clip((1./g-1.)*a.ctrl.offset[nxt],-.018,.018)
                    p.committed,hit=clip_command(raw,u,a.ref["q"])
                    signal=pred5
            sig.append(signal);mask.append(hit);cmd.append(u)
            v=dev.step(u,e) if est and k>=24 else env.advance(k,u)
            log.append(v)
    finally:env.reset_parameters()
    cmd=np.array(cmd);v=np.vstack(log)
    assert abs(np.diff(cmd,axis=0)).max()<=.025000001 and abs(cmd-a.ref["q"]).max()<=.120000001
    sc=evaluate_contact(a.ref,(v,np.asarray(sig),np.r_[False,mask[:-1]],np.zeros(64),cmd))
    # Scores 7..15 are diagnostics excluded from all control comparisons.
    z=np.column_stack((v[1250:,50],v[1250:,24:30],v[1250:,32:38]))
    return dict(cmd=cmd,signal=np.array(pred),y=sc,wave=z)
def audit(r,i,m,w):
    s=sw_sample(r,i);cw=coeff()
    with np.load(verify(DIR/"qxmenu"/name(r,i))/"legal.npz")as d:
        moves=d["moves"][0];fb=d["feedback"][0];commands=d["cmd"][0]
    a=[];errors=[]
    # Estimated forecasts first, using neutral future sensor noise. No future realization supplied.
    for which in (2,3,0,1):
        z=[run(s,m,w,r,i,moves[k],fb[k],CASES[which],cw)for k in CROSS_SLOTS]
        t=pack(z);np.testing.assert_allclose(t["cmd"][:,:25],np.broadcast_to(commands,(3,25,6)),atol=0,rtol=0)
        a.append(t)
    out=pack([a[j]for j in (2,3,0,1)])
    for k in CROSS_SLOTS:
        x=run(s,m,w,r,i,moves[k],fb[k],CASES[0],cw,replay_noise=True)
        ref=execute(s,m,w,r,i,moves[k],fb[k])
        errors.append([abs(x["cmd"]-ref["cmd"]).max(),abs(x["y"]-ref["scores"][:40]).max()])
    assert np.max(errors)<1.e-10 and np.isfinite(out["wave"]).all()
    plant.robot.cache_clear()
    return out,np.max(errors,0)
def plan():
    verify_graph("qxmenu",True)
    return {name(r,i):Task("mx_qxcross.py",(r,i),files=CF+(DIR/"qxmenu"/name(r,i)/"done.json",))for r,i in ids()}
if __name__=="__main__":
    r,i=map(int,sys.argv[1:]);x,err=audit(r,i,load_control(["fuse"]),weigh()[0][0])
    save(Path(os.environ["MX_OUT"])/"diagnostic.npz",**x)
    result(dict(root=r,parent=i,gap=err.tolist(),cases=CASES))
