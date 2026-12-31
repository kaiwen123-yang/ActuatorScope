"""Matched response scales and times of binding constraints on old QY diagnostic parents."""
from pathlib import Path
import os,sys,numpy as np,json
from mx_flow import Task,DIR,result,dep,verify
from qx_stats import export
from mx_qymenu import GRID,name
from mx_qxmenu import history,worlds,sw_sample,controller,init_world,load_control,weigh,plant,CINPUT,policy_trace
from kv_feedback import measured
from kv_learn import intervals
from dx_contactctl import evaluate_contact,joint_contact
from of_policy import intervene
from mx_zkspan import factors,QUANT
MODES=("micro","half","base","double","large")
SCALE=(.0625,.5,1.,2.,4.)
FILES=CINPUT+("mx_qxmenu.py","mx_qymenu.py","qx_stats.py","mx_zkspan.py","kv_feedback.py","kv_learn.py")
def run(s,m,w,r,i,z):
    a=controller(s,m,w,geometry=False);env=init_world(s,r,i,2)
    log=[];c=[];sig=[];clip=[]
    try:
        for k in range(64):
            y=env.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==24:intervene(a,z,np.zeros(2))
            u,f,v,hit=a.step(k,y)
            log.append(env.advance(k,u));c.append(u);sig.append(v);clip.append(hit)
    finally:env.reset_parameters()
    v=np.vstack(log);c=np.stack(c)
    scores=evaluate_contact(a.ref,(v,np.array(sig),np.r_[False,clip[:-1]],np.zeros(64),c))
    truth=intervals(measured(v,a.ref["request"],c))[25:]
    wave=v[:,np.r_[24:30,32:38]];peak=v[:,59:71]
    seg=np.array([[0,500],[500,1000],[1000,1250],[1250,2300],[2300,2900],[2900,3200]])
    energy=np.stack([np.mean(wave[l:h]**2,0)for l,h in seg])
    return dict(y=scores,energy=energy,when=peak.argmax(0),peak=peak.max(0),u=c,
         wave=truth,fn=v[:,50],xy=v[:,44:46]-a.ref["request"][:,:2],ref=a.ref["request"][:,3])
def sample(r,i,m,w):
    s=sw_sample(r,i);pkt,early,h,a,z,cmd=history(s,m,w,r,i)
    with np.load(verify(DIR/"qymenu"/name(r,i))/"legal.npz")as g:
        np.testing.assert_array_equal(cmd,g["cmd"][0]);assert h==g["hyp"][0]
        base=g["moves"][0,1];act=abs(base).max()>1.e-10
    # Keep all parents in baseline coverage, exclude a zero direction from gain-by-scale estimates.
    peak=abs(base).max()
    d=base*min(1.,.00125/max(peak,1.e-12))
    v=worlds(pkt,m)[3*h]
    moves=[d*0]+[d*t*sign for t in SCALE for sign in (1.,-1.)]
    pred=np.stack([policy_trace(v,j,np.zeros(2))[1][5:] for j in moves])
    out=[run(s,m,w,r,i,j)for j in moves]
    for t in out:np.testing.assert_array_equal(t["u"][:25],cmd)
    a=out[0]
    with np.load(verify(DIR/"qyarena"/name(r,i))/"truth.npz")as g:
        delta=max(abs(g["y"][0,0,0]-a["y"]).max(),abs(g["y"][0,0,1]-out[5]["y"]).max()if peak<=.00125 else 0.)
    assert delta<1.e-9
    y=np.stack([u["y"] for u in out]);t=np.stack([u["wave"]for u in out])
    e=np.stack([[factors(pred,t,[0,2*j+1,2*j+2],q)for q in QUANT] for j in range(len(SCALE))])
    r0=a["fn"]-a["ref"]
    floor=np.array([np.sqrt((r0[1000:k]**2).sum()/1300.)for k in (1250,1450,1700,1950,2200,2300)])
    plant.robot.cache_clear()
    return dict(y=y,active=act,angle=abs(d).max(),when=a["when"],peak=a["peak"],energy=a["energy"],
                floor=floor,loss=e,gap=delta,xy=np.sqrt((a["xy"]**2).sum(1).reshape(64,50).mean(1)),
                force=r0.reshape(64,50).mean(1))
def batch(r,i,out):
    m=load_control(["fuse"]);w=weigh()[0][0];rows=[sample(r,j,m,w)for j in range(i,i+3)]
    np.savez(out/"profile.npz",**{k:np.stack([v[k]for v in rows])for k in rows[0]})
    result(dict(root=r,start=i,gap=max(v["gap"]for v in rows),calls=len(rows)*11))
def block(r,i):return name(r,3*(i//3))
def summarize(out):
    rows=[dict(np.load(dep(block(r,i))/"profile.npz"))for r,i in GRID if i%3==0]
    d={k:np.concatenate([v[k]for v in rows])for k in rows[0]}
    y=d["y"];assert y.shape==(144,11,40)
    active=d["active"];cand=y[active];flags=joint_contact(cand,cand[:,:1])
    summary=[]
    for j,v in enumerate(SCALE):
        for q,m in enumerate(QUANT):
            z=d["loss"][active,j,q]
            a,b,c,ee,tt,rmse,g1,g2=z.mean(0)
            assert np.max(z[:,-2:])<1.e-9
            cols=slice(2*j+1,2*j+3)
            summary.append(dict(scale=v,measure=m[0],parents=int(active.sum()),
                 max_rad_p50=np.median(d["angle"][active])*v,total=a,common=b,fraction=b/a,specific=c,
                 relative_rms=np.sqrt(ee/tt),delta_error=rmse,action_rms=np.sqrt(tt),
                 any_task=int(flags["task"][:,cols].any(1).sum()),any_joint=int(flags["joint"][:,cols].any(1).sum())))
    export(out/"scales.csv",summary)
    peaks=[]
    for j in range(12):
        u=d["when"][:,j];rms=np.sqrt(d["energy"][:,:,j].mean(0));z=d["peak"][:,j]
        peaks.append(dict(channel=("I" if j<6 else "T")+str(j%6+1),n=len(u),
            **{f"before_{t}":int((u<t).sum())for t in (500,1000,1250,2300,2900)},peak_p50=np.median(z),
            **{f"rms{i}":v for i,v in enumerate(rms)}))
    export(out/"peak.csv",peaks)
    floor=[dict(cut_ms=k,n=144,absolute_impossible=int((d["floor"][:,j]>=y[:,0,1]-.01).sum()),
           median_possible=np.median(y[:,0,1]-d["floor"][:,j]))for j,k in enumerate((1250,1450,1700,1950,2200,2300))]
    export(out/"floor.csv",floor)
    result(dict(n=len(y),active=int(active.sum()),gap=float(d["gap"].max()),calls=144*11,
                peak_before_1250=(d["when"]<1250).sum(1).mean(),mean_base_N=y[:,0,1].mean()))
def plan():
    jobs={block(r,i):Task("mx_zkprofile.py",(r,i),files=FILES+tuple(DIR/g/name(r,v)/"done.json"
        for g in ("qymenu","qyarena")for v in range(i,i+3)))for r,i in GRID if i%3==0}
    jobs["summary"]=Task("mx_zkprofile.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":summarize(out)
    else:batch(int(sys.argv[1]),int(sys.argv[2]),out)
