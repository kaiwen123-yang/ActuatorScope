"""Compare passive response, prepared excitation and price of information at the same cut."""
from pathlib import Path
import numpy as np,os,sys,json
from mx_flow import Task,DIR,result,dep,verify
from zk_io import probe,controller,init_world,episode
from zk_solve import (load_control,weigh,sw_sample,plant,seal,worlds,derivatives,solve_grid,evaluate_ray,
                      SOLVE,ensemble,prep,belief,DRY)
from dx_horizon import replay_horizon
from kv_window import extend
from qx_stats import export,receipt
from mx_qxscore import tables
from mx_zkcontrol import tag,adjust
from mx_zkbench import batches
from mx_zkstate import read
GRID=tuple((r,i)for r in (4080041,4080042)for i in range(72))
ARMS=("hold","natural_blind","natural_read","active_hold","active_blind","active_read",
      "disagree","priced","priced_blind","natural_perfect","active_perfect")
def classify(x):
    return np.where(x<-.045,1,np.where(x>.045,2,0))
def calibrate(out):
    t=read("tune","truth",["gain"])["gain"]
    joint=np.load(verify(DIR/"zkinfo/joint")/"tune.npz")["mu"]
    counts=[]
    for code in (0,2):
        y=classify(t[:,code].mean(-1));yp=classify(joint[:,code,-1])
        counts.append(np.bincount(3*y+yp,minlength=9).reshape(3,3))
    c=np.stack(counts);P=(c+1.)/(c.sum(2,keepdims=True)+3.)
    np.savez(out/"table.npz",P=P,c=c);result(dict(n=96,counts=c.tolist()))
def commit(s,m,w,r,i,tap):
    a=controller(s,m,w);env=init_world(s,r,i,2);history=[]
    try:
        for k in range(20):
            y=env.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==19:probe(a,tap)
            a.past_xy.append(a.geom.terms(y[:6])[4][:2].copy())
            u=a.step(k,y)[0];history.append(np.r_[u,y])
            if k<19:env.advance(k,u)
        pack=seal(a)
    finally:env.reset_parameters()
    # Physical models assume 3 possible gains. The planner never sees the realized label.
    W=worlds(pack,m)[::3]
    models=derivatives(W);b=pack[1]
    actions=[np.zeros((44,6))]
    for family in ([models[0]],[models[1]],[models[2]],models):
        z,_=evaluate_ray(family,b,solve_grid(family,b,"smooth"));actions.append(z)
    evals=np.stack([[extend(replay_horizon(v,z)["y"],b)for z in actions]for v in W])
    return np.stack(history),np.stack(actions),evals
def prices(data,control,P):
    # Relative to the same natural hold, including the probe itself.
    d=data-control
    positive=lambda a:np.maximum(a,0.)
    signal=-(.55*d[:,:,0]+.45*d[:,:,1])
    burden=positive(d[:,:,6:30])/(np.maximum(.01,control[:,:,6:30]))
    risk=positive(d[:,:,2:4]).mean(-1)*.012+positive(d[:,:,4:6]).max(-1)+.08*positive(d[:,:,30])
    score=signal-risk-.1*burden.max(-1)-.12*burden.mean(-1)
    prior=score.mean(0)
    expected=P.T@score/3.
    r=expected.argmax(1);mask=prior.argmax()
    info=expected.max(1).sum()-prior.max()
    assert info>=-1.e-10
    return dict(V=expected.max(1).sum(),EV=info,without=prior.max(),blind=mask,read=r,
                conflict=np.ptp(score.argmax(1))!=0,perfect=score.argmax(1))
def prepare(r,i,m,w,s,nets,P):
    a=commit(s,m,w,r,i,0);b=commit(s,m,w,r,i,2)
    np.testing.assert_array_equal(a[0],b[0])
    v=[prices(t[2],a[2][:,:1],p)for t,p in zip((a,b),P)]
    # Both triggers must be irrevocable before observing any post-preparation feedback.
    disagree=bool(v[0]["conflict"])
    priced=bool(v[1]["V"]>v[0]["V"] and v[1]["EV"]>v[0]["EV"] and v[1]["EV"]>max(0.,v[0]["without"]-v[1]["without"]))
    settings=[];readouts=[]
    for code,u in enumerate((a,b)):
        agent,x=prep(s,m,w,r,i,tap=code*2)
        np.testing.assert_array_equal(x["cmd"][:20],u[0][:,:6])
        mu,_=belief(x,nets);reader=int(classify(mu[-1]))
        settings.append([0,v[code]["blind"],v[code]["read"][reader]])
        readouts.append(reader)
    return dict(plans=np.stack([a[1],b[1]]),picks=np.array(settings),sensed=np.array(readouts),
       flags=np.array([disagree,priced]),perfect=np.stack([p["perfect"]for p in v]),
       values=np.array([[p[k]for k in ("without","EV","V")]for p in v]))
def propose(r,i,out):
    s=sw_sample(r,i);m=load_control(["fuse"]);nets=ensemble("joint")
    P=np.load(dep("calibrate")/"table.npz")["P"]
    rows=[prepare(r,i,m,w[0],s,nets,P)for w in weigh()]
    np.savez(out/"sealed.npz",**{k:np.stack([v[k]for v in rows])for k in rows[0]})
    result(dict(root=r,i=i,arms=ARMS))
def run(r,i,out):
    # Only after signing. True class is diagnostic only.
    from jx_episode import latent
    c=int(latent(r,i)[0])
    d=dict(np.load(dep(tag(r,i))/"sealed.npz"));s=sw_sample(r,i);m=load_control(["fuse"])
    trial=[];calls=0;chosen=[]
    for j,w in enumerate(weigh()):
        z=d["picks"][j]
        choices=[(q,int(a))for q in (0,1)for a in z[q]]
        for take in d["flags"][j]:choices.append(choices[5 if take else 2])
        choices.append(choices[4 if d["flags"][j,1]else 1])
        for q in (0,1):choices.append((q,int(d["perfect"][j,q,c])))
        rows=[];chosen.append(choices)
        for rep in (0,1):
            for sub in (2,4):
                memo={};row=[]
                for q,k in choices:
                    v=d["plans"][j,q,k];node=(q,v.tobytes())
                    if node not in memo:
                        memo[node]=episode(s,m,w[0],r,i,tap=2*q,z=v,rep=rep,sub=sub)["y"];calls+=1
                    row.append(memo[node])
                rows.append(row)
        trial.append(rows)
    assert np.isfinite(trial).all()
    np.savez(out/"actual.npz",y=trial,choices=chosen,cls=c)
    result(dict(root=r,i=i,calls=calls))
def close(out):
    vals=[];gates=[];forecast=[];correct=[];pick=[];n=0
    for r,i in GRID:
        p=dep(tag(r,i));q=dep("act"+tag(r,i))
        v=dict(np.load(q/"actual.npz"));vals.append(v["y"]);pick.append(v["choices"])
        d=dict(np.load(p/"sealed.npz"));gates.append(d["flags"]);forecast.append(d["values"])
        correct.append(d["sensed"]==v["cls"])
        n+=json.loads((q/"result.json").read_text())["calls"]
    goals=[("active_read","natural_read"),("active_read","active_blind"),("natural_read","natural_blind"),
           ("priced","priced_blind"),("priced","natural_read"),("active_hold","hold"),("disagree","natural_read")]
    f=tables(out,"actions",np.stack(vals),ARMS,goals,{})
    g=np.stack(gates);a=np.stack(forecast);ok=np.stack(correct);pick=np.stack(pick)
    gains=[]
    for tag0,ix in (("all",np.arange(144)),("first",np.arange(72)),("second",np.arange(72,144))):
        for x,z in goals:
            j=ARMS.index(x);k=ARMS.index(z);r=f["joint"][ix,j];t=f["joint"][ix,k]
            gains.append(dict(group=tag0,left=x,right=z,n=len(ix),
               changed=int((pick[ix,:,j]!=pick[ix,:,k]).any((1,2)).sum()),gained=int((r&~t).sum()),lost=int((~r&t).sum()),
               full_N=(f["full_N"][ix,j]-f["full_N"][ix,k]).mean(),slide_N=(f["slide_N"][ix,j]-f["slide_N"][ix,k]).mean()))
    export(out/"contrasts.csv",gains);adjust(out,"z4")
    result(dict(n=len(vals),calls=n,methods=ARMS,arms=[0,2],confusion=json.loads((dep("calibrate")/"result.json").read_text()),
      trigger_any=g.any(1).sum(0).tolist(),trigger_all=g.all(1).sum(0).tolist(),count=g.sum((0,1)).tolist(),
      EV=a.mean((0,1)).tolist(),correct=ok.sum((0,1)).tolist(),decisions=432))
def plan():
    f=SOLVE+("mx_zkbench.py","mx_zkcontrol.py","mx_qxscore.py","qx_stats.py",DIR/"zkinfo/joint/done.json")
    jobs={"calibrate":Task("mx_zkactive.py",("calibrate",),files=f+receipt("zkinfo"))}
    for r,i in GRID:
        k=tag(r,i)
        jobs[k]=Task("mx_zkactive.py",("pre",r,i),("calibrate",))
        jobs["act"+k]=Task("mx_zkactive.py",("act",r,i),(k,))
    jobs["summary"]=Task("mx_zkactive.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);t=sys.argv[1]
    if t=="calibrate":calibrate(out)
    elif t=="summary":close(out)
    else:dict(pre=propose,act=run)[t](int(sys.argv[2]),int(sys.argv[3]),out)
