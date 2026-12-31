"""Separate signed prediction and independent own-feedback execution nodes."""
from mx_qxfit import (METHODS,INIT,restore,encode,tensors,setup,torch,label,RFILES)
from mx_qxmenu import (ROOTS,name,ids,SLOTS,ACTIVE,plant,load_control,weigh,sw_sample,
                        controller,init_world,CINPUT)
from of_policy import intervene
from mx_flow import DIR,verify,dep,result,Task,verify_graph
from dx_duet import pack,save
from jx_episode import evaluate_contact
from kv_feedback import measured
from kv_learn import intervals
from pathlib import Path
import numpy as np,sys,os
FORE=("physical",*METHODS)
POL=("gain",*FORE,"robust","reject","blind","blind_class")
FILES=RFILES+CINPUT+("mx_qxmenu.py","mx_qxfit.py","kv_bank.py","mx_kvmatch.py")
def leg(r,i):
    with np.load(verify(DIR/"qxmenu"/name(r,i))/"legal.npz")as z:return dict(z)
def key(r,i):return "pick"+name(r,6*(i//6))
def ensemble(k):return [restore(k,j)for j in INIT]
@torch.no_grad()
def forecast(d,nets,device="cpu",mask=False):
    # K gain hypotheses share one past; forecast sees only its own virtual branch.
    m=d["trace"];n,g,c=m.shape[:3]
    a=d["obs"];h=d["hidden"]
    if mask:
        a=a.copy();h=h.copy();a[:,-1]=a[:,-2];h[:,-1]=h[:,-2]
    exp=lambda v:np.repeat(v[:,None],g,axis=1)
    groups=np.broadcast_to(np.arange(g),(n,g))
    future=m[...,5:,:]
    mean=state=0.
    for net,s in nets:
        args=encode(exp(a),exp(h),groups,future,s)
        z,st=net.to(device)(*tensors(args,device))
        mean=mean+z.cpu().numpy()/len(nets)
        state=state+st[:,0,-1].cpu().numpy()/len(nets)
    return mean,state
def metrics(d,v):
    # 20 preserved packets, 5 common virtual slots, 39 predicted feedback intervals.
    z=np.concatenate([d["trace"][...,:5,:43],v],axis=-2).astype(float)
    rms=np.sqrt((20*d["prior"][:,None,None,:]+np.concatenate((z[...,15:16]**2,
        (z[...,16:18]**2).sum(-1,keepdims=True),z[...,18:30]**2),axis=-1).sum(-2))/64)
    peak=np.maximum(z[...,30:43].max(-2),d["past"][:,None,None])
    slide=np.sqrt((z[...,:26,15]**2).mean(-1))
    return np.concatenate((rms[...,:1],slide[...,None],rms[...,1:2],peak[...,:1],rms[...,2:],peak[...,1:]),-1)
def choose(q,gain,h,active=ACTIVE,robust=False,reject=False):
    # Cost, never an oracle. A predicted positive gain in the solver is required.
    x=q-q[:,:,:1];g=-x[...,1]
    scale=np.repeat([.001,.001,.003,.003],6)
    u=np.log1p(np.maximum(x[...,4:],0.)/scale)
    t=np.log1p(np.maximum(x[...,:4],0.)/np.array([.003,.003,.005,.003]))
    cost=.60*u.max(-1)+.4*u.mean(-1)+.45*t.max(-1)-.42*np.arcsinh(g/.002)
    pick=cost[np.arange(len(h)),h]
    if robust:pick=.55*pick+.45*cost.max(1)
    ok=np.zeros_like(gain,dtype=bool);ok[:,list(active)]=gain[:,list(active)]>0
    if reject:ok &= pick<0
    return np.where(ok.any(1),np.where(ok,pick,np.inf).argmin(1),0)
def select(d,device):
    h=d["hyp"];early=d["early"];gain=d["gain"];n=len(h)
    v=d["trace"][...,5:,:43]
    nr=np.arange(n)
    ph=metrics(d,v)
    choices=[np.array(ACTIVE)[gain[:,ACTIVE].argmax(-1)]*(gain[:,ACTIVE].max(-1)>0),
             choose(ph,gain,h)]
    est=[ph];tr=[v[nr,h]];states=[]
    for k in METHODS:
        nets=ensemble(k);x,state=forecast(d,nets,device)
        q=metrics(d,x);choices.append(choose(q,gain,h))
        est.append(q);tr.append(x[nr,h]);states.append(state)
        if k=="coupled":
            w,_=forecast(d,nets,device,True)
            alt=[choose(q,gain,h,robust=True),choose(q,gain,h,robust=True,reject=True),
                 choose(metrics(d,w),gain,early),choose(q,gain,early)]
    choices=np.stack(choices+alt,axis=1);assert choices.shape==(n,len(POL))
    # blind uses a fixed menu generated with late evidence, so can test routing only.
    return dict(pick=choices,preview=np.stack(est,1),wave=np.stack(tr,1).astype("f"),state=np.stack(states,1))
def pick(r,i,out):
    setup(47120)
    a=[leg(r,j)for j in range(i,i+6)]
    d={k:np.concatenate([q[k]for q in a])for k in a[0]}
    z=select(d,"cuda")
    assert all(np.isfinite(a).all()for a in z.values())
    save(out/"sealed.npz",**{k:v.reshape(6,3,*v.shape[1:])for k,v in z.items()})
    result(dict(root=r,parent=i,choices=POL,models=FORE))
def execute_now(s,m,w,r,i,move,fb,rep,sub,pulse=False,advance=None):
    a=controller(s,m,w,pulse=pulse,geometry=False)
    env=init_world(s,r,i,sub,rep)
    obs=[];cmd=[];trace=[];sig=[];clips=[]
    try:
        for k in range(64):
            y=env.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==24:intervene(a,move,fb)
            if advance is not None:advance(a,k)
            u,f,z,b=a.step(k,y)
            obs.append(y);cmd.append(u);sig.append(z);clips.append(b);trace.append(env.advance(k,u))
    finally:env.reset_parameters()
    v=np.vstack(trace);c=np.stack(cmd)
    assert abs(np.diff(c,axis=0)).max()<.02500001 and abs(c-a.ref["q"]).max()<.12000001
    y=evaluate_contact(a.ref,(v,np.array(sig),np.r_[False,clips[:-1]],np.zeros(64),c))
    z=intervals(measured(v,a.ref["request"],c))[25:,:43]
    state=np.r_[v[1200,50],v[1200,18:24],v[1200,32:38]]
    return dict(y=y,wave=z.astype("f"),cmd=c,observed=np.stack(obs)[:25],state=state)
def execute_all(r,i,d,m,ws):
    s=sw_sample(r,i);bundle=[];total=0
    for j,w in enumerate(ws):
        checks=[]
        for rep in (0,1):
            for sub in (2,4):
                table=[];cache={}
                for z,f in zip(d["moves"][j],d["feedback"][j]):
                    k=z.tobytes()+f.tobytes()
                    if k not in cache:
                        cache[k]=execute_now(s,m,w[0],r,i,z,f,rep,sub);total+=1
                    t=cache[k]
                    if table:
                        for col in ("cmd","observed"):np.testing.assert_array_equal(t[col][:25],table[0][col][:25])
                        np.testing.assert_array_equal(t["state"],table[0]["state"])
                    if sub==2:np.testing.assert_array_equal(t["cmd"][:25],d["cmd"][j])
                    table.append(t)
                v=pack(table);checks.append(dict(y=v["y"],wave=v["wave"],state=v["state"][0],
                    edit=np.max(abs(v["cmd"]-v["cmd"][:1]),axis=(-1,-2))))
        bundle.append(pack(checks))
    plant.robot.cache_clear()
    return pack(bundle),total
def score(r,i,out):
    p=dep(key(r,i))
    with np.load(p/"sealed.npz")as f:choice=f["pick"][i%6]
    d=leg(r,i);v,c=execute_all(r,i,d,load_control(["fuse"]),weigh())
    assert np.isfinite(v["y"]).all();save(out/"truth.npz",**v,pick=choice)
    result(dict(root=r,parent=i,calls=c,logical=12*len(SLOTS)))
def plan():
    for g in ("qxfit","qxmenu"):verify_graph(g,True)
    files=FILES+tuple(DIR/"qxfit"/label(k,j)/"done.json"for k in METHODS for j in INIT)
    jobs={key(r,i):Task("mx_qxarena.py",("pick",r,i),files=files+tuple(
            DIR/"qxmenu"/name(r,a)/"done.json"for a in range(i,i+6)),gpu=4500)
            for r,i in ids()if i%6==0}
    for r,i in ids():jobs[name(r,i)]=Task("mx_qxarena.py",("score",r,i),(key(r,i),))
    return jobs
if __name__=="__main__":
    fn,r,i=sys.argv[1:];dict(pick=pick,score=score)[fn](int(r),int(i),Path(os.environ["MX_OUT"]))
