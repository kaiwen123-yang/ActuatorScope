"""Common-random-numbers mechanism/action teachers. Future data stays outside the controller."""
from mx_tcplan import (CF,FIT,CAL,DIR,TOP,Task,asset,tag,verify,dep,result,read,sw_sample,plant,
                       Path,json,np,os,sys,packseq,request,control,T,export,KIND)
from mx_ylbank import load_all,loadnets
from mx_ycscene import scene
from mx_yhseries import streams
from mx_ujbase import setup
from yc_feedback import Shadow
from zk_io import init_world,report
from vb_signal import sense
from jx_episode import NOISE
from mx_flow import digest
SPLIT=FIT+CAL
KINDS=("hold","coarse","tiny","cut","partial","cut16","scale15","scale0","scale16","smooth","same15","same0",
       "minus","nomodel","tilt","oppose","slow","fast","reversal")
FILES=CF+("mx_tdteach.py","mx_ycscene.py","mx_yhseries.py","mx_ybfit.py","mx_ylbank.py","mx_ycplan.py",
         "yc_feedback.py","kv_feedback.py","jx_episode.py","dx_contactctl.py","vb_signal.py","mx_ujbase.py",
          "kv_learn.py","zk_io.py",TOP/"experiments/r39/td_design.md")
def assemble(x,p,r,i):
    base=p[KIND.index("coarse")]
    z={k:p[KIND.index(k)]for k in KINDS if k in KIND}
    z.update(hold=base*0.,minus=-.40*base,nomodel=x["alpha"][1])
    rng=np.random.default_rng([91381,r,i])
    s=np.array([.12,.38,1.,.45,.85,.30])
    stir=rng.normal(size=(8,6))*s
    stir=(2.*stir+np.roll(stir,1,0)+np.roll(stir,-1,0))/4.
    stir=stir.flatten();stir*=max(.00012,abs(T@base).max())*.35/max(1.e-12,abs(T@stir).max())
    z.update(tilt=base+stir,oppose=base-stir,slow=stir,fast=-stir,
             reversal=base*np.repeat(np.r_[1.,1.,1.,1.,-.7,-.7,-.7,-.7],6))
    a=np.stack([z[k] for k in KINDS])
    a/=np.maximum(1.,abs(a@T.T).max(-1,keepdims=True)/.00080)
    assert abs(a@T.T).max()<=.00080001 and not a[0].any()
    return a
def extension(s,m,w,r,j,models,nets):
    d=scene(s,m,w,r,j,0,*models[2:])
    q=packseq([d])
    g=streams(q,nets)["joint"]
    d.update({"joint_"+k:v[0] for k,v in g.items()})
    return d
def execute(s,m,w,r,j,i,rep,x,alpha):
    z,H,_=control(x,alpha)
    actor=Shadow(s,m,w,0,z,H,x["raw"].astype(float))
    env=init_world(s,r,j,2,rep)
    if rep:
        env.c["noise"][25:]=np.random.default_rng([r,i,9881,rep]).normal(size=env.c["noise"][25:].shape)*NOISE
    log=[];sig=[];flags=[];sent=[];prefix=[];meas=[];history=[]
    try:
        for k in range(64):
            y=env.sensed(k)
            u,v,f,hit=actor.step(k,y)
            if k<25:history.append(sense(actor.live,k,y,u))
            sent.append(u);log.append(env.advance(k,u));flags.append(hit);sig.append(f);meas.append(y)
    finally:env.reset_parameters()
    assert actor.bounds<=actor.size+1.e-9 and actor.frozen==0.
    a=np.stack(sent)
    np.testing.assert_array_equal(a[:25],x["cmd"])
    score,bins=report(actor.live,log,sig,flags,sent)
    truth=np.vstack(log)[::50,np.r_[50,18:24,32:38]]
    return dict(y=score,path=bins[25:],reading=np.stack(meas)[25:],state=truth,
                prefix=np.stack(history),commands=a)
def one(j,models,nets,subset=None):
    r,i=SPLIT[j];h=(j*5+1)%3
    # Different gain category but the very same hardware and noise seed.
    other=i+12 if (i//12)%3!=2 else i-12
    assert i%12==other%12 and (other//12)%3!=(i//12)%3
    s=sw_sample(r,i);m,weights,n=models[:3];w=weights[h][0]
    x={k:v[h]for k,v in read(r,i).items()}
    a=request(s,m,w,r,i,x,n)
    alpha=assemble(x,a["alpha"],r,i)
    y=extension(s,m,w,r,other,models,nets)
    assert np.array_equal(y["cmd"][:21],x["cmd"][:21])
    d=[];gap=0.
    for code,obs in ((i,x),(other,y)):
        reps=[]
        for rep in (0,1):
            samples=packseq([execute(s,m,w,r,code,i,rep,obs,z) for z in alpha[:subset]])
            assert (samples["commands"][:,:30]==samples["commands"][:1,:30]).all()
            assert (samples["prefix"]==samples["prefix"][:1]).all()
            reps.append(samples)
        u=packseq(reps)
        assert np.array_equal(u["prefix"][0],u["prefix"][1])
        # Common prefix and observable predictors. No scored outcome is needed to reconstruct these inputs.
        history=u.pop("prefix")[0,0]
        assert np.array_equal(u["commands"][0,0,:25],obs["cmd"])
        for k in ("X","K","joint_M","joint_G","joint_z","joint_J","q","past","DG"):
            u[k]=obs[k]
        d.append(dict(u,hist=history))
    p=packseq(d)
    np.testing.assert_array_equal(p["hist"][0,:20],p["hist"][1,:20])
    assert np.isfinite(p["path"]).all()
    p["alpha"]=alpha[:subset]
    # Preserve small changes in absolute task costs. Compress only non-score targets to FP32.
    for k in ("path","state","reading","X","hist","joint_J","joint_M","K","joint_z"):
        p[k]=p[k].astype("f")
    plant.robot.cache_clear()
    return p,dict(r=r,i=i,h=h,n=len(p["alpha"]),calls=4*len(p["alpha"]),
                  equal=int(np.array_equal(p["hist"][0],p["hist"][1])))
def init():
    setup(66742)
    return load_all(),{"joint":loadnets()["joint"]}
def chunk(j):return "p"+str(j)
def plan():
    q={chunk(j):Task("mx_tdteach.py",(j,),files=FILES+(asset(*SPLIT[j]),))for j in range(len(SPLIT))}
    q["summary"]=Task("mx_tdteach.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(chunk(j))/"result.json").read_text())for j in range(len(SPLIT))]
        export(out/"records.csv",a)
        result(dict(n=len(a),calls=sum(v["calls"]for v in a),actions=KINDS,equal=sum(v["equal"]for v in a)))
    else:
        p,b=one(int(sys.argv[1]),*init())
        np.savez(out/"training.npz",**p)
        result(b)
