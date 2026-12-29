"""Change the controlling policy, plant and environment under fixed causal readouts.
Synthetic development only. The estimator never sees the variant identity.
"""
from dx_servo import *
B_CASES=("reference","lagged","weak","strong","spatial","absent","higher","lower",
         "gain","conversion","sensor","rough")
CH_SEED=4018421
CH_N=256
CH_AT=30
ALT_S=(.60,.46,.60,.22)
CH_FILES=SFILES+("dx_challenge.py",DIR/"dxservotune/summary/done.json")

def setting(parent,kind):
    # All non-reference arms use the very same predeclared alternative feedback.
    tr={**parent,"real":parent["real"].copy(),"noise":parent["noise"].copy()}
    env=tr["real"]
    if kind=="absent":env[:,2]=-2.
    if kind in ("higher","lower"):env[CH_AT*50:,2]+= .00150 if kind=="higher"else -.00150
    if kind=="gain":env[CH_AT*50:,14]=.65
    if kind=="rough":tr["noise"][1:]*=3.
    return tr

def state_test(tr,z,j,kind,detail=False):
    tr=setting(tr,kind)
    o=tr["sim"];o.restore(tr["initial"])
    ref=tr["ref"]
    est=Observer(tr,z,j)
    last=ref["last"].copy();integral=0.;prior=0.
    alt=Delayed(tr,z,j,"static",None,ALT_S)
    kt=o.args[0][24:30].copy()
    reference=kind=="reference"
    correction=np.array([1.06,.94,1.06,.94,1.06,.94])
    frames=[];labels=[];cmd=[];flags=[]
    try:
        for k in range(LC):
            if k==CH_AT and kind=="conversion":
                # True motor torque constant changes, observer remains at the nominal value.
                o.args[0][24:30]=kt*correction
            y=o.x[OBS]+tr["noise"][k]
            if kind=="sensor"and k>=CH_AT:y[6:]*=correction
            v=est.read(k,y,last,integral)
            frames.append((v["x"],v["base"],v["mechanics"][:6]))
            labels.append(true_point(tr,prior,k))
            if reference:
                f,p=static_force(tr["geo"],alt.pair,est.m,y)
                last,integral,flag=policy(ref,k,y[:6],p,last,f,integral,NORMAL_GAIN)
            else:
                committed=alt.committed.copy()
                last,flag,_=alt.act(k,y)
                np.testing.assert_array_equal(last,committed)
                integral=alt.integral
            cmd.append(last)
            step=o.step(last,tr["real"][50*k:50*k+50])
            assert abs(step[0,50]-labels[-1][0])<1.e-8
            np.testing.assert_allclose(step[0,32:38],labels[-1][8:14],atol=1.e-10,rtol=1.e-10)
            prior=step[:,50].mean()
            flags.append((flag,step[:,71].max(),step[:,57].max()))
    finally:
        o.args[0][24:30]=kt
    assert np.max(abs(np.diff(cmd,axis=0)))<.02500001
    x={k:np.stack(raw)for k,raw in zip(("x","prior","baseline"),zip(*frames))}
    true=dict(y=np.stack(labels),quality=np.stack(flags))
    if detail:return x,true,np.stack(cmd)
    return x,true

def challenge(i,seed=CH_SEED):
    law=C_DRIVER[i%4];h=common(seed,i,0)
    tr=trial(seed,i,law,"linear",shared=h)
    z,j=calibrate(tr)
    obs=[];truth=[];commands=[]
    for name in B_CASES:
        a=tr
        if name=="spatial":a=trial(seed,i,law,"spatial",shared=h)
        if name in ("weak","strong"):
            a=trial(seed,i,law,"linear",strength=1.0 if name=="weak"else 3.0,shared=h)
        d,y,u=state_test(a,z,j,name,True)
        if name=="lagged":d0=d;y0=y;u0=u
        if name in ("higher","lower","conversion","gain"):
            for key in d:np.testing.assert_array_equal(d0[key][:CH_AT+1],d[key][:CH_AT+1])
            np.testing.assert_array_equal(y0["y"][:CH_AT],y["y"][:CH_AT])
            np.testing.assert_array_equal(u0[:CH_AT+2],u[:CH_AT+2])
        if name=="sensor":
            np.testing.assert_array_equal(y0["y"][:CH_AT+2],y["y"][:CH_AT+2])
            np.testing.assert_array_equal(u0[:CH_AT+1],u[:CH_AT+1])
        if name=="absent":assert np.max(abs(y["y"][:,0]))==0.
        if name=="reference" and i<16:
            old,labels=contact_record(tr,z,j,False)
            for key in d:np.testing.assert_array_equal(old[key],d[key])
            np.testing.assert_array_equal(labels["y"],y["y"])
        obs.append(d);truth.append(y);commands.append(u)
    assert np.isfinite(np.stack(commands)).all()
    plant.robot.cache_clear()
    return pack(obs),pack(truth)
