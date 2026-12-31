"""Prepare in the contact ramp, then revise after five actual or estimated packets.
The information reward uses only hypothesized currents and differences in predicted late decisions."""
from wg_paths import (FILES,basis,model,variant,bundle,projection,aim,plan,approve,shrink,play,
        T,START,support,norm,unit,scenarios,replay_horizon,np,controller,init_world,state)
from wg_world import single,load
from zr_mask import blind
from zx_joint import packet,compute,Bforecast,Cforecast,cdata,proposal,checked
from mx_wdtrial import TRAIN,step,retained,smaller,inputs,predict,load as load_field
from mx_zxprice import PX
from zh_bank import setup
from zk_solve import belief
from zu_search import solve
from dx_phase import NOISE
from mx_flow import DIR
from mx_wggrade import COMP
PRE=FILES+TRAIN+PX+COMP+("wg_decision.py","zr_mask.py","mx_wggrade.py",DIR/"wggrade/summary/done.json")
def measure(w):
    H=[];x=[]
    for j in (0,8):
        v=replay_horizon(dict(w,basis=np.ascontiguousarray(basis()[:,j:j+8])),tangent=True,trace=True)
        # The contour at k is affected by the packet in the following command, never the reverse.
        x.append((v["history"][300:500:50,12:18]/NOISE[6:]).ravel())
        H.append((v["series"][300:500:50,3:9]/NOISE[None,6:,None]).reshape(-1,48))
    np.testing.assert_array_equal(x[0],x[1])
    return x[0],np.hstack(H)
def separation(a,d,bank,validate=False):
    ref=[bank[i]for i in (0,3,4)]
    V=[];H=[];actions=[]
    for b in ref:
        x,p=measure(b["w"])
        V.append(x);H.append(p)
        z=aim(a,d,[b],span="late")
        actions.append(unit(z.ravel()))
    pairs=[(0,1),(0,2),(1,2)]
    weights=np.array([norm(actions[i]-actions[j])**2 for i,j in pairs])
    if weights.sum()<1.e-10:return None,0.,0.
    weights/=weights.sum()
    def reward(vectors):
        return sum(w*np.log1p(np.mean((vectors[i]-vectors[j])**2))for w,(i,j)in zip(weights,pairs))
    gradient=0.
    for w,(i,j)in zip(weights,pairs):
        r=V[i]-V[j]
        gradient=gradient+w*2.*r@(H[i]-H[j])/(len(r)+r@r)
    err=0.
    if validate:
        v=unit(np.random.default_rng(63011).normal(size=96))
        z=basis()@v.reshape(16,6)
        values=[]
        for sign in (-1.,1.):
            x=[(replay_horizon(q["w"],sign*1.e-7*z,trace=True)["history"][300:500:50,12:18]/NOISE[6:]).ravel()for q in ref]
            values.append(reward(x))
        diff=(values[1]-values[0])/2.e-7
        err=float(abs(diff-v@gradient)/max(1.,abs(diff),abs(v@gradient)))
    return gradient,float(reward(V)),err
def prepare(a,d,mu,variants=True,check=False):
    base=model(a,d,mu)
    w=scenarios(base);bank=[bundle(v)for v in w]
    g,score,gap=separation(a,d,bank,check)
    def z(k=5,**kw):return plan(a,d,bank[:k],**kw)[0]
    full=z();short=z(span="front");info=z(span="front",reward=g,weight=.90)
    out=dict(hold=np.zeros((49,6)),five=full,small=shrink(a,d,bank[:5],full),
             early=short,active=info)
    if variants:
        phys=[bundle(v)for v in scenarios(model(a,d))[:5]]
        mat=[bundle(v)for v in scenarios(model(a,d,mu,material=True))[:5]]
        out.update(physics=plan(a,d,phys)[0],surface=plan(a,d,mat)[0],single=z(1),noise=z(3),seven=z(7),
            equal=z(pose=1.),no_pose=z(pose=0.),late=z(span="late"),brief=z(span="brief"),
            dual_full=z(reward=g,weight=.90))
    return out,dict(gap=gap,information=score,gradient=norm(g)if g is not None else 0.)
def masked(s,m,w,r,i,u):
    a=controller(s,m,w);env=init_world(s,r,i,2)
    obs=[];cmd=[]
    try:
        for k in range(20):
            y=env.sensed(k);obs.append(y.copy())
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            v=a.step(k,y)[0];cmd.append(v.copy())
            if k==14:a.ctrl.pi.preview[14:63]+=u
            if k<19:env.advance(k,v)
    finally:env.reset_parameters()
    return blind(a,obs,cmd)
def final(a,d,n,prior,B,C,learned=None):
    ctx=compute(packet(a,d,n),prior);x=ctx[-1]
    b=Bforecast(x,B);c=Cforecast(cdata(x),C)
    original=checked(ctx,proposal(ctx,b,c,"strict"),b)
    if learned is None:return original
    scene=predict(inputs(x),learned)[0,0]
    A,direction=retained(ctx,b,c)
    z,_=step(ctx,b,c,A,direction,scene)
    return smaller(ctx,z,.65)
def feed(s,m,w,r,i,u,n,prior,B,C,learned=None):
    observed=play(s,m,w,r,i,u,prepare=True)
    shadow=masked(s,m,w,r,i,u)
    np.testing.assert_array_equal(observed[1]["cmd"][:20],shadow[1]["cmd"][:20])
    q=[final(a,d,n,prior,B,C,learned)for a,d in (shadow,observed)]
    return q,belief(observed[1],n)[0][-1],observed[1]["cmd"]
