"""Input boundary for the shared-actuator observer and 10 ms feedback preview.
The proposal receives only observations through k=19 and a hypothesized gain. Routing uses k<=24.
"""
from jx_episode import (init_law,init_world,load_control,sw_sample,ENV_FILES,plant,apply_now,evaluate_contact)
from jx_control import candidates,HYPOTHESES,replay_horizon,motion_scales,ReadLaw,CausalArm
from jx_transfer import observe_cut,reserved_basis
from dx_duet import pack,save
from mx_flow import DIR,verify
import numpy as np

KV_SRC=ENV_FILES+("jx_transfer.py","kv_feedback.py",DIR/"jxfast/summary/done.json")
KV_SPLITS={"fit":(4030011,360),"check":(4030012,72)}
KV_SEEDS=(43201,43202,43203)
KV_ARMS=("base","forward","reverse","early")
def kvid(split,i):return 4*(i//2)+i%2 if split=="fit"else i
def windows(s):return s.reshape(-1,10,*s.shape[1:])
def combine(y,p,u):
    # 0:15 signed means, 15:30 second moments, 30:43 maxima, 43:49 emitted positions.
    return np.column_stack((windows(y).mean(1),windows(y*y).mean(1),windows(p).max(1),windows(u).mean(1)))
def measured(v,goal,issued):
    f=v[:,50]-goal[:,3]
    y=np.column_stack((f,1000.*(v[:,44:46]-goal[:,:2]),v[:,24:30],v[:,32:38]))
    return combine(y,np.column_stack((v[:,57],v[:,59:71])),np.repeat(issued,50,axis=0))

def virtual(m,move):
    r=replay_horizon(m,move,trace=True)
    v=r["history"];goal=m["inputs"][4]
    y=np.column_stack((v[:,0]-goal[:,3],1000.*(v[:,3:5]-goal[:,:2]),v[:,12:24]))
    p=np.column_stack((v[:,0],abs(v[:,12:24])))
    return combine(y,p,v[:,6:12]),r["y"]

class Recorded(ReadLaw):
    def __init__(self,role,wires):
        super().__init__(role,wires);self.memory=[];self.raw=[]
    def step(self,d):
        now=d["signal"];prior=d["prior"];aux=d["aux"]
        q,theta=self.net.read(d)
        f=float(q[0]);local=float(aux[23]);self.bias=.8*self.bias+.2*(f-local)
        joint=np.stack([now,d["tare"],q[2:8],q[8:14],prior[2:8],prior[8:14],
              theta[1:7],aux[16:22],aux[25:31],d["split"][1:7]],-1)
        self.memory.append(np.asarray(self.net.h).copy())
        self.raw.append(np.r_[f,local,d["static"][0],q[1],self.bias,theta[0],joint.ravel()])
        return f,local+max(self.bias,0.)
def build_agent(sample,models,pulse=False):
    a=init_law(sample,models[0],"fuse",True,pulse)
    a.sensor=Recorded("fuse",models[0])
    return a

def generate_moves(column,seed,i):
    rng=np.random.default_rng([seed,i,51])
    v=reserved_basis(5)
    a=rng.choice([-1.,1.],48)*column*rng.uniform(.35,1.4)
    b=rng.normal(size=(8,6)).clip(-1.,1.)*column.reshape(8,6)
    b[3:]=0.
    m=np.stack([v@q.reshape(8,6)for q in (a*0,a,-a,b.ravel())])
    assert not m[:,:5].any()
    return m

def actual(sample,models,seed,i,sub,move,steady=False,origin=False,pulse=False,repeat=0):
    a=build_agent(sample,models,pulse)
    env=init_world(sample,seed,i,sub,repeat)
    if steady:env.c["kp"][:]=1.
    frames=[];wire=[];ms=[];flags=[];sensors=[];ctx=None
    try:
        for k in range(64):
            y=env.sensed(k)
            if not k:a.start_step(y,sample[0]["d"]["m0"],sample[3])
            u,now,sig,flag=a.step(k,y)
            if k==19 and origin:ctx=(a.predict(),observe_cut(a))
            if k==24:
                h=a.infer(models[2])
                if abs(move).max()>1.e-10:flag=apply_now(a,u,move,y)
            frames.append(env.advance(k,u));wire.append(u);flags.append(flag);ms.append(sig);sensors.append(y)
    finally:env.reset_parameters()
    v=np.vstack(frames);cmd=np.stack(wire)
    raw=np.stack(a.sensor.raw);memory=np.stack(a.sensor.memory)
    vals=evaluate_contact(a.ref,(v,np.array(ms),np.r_[False,flags[:-1]],np.zeros(64),cmd))
    trace=measured(v,a.ref["request"],cmd)
    truth=np.column_stack((v[::50,50],v[::50,18:24],v[::50,32:38]))
    np.testing.assert_allclose(trace[:,30:].max(0)[:13],vals[np.r_[4,28:40]],atol=1.e-9)
    np.testing.assert_allclose(np.sqrt(trace[:,18:30].mean(0)),vals[16:28],atol=1.e-9)
    legal=dict(obs=raw,hidden=memory,issued=cmd,sensed=np.stack(sensors),hyp=h)
    label=dict(measured=trace,state=truth,values=vals)
    return legal,label,ctx

def experiment(part,j,models):
    seed=KV_SPLITS[part][0];i=kvid(part,j)
    # Alternate estimated gain changes in both signs, using the same independent parent and tape.
    trial=sw_sample(seed,i)
    key=12*(1+(i//12)%2)+i%12+36*(i//24)
    # Latent variation is derived only from this environment key. No key enters the predictor.
    A=[];T=[]
    for b in range(2):
        x,t,packet=actual(trial,models,seed,key,2,np.zeros((44,6)),steady=b==0,origin=True)
        cut,history=packet
        if b==0:
            center=candidates(cut,models[1]["fuse"],models[3],0.)[0]
            col=motion_scales(replay_horizon(center))
            moves=generate_moves(col,seed,i)
        else:
            for name in ("issued","sensed","hidden","obs"):np.testing.assert_array_equal(A[0][name][0,:20],x[name][:20])
        world=candidates(cut,models[1]["fuse"],models[3],HYPOTHESES[x["hyp"]])[0]
        legal=[];targets=[]
        for k,move in enumerate(moves):
            pred,stats=virtual(world,move)
            if k==0:u,v=x,t
            else:u,v,_=actual(trial,models,seed,key,2,move,steady=b==0)
            for name in ("issued","sensed","hidden","obs"):np.testing.assert_array_equal(u[name][:25],x[name][:25])
            assert u["hyp"]==x["hyp"]
            np.testing.assert_array_equal(v["measured"][:125],t["measured"][:125])
            legal.append(dict(u,preview=pred,estimated=stats))
            targets.append(v)
        A.append(pack(legal));T.append(pack(targets))
    plant.robot.cache_clear()
    X=pack(A);Y=pack(T)
    return dict(**X,moves=moves),dict(**Y,parent=i)
