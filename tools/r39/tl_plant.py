"""Shared calibration-free observation interface, four synthetic tasks and two gain interventions."""
from mx_tasks import schedule,Z,ZERO,PERIOD
from mx_policy import controller as law
from mx_core import Geometry,plant,mj,clip_command,source_files
from dx_plant import Device,NOISE
from dx_hidden import hidden_profile,hidden_fn
import numpy as np

TASKS=("brake","lift","pad","pull")
LENGTH=(48,72,76,74)
CUT=(13,36,41,43)
CONTROL=("lead","kinetic","damped","guard")
GROUP={"fit":((4860011,1536),),"cal":((4860021,192),),"dev":((4860031,192),(4860032,192))}
STRIDE=4
STEPS=76
SEEN=("memory","rate","round","compress")
UNSEEN=("play","reversal")
SRC=tuple(source_files())+("mx_policy.py","mx_tasks.py","dx_plant.py","dx_hidden.py","tl_plant.py","mx_flow.py",
                         "mx_tmux.sh","zk_pool.py","qx_queue.py")
def population(group):
    return tuple((r,i)for r,n in GROUP[group]for i in range(n))
def material(r,i,task,h,group,case=None):
    q,_,delta=plant.sample(r,i)
    g=np.random.default_rng([r,i,86401])
    mass=g.uniform(.14,.52)
    cases=(int(g.choice([350,450,600])),("same","lower")[(i//4)%2],
           ("carry","handover")[(i//8)%2],("normal","drop")[(i//16)%2])
    c=cases[TASKS.index(task)]if case is None else case
    k=g.uniform(570.,1220.)if task!="pull"else g.uniform(480.,920.)
    sign=float(g.choice([-1.,1.]))
    a=schedule(task,q,delta,mass,c,k,sign)
    lawset=UNSEEN if group=="dev"else SEEN
    program=lawset[i%len(lawset)]
    gain=g.uniform(.10,.235)*g.uniform(.85,1.15,6)
    return a,program,1.+gain*(-1. if h==0 else 1.)
def system(tr,profile,seed,index,density):
    body=Device(tr.q0,tr.delta,tr.mass if tr.task=="brake"else 0.,hidden_profile(seed,index,profile),density)
    if profile not in ("memory","rate","play"):body.fn=hidden_fn(profile)
    return body
def task_axis(tr):
    if tr.task in ("lift","brake"):return -Z
    return tr.axis
def kick(g,axis,j,dose):
    if not 4<=j<=7 or not dose:return ZERO
    a=axis@g.J0
    v=a/np.maximum(.05,abs(a).max())+.25*np.array([.7,-.6,-.8,1.,.3,-.4])
    return dose*(1.,-.35,-1.,.35)[j-4]*v/abs(v).max()
def step_command(policy,k,y,issued,axis,dose,lim,extra=None):
    # Only a task reference (not the hidden surface) is embedded in the baseline policy.
    cmd,limited,_=policy.act((k+1)*50,y[:6],y[6:],None)
    pulse=kick(policy.g,axis,k+1,dose)
    if extra is not None:pulse=pulse+extra
    final,clipped=clip_command(cmd+pulse,issued,policy.g.q0,*lim)
    policy.last=final.copy()
    return final,limited or clipped
class Causal:
    """Input consists of the previous issued action, q, i, public task references and nominal geometry."""
    def __init__(self,q0,task,axis):
        self.g=Geometry(q0);self.task=task;self.axis=axis;self.q0=q0.copy()
        self.old=None;self.v=ZERO.copy();self.prev=ZERO.copy();self.cmd=q0.copy()
    def measure(self,k,y,u,target):
        q=y[:6];amps=y[6:];g=self.g
        v=ZERO.copy()if self.old is None else (q-self.old)/.05
        acc=(v-self.v)/.05
        M,b,_,J,p=g.terms(q,v)
        # The known payload attachment in the braking benchmark is at the nominal TCP.
        if self.task=="brake":
            body=g.data.body("link6")
            pos=body.xpos+body.xmat.reshape(3,3)@(plant.POINT-np.array([.035,0.,0.]))
            mj.mj_jac(g.model,g.data,J,None,pos,g.model.body("link6").id)
        damping=g.model.dof_damping
        rotor=plant.KT*amps-plant.JROT*acc-plant.BA*v
        net=M@acc+b+damping*v-rotor
        jac=self.axis@J
        f=jac@net/(jac@jac+1.e-5)
        fstat=jac@(b-plant.KT*amps)/(jac@jac+1.e-5)
        pext=J@np.linalg.solve(J.T@J+.006**2*np.eye(6),net)
        fact=self.axis@pext if self.task=="brake"else f
        pri=np.r_[v,rotor,pext if self.task=="brake"else self.axis*f,fact]
        z=np.r_[np.eye(4)[TASKS.index(self.task)],k/76.,self.axis,self.q0,q-self.q0,amps,
                self.cmd-q,u-q,u-self.cmd,self.cmd-self.q0,v,acc,rotor,b,jac,
                p-g.p0,target[:3]-p,target[3],f,fstat,pext,net]
        self.old=q.copy();self.v=v.copy();self.cmd=u.copy()
        return z,pri,np.r_[M.ravel(),b,damping,J.ravel()]
def labels(body,tr,z):
    a=z[0];q=a[12:18];w=a[18:24];torque=a[32:38]
    M,b,_,J,p=plant.terms(body.model,body.data,q,w)
    rhs=torque-b-body.model.dof_damping*w+J.T@a[54:57]
    acc=np.linalg.solve(M,rhs)
    if tr.task=="brake":
        force=a[87:90];target=-force[2]
    else:
        force=a[54:57];target=a[51]if tr.task=="lift"else a[50]
    return np.r_[w,torque,force,target,acc]
def noise(r,i,n,repeat=0,after=25):
    x=np.random.default_rng([r,i,86402]).normal(size=(n,12))*NOISE
    if repeat:x[after:]=np.random.default_rng([r,i,86403,repeat]).normal(size=(n-after,12))*NOISE
    return x
def play(tr,profile,gain,r,i,dose,sub=2,repeat=0,policy=None,action=None,raw=False):
    body=system(tr,profile,r,i,sub)
    kind=TASKS.index(tr.task);ax=task_axis(tr)
    limit=(.32,.036)if tr.task=="pull"else(.12,.025)
    if policy is None:policy=law(tr,CONTROL[kind],sensor=False,rate=.35)
    assert not policy.sensor
    observer=Causal(tr.q0,tr.task,ax);cmd=tr.q0.copy();tape=[];obs=[];boots=[];physics=[];truth=[];times=[];clips=[];full=[]
    ps=body.args[0][30:36].copy()
    inputs=noise(r,i,LENGTH[kind],repeat)
    for k in range(LENGTH[kind]):
        if k==2:body.args[0][30:36]=ps*gain
        y=np.r_[body.x[12:18],body.x[24:30]]+inputs[k]
        u=cmd.copy();x,prior,geom=observer.measure(k,y,u,tr.target[k*50])
        tape.append(u);obs.append(x);boots.append(prior);physics.append(geom)
        if k+1<LENGTH[kind]:
            extra=action(k,x,prior,geom)if action is not None else None
            cmd,hit=step_command(policy,k,y,u,ax,dose,limit,extra)
        else:hit=False
        clips.append(hit)
        z=body.step(u,tr.e[50*k:50*k+50])
        full.append(z);truth.append(labels(body,tr,z))
        signed=z[:,np.r_[24:30,32:38]]
        times.append(np.r_[z[:,50].mean(),z[:,51].mean(),z[:,52].mean(),z[:,57].max(),
                           np.sqrt(np.mean(signed*signed,0)),z[:,59:71].max(0),z[:,71].max()])
    slots=dict(x=obs,prior=boots,physics=physics,cmd=tape,y=truth,interval=times)
    out={k:np.pad(np.asarray(v),((0,STEPS-len(v)),(0,0)))for k,v in slots.items()}
    assert all(np.isfinite(x).all()for x in out.values())
    if raw:return out,np.vstack(full),np.asarray(clips)
    return out
def pack(v):return {k:np.stack([d[k]for d in v])for k in v[0]}
def parent(r,i,group):
    subjects=[]
    for task in TASKS:
        role=[]
        for h in (0,1):
            tr,name,gain=material(r,i,task,h,group)
            values=pack([play(tr,name,gain,r,i,d)for d in (0.,.0016,-.0016)])
            for k in ("x","prior","cmd","y"):
                assert np.array_equal(values[k][:,:4],np.broadcast_to(values[k][:1,:4],values[k][:,:4].shape)),k
            role.append(values)
        a=pack(role)
        assert np.array_equal(a["x"][0,:,:3],a["x"][1,:,:3])
        subjects.append(a)
    plant.robot.cache_clear()
    return {k:v.astype("f")for k,v in pack(subjects).items()}
