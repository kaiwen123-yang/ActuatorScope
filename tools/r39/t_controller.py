"""Single-stream, simulation-only interface for the validated TDG braking policy.

No hardware, asset upload or training is initiated here. The active-probe branches in TAD/TAE
remain research ablations. The default here uses naturally occurring evidence.
"""
from types import SimpleNamespace
import numpy as np
from mx_policy import Brake
from tl_plant import Causal,step_command
from tn_kin import Geometry,prepare,model_vector,identify
from taa_control import network,infer
from tag_system import install,finish
from mx_yadirect import bound
from tda_tangent import prior,prediction
from tdd_wave import virtual
from mx_tdbfit import models,correct

UNSUPPORTED=np.r_[25:37,49:67]
MODES=("supported","initial","transfer","no_dead","classic4")
def load_models():
    """Call once on D57. Weights are verified by the upstream loaders, then frozen."""
    return network(),models("transfer")
class BrakingController:
    """A known reset and 48 packets, each 50 ms apart. Consume one real packet per call.

    The host may decline an upper update by passing accept=False at packet 10 or 24.
    Computing on this thread is synchronous. A wall-clock host must implement its own
    scheduling and validation. See taf_clock.py and ts_clock.py for the tested hosts.
    """
    def __init__(self,q0,reference,task_xyz,stop_ms,models0,mode="supported"):
        if mode not in MODES:raise ValueError(mode)
        q,ref,goal=[np.asarray(a,dtype=float).copy()for a in (q0,reference,task_xyz)]
        if q.shape!=(6,) or ref.shape!=(2400,6)or goal.shape!=(2400,3):raise ValueError("Invalid reference dimensions")
        if stop_ms not in (350,450,600)or not all(np.isfinite(t).all()for t in (q,ref,goal)):
            raise ValueError("Use the standard TDG braking task")
        if np.max(abs(ref[:500]-q))>1.e-12:raise ValueError("The initial reference must equal the reset angle")
        self.mode=mode;self.nets=models0;self.q=q;self.ref=ref[::50].copy()
        self.goal=goal;self.span=int(stop_ms);self.k=0
        self.law=Brake(Geometry(q),"lead",ref)
        self.reader=Causal(q,"brake",np.array([0.,0.,-1.]))
        self.base=np.tile(q,(48,1));self.change=np.zeros_like(self.base)
        self.h={k:[]for k in ("obs","x","pri","geometry")}
        self.co=prepare(q,self.ref,knots=4)
        self._bank=None;self._before=None;self._issued=[]
        self.log=[]
    def _view(self,k):
        return SimpleNamespace(q=self.q,geo=self.reader.g,obs=np.stack(self.h["obs"]),
             x=np.stack(self.h["x"]),pri=np.stack(self.h["pri"]),geometry=np.stack(self.h["geometry"]),
             cut=k,cmd=(self.base+self.change).copy(),mass=self.law.estimate,goal=self.goal,ref=self.ref,span=self.span)
    def _infer(self,d):
        if not np.array_equal(d.cmd[:10],np.broadcast_to(self.q,(10,6))):
            raise ValueError("Only the known constant-command prefix was validated")
        if self.mode=="classic4":
            return [identify(d,self.co,k,None,4,0.) for k in (0,2)]
        main,head=self.nets
        base,x=prior(d,self.co,main)
        # x includes the learned initial coordinate vector immediately after the 67 fitted coordinates.
        start=x[81:148].copy();start[7:]=0.
        smooth=infer(d,self.co,None,0,start,1)
        z=base.copy()
        if self.mode!="initial":
            z=correct(head,x,base,.5)
            if self.mode=="supported":z[UNSUPPORTED]=base[UNSUPPORTED]
            if self.mode=="no_dead":z[55:61]=base[55:61]
        return [smooth,(model_vector(d.geo,z,2),dict(z=z))]
    def _commit(self,k,add,decision,proof):
        earliest=16 if k==10 else 30
        proposal=self.change+add
        full=self.base+proposal
        ok=(not add[:earliest].any() and np.isfinite(full).all() and
            abs(proposal).max()<.001500001 and abs(full-self.q).max()<.120000001 and
            abs(np.diff(full,axis=0)).max()<.025000001)
        used=bool(ok and decision)
        if used:self.change=proposal
        self.log.append(dict(packet=k,first_mutable=earliest,accepted=used,changed=bool(used and add.any()),
                      peak_rad=float(abs(add).max()),solver=np.array(proof).tolist()))
    def tick(self,packet,accept=True):
        """Consume [q1..q6 (rad), i1..i6 (A)] and return this tick's already committed command (rad)."""
        y=np.asarray(packet,dtype=float)
        if y.shape!=(12,)or not np.isfinite(y).all():raise ValueError("Invalid sensor packet")
        k=self.k
        if k>=48:raise StopIteration
        wire=(self.base[k]+self.change[k]).copy()
        a,b,c=self.reader.measure(k,y,wire,np.r_[self.goal[k*50],0.])
        for name,v in zip(self.h,(y,a,b,c)):self.h[name].append(v.copy())
        if k<10:
            self.base[k+1],_=step_command(self.law,k,y,self.base[k],self.reader.axis,0.,(.12,.025))
            if k==9:
                for t in range(10,47):
                    self.base[t+1],_=step_command(self.law,t,np.zeros(12),self.base[t],self.reader.axis,0.,(.12,.025))
        if k==10:
            self._before=self._view(k)
            self._bank=self._infer(self._before)
            u,proof=install(self._before,self.co,self._bank)
            self._commit(k,u,accept,proof)
        elif k==24:
            v,_,proof=finish(self._view(k),self.co,self.base,self._bank)
            self._commit(k,v,accept,proof)
        self._issued.append(wire.copy());self.k+=1
        return wire
    def snapshot(self):
        """Return the two fitted model states at packet 10, each with its last issued command."""
        if self._bank is None:raise RuntimeError("No initial decision yet")
        from ty_belief import snapshot
        return [snapshot(self._before,self.co,p)for p,_ in self._bank]
    def preview(self,alternative="hold",hypothesis=1):
        """Query the frozen packet-10 belief at any later time, without consuming another sensor packet.

        A fixed alternative contains the 32 future commands from packet 16. A feedback alternative is one of
        'position' or 'velocity'. Each policy observes only the simulated angle of its own branch.
        """
        if self._bank is None:raise RuntimeError("No initial decision yet")
        if hypothesis not in (0,1):raise ValueError("Unknown actuator hypothesis")
        d=self._before
        z=self._bank[hypothesis][1]["z"].copy()
        def make(geo,theta,mode):
            return model_vector(geo,theta,(0,2)[hypothesis])
        act=bound(virtual,model_vector=make)
        evaluate=bound(prediction,model_vector=make)
        if isinstance(alternative,str):
            if alternative=="hold":u=d.cmd.copy()
            elif alternative in ("position","velocity"):
                u,_=act(d,self.co,z,int(alternative=="velocity"))
            else:raise ValueError("Unknown virtual feedback")
        else:
            x=np.asarray(alternative,dtype=float)
            if x.shape!=(32,6)or not np.isfinite(x).all():raise ValueError("Expected 32 x 6 finite commands")
            u=np.concatenate((d.cmd[:16],x))
            if abs(u-self.q).max()>.120000001 or abs(np.diff(u,axis=0)).max()>.025000001:
                raise ValueError("Command limit")
        y=evaluate(d,self.co,z,u,False)
        return dict(commands=u[16:].copy(),q=y[:,:6],current=y[:,6:12],velocity=y[:,12:18],
          torque=y[:,18:24],mean_load=y[:,24],peak_current=y[:,25:31],peak_torque=y[:,31:37])
