"""Offline single-motor ABC controller. No plant, label, device address or simulator input at inference."""
from base39 import *
import torch as t
import host_motor39 as host
import prepare_choice39 as routing
from prepare_choice39 import train,pred,d,AMPLITUDE,ACTIONS
from host_motor39 import tensor
import laws37

READY=host.ROOT/"proof/controller_check.json"


def source():
    return {**host.source(),**routing.source(),**signed(__file__,laws37.__file__)}


def one_head(kind,method,seed):
    f,_,r=train.paths(kind,method,seed)
    assert read(train.LOCK)["models"][f.stem]==sha(r)and read(r)["model"]==sha(f)
    a=t.load(f,map_location="cpu",weights_only=True)
    model=train.build(kind)
    model.load_state_dict(a["net"])
    return model.eval(),a["center"],a["scale"]


@t.inference_mode()
def readout(group,x,kind):
    a=tensor(x.reshape(-1,x.shape[-1]))
    outputs=[]
    for f,mu,unit in group:
        y=f(((a-mu)/unit).clamp(-8.,8.))
        z=y.sigmoid()if kind=="signal"else t.cat((2.*y[:,:2],y[:,2:].sigmoid()),-1)
        outputs.append(z.numpy())
    return np.mean(outputs,axis=0,dtype="d").reshape(*x.shape[:-1],-1)


class Bundle:
    """Load authenticated local weights once. The optional worker count applies to the CPU dynamics."""
    def __init__(self,seed,method="arrival",workers=2):
        if seed not in SEEDS or method not in ("arrival","before"):
            raise ValueError("unknown locked controller")
        host.setup()
        self.key=method
        self.seed=seed
        self.backbone=host.base.fetch("joint",seed,"cpu")
        f,_,r=host.arrival.files(method,seed)
        assert read(pred.trained.LOCK)["weights"][f.stem]==sha(r)
        self.actor=host.load_actor(method,seed,workers)
        self.value=[one_head("value",method,s) for s in SEEDS]
        self.signal=[one_head("signal",method,s) for s in SEEDS]
        self.channel=routing.calibrated(method)
        self.commands=tensor(ACTIONS)[None]
        self.menu=pred.menu().astype("d")
        self.menu_tensor=tensor(self.menu)


def physically_expand(bundle,x,options):
    """A single prefix is selected before any realized task sign is supplied."""
    head,end=pred.launch(x,bundle.actor,bundle.commands,pred.LOADS)
    repeat=lambda v:v[:,:,None].expand(1,7,2,2,*v.shape[3:]).reshape(28,*v.shape[3:])
    z,h,prev,packet=map(repeat,end)
    goals=tensor(options)
    task=goals[:,None,:,None].expand(1,7,2,2,20).reshape(28,20)
    offset=bundle.menu_tensor[None].expand(28,-1,-1)
    series=bundle.actor.simulate((z[:,None],h[:,None]),prev,packet,task,offset)[:,:,0].reshape(1,7,2,2,17,20,11)
    assert t.equal(series[:,:,:,:,0],series[:,:,:,:,1])
    between=head[:,:,None,:,None].expand(1,7,2,2,17,8,11)
    tape=t.cat((between,series),5)
    target=t.cat([t.zeros(1,2,8),goals],2)
    charge=host.base.metrics(tape.permute(0,2,1,3,4,5,6).reshape(2,7,2,17,28,11),target.reshape(2,28))
    y=dict(head=head[...,1:7],end=end[0][...,:8],current=x[0],final=series[...,4:7],
            cost=charge.reshape(1,2,7,2,17,9).transpose(1,2),peak_time=tape[...,9].argmax(-1).float())
    return {k:a.numpy()for k,a in y.items()}


class SingleMotor:
    """One prepared 28-frame task. Calls consume exactly one complete command/packet pair at a time."""
    def __init__(self,bundle,history_u,history_y,calibration):
        self.bundle=bundle
        self.observer=host.History(bundle.backbone,history_u,history_y,calibration)
        self.tick=156
        self.pending=None
        self.task=None
        self.route=None
        self.replies=[]

    @t.inference_mode()
    def begin(self,commands,packets,options,rule="active"):
        if self.tick!=156 or rule not in routing.FIRST:
            raise ValueError("out of sequence or unknown preparation rule")
        goals=host.check_array(options,(2,20))
        if not np.array_equal(goals[0],-goals[1]):
            raise ValueError("two opposite launch options are required")
        z=host.check_array(commands,(4,))
        if z[-1]!=0.:
            raise ValueError("preparation begins at the declared zero command")
        self.observer.extend(z,packets)
        x=self.observer.read(np.zeros(20))
        v=dict(cmd=self.observer.cmd[None],packet=self.observer.packet[None],options=goals[None])
        self.input=v
        q=physically_expand(self.bundle,x,v["options"])
        self.physical=q
        a=train.value(v,q,self.bundle.key)
        self.price=readout(self.bundle.value,a,"value")
        self.price[:,0,:,:,:2]=0.
        utility=self.price[...,1]-.5*(self.price[...,2]+self.price[...,3])
        self.plan=routing.value_matrix(utility,self.bundle.channel)
        self.route=int(self.plan["choice"][0,routing.FIRST.index(rule)])
        self.tick=160
        self.last=float(z[-1])
        self.previous=np.asarray(packets[-1],dtype="d").copy()
        return dict(prefix=self.route,commands=ACTIONS[self.route].copy(),
               predicted_extra_mrad=float(self.plan["benefit"][0]),
               direct=int(self.plan["choice"][0,1]))

    def issue(self,tick):
        if self.pending is not None or tick!=self.tick or self.route is None or not 160<=tick<188:
            raise ValueError("expected one unissued frame")
        if tick<168:
            cmd=float(ACTIONS[self.route,tick-160])
        else:
            if self.task is None:
                raise ValueError("the direction cue has not arrived")
            idx=tick-168
            cmd=float(laws37.reference_action(laws37.CONTINUE,self.previous,self.goal[idx],0.,self.last,
                  self.bundle.menu[self.choice,idx])[0])
        if not np.isfinite(cmd)or abs(cmd)>.1500001 or abs(self.last-cmd)>.0470001:
            raise ValueError("command outside the simulated task bounds")
        self.pending=cmd
        return cmd

    def receive(self,tick,issued,packet):
        if tick!=self.tick or self.pending is None or issued!=self.pending:
            raise ValueError("missing, duplicate, or mismatched issued command")
        y=host.check_array(packet,(3,))
        if tick<168:
            self.replies.append(y)
        self.previous=y
        self.last=float(issued)
        self.pending=None
        self.tick+=1

    def signal_features(self):
        if len(self.replies)!=8:
            raise ValueError("eight observed preparation packets required")
        packet=np.array(self.replies)
        earlier=self.physical
        # This is exactly the one observed prefix. There is no unchosen packet array in the API.
        p=self.route
        prior=earlier["head"][0,p,:,:,:3].astype("d")
        dq=np.arcsinh((packet[None]-prior)/np.array([.002,.12,.08]))
        one=np.concatenate([train.local(self.input)[0],earlier["current"][0],ACTIONS[p],prior.reshape(-1),
                           packet.reshape(-1),dq.reshape(-1),(dq**2).mean((1,2))])
        assert one.shape==(185,)
        return one[None].astype("f")

    @t.inference_mode()
    def cue(self,sign,read=True):
        if self.tick!=168 or self.pending is not None or self.task is not None or sign not in (-1,1):
            raise ValueError("exactly one cue must follow completion of the preparation phase")
        self.task=0 if sign==1 else 1
        self.goal=self.input["options"][0,self.task].copy()
        p=self.route
        if read:
            score=float(readout(self.bundle.signal,self.signal_features(),"signal")[0,0])
            bucket=int(routing.bins(score))
            law=self.bundle.channel[p,:,bucket]
            heavy=float(law[1]/law.sum())
            self.choice=int(self.plan["answer"][0,p,self.task,bucket])
        else:
            score=None
            heavy=.5
            self.choice=int(self.plan["masked"][0,p,self.task])
        weight=np.array([1.-heavy,heavy])
        q=self.physical
        self.mass=heavy
        steps=q["final"][0,p,self.task,:,self.choice]
        position=float(weight@q["end"][0,p,:,2])
        trajectory=np.einsum("w,wtc->tc",weight,steps)
        return dict(heavy_probability=heavy,score=score,inertia_kgm2=float(weight@np.asarray(pred.LOADS)),
               option=self.choice,position_rad=position,forecast=trajectory,
               columns=("load_rad","shaft_Nm","current_A"))

    def complete(self):
        return self.tick==188 and self.pending is None


def fixture():
    # Only the numerical pilot is referenced here. Real objects are always outside the controller.
    tag=d.PILOT
    v=d.get(tag)
    c=d.calibrated(tag)
    ids=d.u.assign(tag)[::2]
    i=0
    s=int(ids[i])
    from time import perf_counter
    bundle=Bundle(s)
    subject=SingleMotor(bundle,v["cmd"][i,:156],v["packet"][i,:156],{k:a[i:i+1]for k,a in c.items()})
    def reject(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("expected a rejected transition")
    reject(lambda:subject.issue(160))
    args=v["cmd"][i,156:],v["packet"][i,156:],v["options"][i]
    start=perf_counter()
    response=subject.begin(*args)
    elapsed=perf_counter()-start
    print("prefix",response["prefix"],elapsed,flush=True)
    reject(lambda:subject.begin(*args))
    reject(lambda:subject.receive(160,0.,np.zeros(3)))
    reject(lambda:subject.cue(1))
    reject(lambda:subject.issue(161))
    from prepare_truth39 import prefix
    records=prefix(tag,"early")[i,subject.route,0]
    for j,y in enumerate(records):
        cmd=subject.issue(160+j)
        reject(lambda:subject.issue(160+j))
        reject(lambda:subject.receive(160+j,cmd+1.,y))
        reject(lambda:subject.receive(160+j,cmd,np.full(3,np.nan)))
        subject.receive(160+j,cmd,y)
        reject(lambda:subject.receive(160+j,cmd,y))
    reject(lambda:subject.issue(168))
    reject(lambda:subject.cue(0))
    start=perf_counter()
    result=subject.cue(1)
    print("suffix",result["option"],perf_counter()-start,flush=True)
    reject(lambda:subject.cue(1))
    assert result["forecast"].shape==(20,3)and np.isfinite(result["forecast"]).all()
    for j in range(20):
        cmd=subject.issue(168+j)
        subject.receive(168+j,cmd,records[-1])
    assert subject.complete()
    reject(lambda:subject.issue(188))
    saved=pred.get(tag,bundle.key)
    error={key:float(np.max(abs(saved[key][i]-q[0])))for key,q in subject.physical.items()}
    print("differences",error,flush=True)
    write(READY,dict(n=1,causality=True,stored=error,source=source()))


if __name__=="__main__":
    fixture()
