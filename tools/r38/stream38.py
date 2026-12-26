"""Single-device CPU path, driven by offline packets only. No physical device interfaces."""
from copy import copy
from types import SimpleNamespace
import time
import sys
import numpy as np
import torch as t
from torch import nn

from core38 import D, read, sha, checked, write, signed
import model38
import planner38 as plan
import actuator37 as api
import online37 as native
import application37
import motor37
from closed38 import static_menu, T, WORK
from base37 import SCALE

PATH = WORK/"stream"
PATH.mkdir(exist_ok=True)


class Grey(nn.Module):
    mode = "port"

    def __init__(self):
        super().__init__()
        self.fixed = nn.Parameter(t.zeros(1),requires_grad=False)

    def initial(self,context):
        return (t.tensor(motor37.PRIOR)[None].float(),)

    def forecast_weights(self,state):
        return state[0]

    def advance_worlds(self,state,u,r):
        return state,r

    def receive(self,state,packet,pred):
        return state

    def update(self,state,info,taps):
        return (info[:,:,16],)


class GRUView(nn.Module):
    """Match the batch GRU's delayed event convention and one virtual feedback trajectory."""
    mode = "port"

    def __init__(self,net):
        super().__init__()
        self.m = net

    def initial(self,c):
        h = self.m.seed(c).tanh().view(len(c),2,-1)
        v = c.new_zeros((len(c),4+8*(motor37.FEATURES+8)))
        return h,v,self.m.prior[None]

    def forecast_weights(self,state):
        return state[-1]

    def advance_worlds(self,state,u,r):
        new,y = self.m.advance_worlds(state,u[:,:1],r)
        return new,y.expand(-1,8,-1)

    def receive(self,state,packet,pred):
        notice = t.zeros_like(state[1])
        notice[:,:3] = packet
        notice[:,3] = 1.
        return state[0],notice,state[-1]

    def update(self,state,info,taps):
        v = t.cat([state[1][:,:4],info.flatten(1),taps.flatten(1)],1)
        return state[0],v,info[:,:,16]


def models(name,seed):
    if name in ("hot","cloud"):
        core = Grey()
    elif name in ("full","weighted"):
        return native.estimators(seed,False)
    else:
        assert name in ("joint","direct","plain","gru")
        p = D/"models"/f"{name}_{seed}.pt"
        assert sha(p)==read(p.with_suffix(".json"))["sha"]
        core = (model38.Recurrent() if name=="gru" else model38.Plain() if name=="plain"
                else model38.Revision(name))
        core.load_state_dict(t.load(p,map_location="cpu",weights_only=True))
        if name=="gru":
            core = GRUView(core)
    return SimpleNamespace(port=core.eval()),None


class Stream:
    """A physical state can receive a packet only after an actual command. Previews copy it."""
    def __init__(self,name,nets,commands,packets,fit):
        self.name = name
        self.net = nets
        if name in ("hot","full","weighted"):
            self.stream = native.Online(nets,commands,packets,fit,1)
        else:
            self.stream = SimpleNamespace(filter=api.Actuator(nets[0].port,commands,packets,fit,1))

    @t.inference_mode()
    def observe(self,u,r):
        m = self.stream
        a = m.filter
        if self.name in ("hot","full","weighted"):
            return m.observe(u,r)
        y = a.predict(u)
        a.consume(r)
        # R38 can move mass between the eight-packet updates.
        a.weights = a.net.forecast_weights(a.state)[0].numpy().copy()
        return y

    def point(self):
        if self.name in ("full","weighted"):
            obj = self.stream.snapshot()
            if self.name=="weighted":
                obj.net = plan.NoCorrection()
            return obj
        a = copy(self.stream.filter)
        if self.name=="hot":
            x,m,e,_ = self.stream.partial(self.stream.age)
            a.states,a.models = x,m
            a.weights = e[:,16].copy()
        return application37.SingleBank(SimpleNamespace(filter=a),True)

    @t.inference_mode()
    def consult(self,target,incumbent,lag=4,rule="mean",prune=True):
        snap = self.point()
        y = t.as_tensor(np.ascontiguousarray(target),dtype=t.float32)[None]
        proposal = static_menu(y.numpy(),incumbent[None],lag)
        path,w = snap.preview(y,t.from_numpy(proposal))
        if self.name=="gru":
            path,w = path[:,:,:1],w.new_ones(1,1)
        cost = plan.summary(path,y)
        gain = cost[:,:1,:,0]-cost[...,0]
        change = cost[...,1:]-cost[:,:1,:,1:]
        # A grid check can veto but cannot rescue a sample-ineligible action.
        _,rank,_,_ = plan.select(gain,change,w,change,w,rule)
        indices = t.nonzero(t.isfinite(rank[0])).flatten() if prune else t.arange(17)
        assert indices[0].item()==0
        if len(indices)==1:
            return 0,proposal[0,0].copy(),1
        grid,weights = dense(snap,path[:,indices],w)
        sel,_,_,_ = plan.select(gain[:,indices],change[:,indices],w,grid,weights,rule)
        action = int(indices[sel[0]])
        return action,proposal[0,action].copy(),len(indices)


def dense(snap,path,w):
    """Use exactly the R37 seven-phase physical kernel and the R38 within-world reductions."""
    _,k,g,h,_ = path.shape
    if g==16:
        xs,models,delay = snap.xs,snap.models,snap.delay.numpy()[0]
    else:
        a = snap.a
        xs,models,delay = a.states[None],a.models[None],a.delay.T
    count = len(xs)
    result = []
    for j in range(count):
        seq = path[0,:,8*j:8*(j+1)].numpy().transpose(0,2,1,3)
        u = np.ascontiguousarray(np.broadcast_to(seq[...,0],(k,h,8)))
        start = np.ascontiguousarray(xs[j])
        params = np.ascontiguousarray(models[j])
        last = np.ascontiguousarray(delay)
        x = np.repeat(start[None],k,0)
        old = np.ascontiguousarray(np.repeat(last.T[None],k,0))
        response = np.empty((k,h,8,6),"f")
        for step in range(h):
            out = np.empty((k,8,6),"f")
            cmd = np.ascontiguousarray(u[:,step])
            api.clocks()(k,1,*api.ptr(params,x,old,cmd,out))
            response[:,step] = out
        if g==1:
            q = snap.a.weights.astype("f")
            avg = (response[...,4:6]*q[None,None,:,None]).sum(2,keepdims=True)
            bias = np.broadcast_to(seq[...,5:7]-avg,(k,h,8,2))
            w = t.from_numpy(q[None])
        else:
            bias = seq[...,5:7]-response[...,4:6]
        diff = np.ascontiguousarray(bias)
        dest = np.empty((k,8,7,4),"f")
        assert last.shape==(2,8) and start.shape==(8,8) and params.shape==(8,14)
        assert all(x.dtype==np.float32 and x.flags.c_contiguous for x in (start,params,last,u,diff,dest))
        native.kernels().dense(1,1,k,h,7,4,*api.ptr(start,params,last,u,diff,dest))
        result.append((dest-dest[:1]).max(2))
    return t.from_numpy(np.concatenate(result,1)[None]),w


def init(name,net,v,row):
    u,r = v["cmd"][row],v["packet"][row]
    fit = {k[4:]:value[row:row+1]for k,value in v.items()if k.startswith("fit_")}
    m = Stream(name,net,u[:48],r[:48],fit)
    for a,b in zip(u[48:],r[48:]):
        m.observe(a,b)
    return m


def setup():
    t.set_num_threads(1)
    api.clocks()
    native.kernels()


@t.inference_mode()
def check(names):
    setup()
    tag = "pilot_shift"
    v = plan.visible(tag,8)
    checks = {}
    for name in names:
        net = models(name,6101)
        stats = []
        for row in (0,2):
            m = init(name,net,v,row)
            target = v["ref"][row,:T].copy()
            offsets = np.zeros(len(target),"f")
            for j in range(2):
                for rule in ("mean","reserve","strict"):
                    sample = []
                    for prune in (False,True):
                        t0 = time.perf_counter()
                        i,a,n = m.consult(target,offsets,4,rule,prune)
                        sample.append((i,a,n,1000*(time.perf_counter()-t0)))
                    assert sample[0][0]==sample[1][0]
                    np.testing.assert_array_equal(sample[0][1],sample[1][1])
                    stats.append([sample[0][3],sample[1][3],sample[1][2]])
                # Use an additional known development packet only for the snapshot invariance check.
                m.observe(float(v["cmd"][row,-1]),v["packet"][row,-1])
        checks[name] = np.array(stats).mean(0).tolist()
        print(name,checks[name],flush=True)
    write(PATH/("test_"+names[0]+".json"),checks)


if __name__=="__main__":
    check(sys.argv[1:])
