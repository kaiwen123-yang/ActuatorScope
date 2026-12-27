"""Single-motor candidate expansion with a captured GPU graph. No cheaper menu or teacher interface."""
from base39 import *
import time
import torch as t
import controller39 as api
import controller_check39 as test
from controller39 import host,pred,d,routing,train
from jobs39 import job,run

R=host.R
FIRST=R/"capture_check.json"
LOCK=R/"capture_result.json"
STATIC=[Path(q.__file__)for q in (api,test,host,pred,d,routing,train)]


def source():
    return {**test.source(),**signed(__file__,*STATIC)}


class Expansion:
    """The device graph starts with a real causal posterior and contains no data-dependent host decisions."""
    @t.inference_mode()
    def __init__(self,bundle,x,options):
        self.actor=pred.fetch(bundle.key,bundle.seed)
        self.offsets=bundle.menu_tensor.cuda()[None].expand(28,-1,-1)
        self.commands=bundle.commands.cuda()
        self.gpu=[q.cuda()for q in self.inputs(bundle,x,options)]
        self.stream=t.cuda.Stream()
        self.stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(self.stream):
            for _ in range(4):
                self.run()
        t.cuda.current_stream().wait_stream(self.stream)
        self.graph=t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph,stream=self.stream):
            self.fields=self.run()
        self.graph.replay()
        t.cuda.synchronize()

    @staticmethod
    def inputs(bundle,x,options):
        z,h=pred.begin(x,bundle.actor,pred.LOADS)
        return z,h,x[3],x[4],host.tensor(options)

    def run(self):
        initial,seed,old,receive,options=self.gpu
        z=initial[:,None].expand(-1,7,-1,-1)
        h=seed[:,None].expand(-1,7,-1,-1).contiguous()
        prev=old[:,None,None].expand(1,7,2)
        y=receive[:,None,None].expand(1,7,2,3)
        history=[]
        for tick in range(8):
            cmd=self.commands[:,:,tick,None].expand(1,7,2)
            z,h,x=self.actor.frame(z,h,prev,y,cmd)
            y=(x[...,1:4]/self.actor.resolution).round()*self.actor.resolution
            prev=cmd
            history.append(x)
        head=t.stack(history,3)
        merge=lambda v:v[:,:,None].expand(1,7,2,2,*v.shape[3:]).reshape(28,*v.shape[3:])
        task=options[:,None,:,None].expand(1,7,2,2,20).reshape(28,20)
        later=self.actor.simulate((merge(z)[:,None],merge(h)[:,None]),merge(prev),merge(y),task,self.offsets)
        later=later[:,:,0].reshape(1,7,2,2,17,20,11)
        tape=t.cat((head[:,:,None,:,None].expand(1,7,2,2,17,8,11),later),5)
        target=t.cat([options.new_zeros(1,2,8),options],2)
        price=host.base.metrics(tape.transpose(1,2).reshape(2,7,2,17,28,11),target.reshape(2,28))
        return dict(head=head[...,1:7].contiguous(),end=z[...,:8].contiguous(),
              final=later[...,4:7].contiguous(),cost=price.reshape(1,2,7,2,17,9).transpose(1,2).contiguous(),
              peak_time=tape[...,9].argmax(-1).float())

    @t.inference_mode()
    def __call__(self,bundle,x,options):
        # D2H copies synchronize all operations prior to the CPU choice.
        for a,b in zip(self.gpu,self.inputs(bundle,x,options),strict=True):
            a.copy_(b)
        self.graph.replay()
        y={k:v.cpu().numpy()for k,v in self.fields.items()}
        y["current"]=x[0].numpy()
        return y


class CapturedMotor(api.SingleMotor):
    @t.inference_mode()
    def begin(self,commands,packets,options,rule="active"):
        if self.tick!=156 or rule not in routing.FIRST:
            raise ValueError("not the preparation decision")
        goals=host.check_array(options,(2,20))
        if not np.array_equal(goals[0],-goals[1]):
            raise ValueError("opposite possible cues required")
        z=host.check_array(commands,(4,))
        if z[-1]!=0.:
            raise ValueError("expected a zero last command")
        self.observer.extend(z,packets)
        x=self.observer.read(np.zeros(20))
        v=dict(cmd=self.observer.cmd[None],packet=self.observer.packet[None],options=goals[None])
        self.input=v
        self.physical=self.bundle.graph(self.bundle,x,v["options"])
        visible=train.value(v,self.physical,self.bundle.key)
        self.price=api.readout(self.bundle.value,visible,"value")
        self.price[:,0,:,:,:2]=0.
        self.plan=routing.value_matrix(self.price[...,1]-.5*(self.price[...,2]+self.price[...,3]),self.bundle.channel)
        self.route=int(self.plan["choice"][0,routing.FIRST.index(rule)])
        self.tick=160
        self.last=float(z[-1])
        self.previous=np.asarray(packets[-1],dtype="d").copy()
        return dict(prefix=self.route,commands=d.ACTIONS[self.route].copy(),
              predicted_extra_mrad=float(self.plan["benefit"][0]),direct=int(self.plan["choice"][0,1]))


@t.inference_mode()
def build(seed,method="arrival"):
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    bundle=api.Bundle(seed,method)
    v=d.get(d.PILOT)
    c=d.calibrated(d.PILOT)
    single=test.history(bundle,v,c,0)
    single.observer.extend(v["cmd"][0,156:],v["packet"][0,156:])
    x=single.observer.read(np.zeros(20))
    bundle.graph=Expansion(bundle,x,v["options"][:1])
    return bundle


def dispatch(subject,v,i):
    # The state machine lives on CPU. Substitute only the forward candidate calculation.
    return CapturedMotor.begin(subject,v["cmd"][i,156:],v["packet"][i,156:],v["options"][i])


@t.inference_mode()
def pilot():
    start=time.perf_counter()
    bundle=build(6101)
    warm=time.perf_counter()-start
    v=d.get(d.PILOT)
    c=d.calibrated(d.PILOT)
    rows=[]
    for i in [0,1,2,3,0]:
        reference=test.history(bundle,v,c,i)
        same=test.history(bundle,v,c,i)
        tic=test.clock()
        u=test.open_task(reference,v,i)
        old=test.clock()-tic
        tic=test.clock()
        w=dispatch(same,v,i)
        current=test.clock()-tic
        x=same.observer.read(np.zeros(20))
        graph=bundle.graph
        expected=graph.run()
        qr=graph(bundle,x,v["options"][i:i+1])
        for k,a in expected.items():
            np.testing.assert_array_equal(qr[k],a.cpu().numpy())
        np.testing.assert_array_equal(same.physical["final"][...,0,:,:],same.physical["final"][...,1,:,:])
        assert np.isfinite(same.price).all()
        gap=float(abs(same.price-reference.price).max())
        result=dict(index=i,cpu_prefix=u["prefix"],gpu_prefix=w["prefix"],cpu_ms=old,graph_ms=current,
            current_gap=gap,trajectory=test.compare(same.physical["final"],reference.physical["final"]))
        rows.append(result)
        print(result,flush=True)
    assert rows[0]["gpu_prefix"]==rows[-1]["gpu_prefix"]
    write(FIRST,dict(source=source(),rows=rows,warm_s=warm,graph_equal=True))


def benchmark():
    sets={}
    for s in SEEDS:
        sets[s]=build(s)
    first=[]
    second=[]
    for k in d.TEST:
        a,b=test.run_group(k,sets,proposal=dispatch)
        first+=a
        second+=b
    timings,summary=test.summarize(first,second)
    export(R/"capture_initial.csv",first)
    export(R/"capture_cue.csv",second)
    export(R/"capture_timing.csv",timings)
    write(LOCK,dict(source=source(),metrics=summary,proof=sha(FIRST),cpu=sha(test.LOCK)))
    print(summary,flush=True)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="pilot":
        pilot()
    elif cmd=="run":
        benchmark()
    else:
        assert cmd=="queue"and read(FIRST)["source"]==source()
        jobs=[job("controller",["captured39.py","run"],[LOCK,*[R/f"capture_{name}.csv"for name in
                 ("initial","cue","timing")]],inputs=[FIRST,test.LOCK,test.BEFORE,test.AFTER,test.FINAL],
                 sources=STATIC,pool="gpu")]
        run("captured",jobs,dict(cpu=1,gpu=1),reserve=12600,check="--check"in sys.argv)
