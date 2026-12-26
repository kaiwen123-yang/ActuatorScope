"""Fixed-shape CUDA graph replay for a single actuator. No batching across devices or episodes."""
import time
import sys
from types import SimpleNamespace

import torch as t
import numpy as np
from core38 import D, read, sha, write, save, signed, load, LOOP
import planner38 as planner
import model38
import stream38 as cpu
import service38
from base37 import SCALE, UNIT
from closed38 import T, static_menu, export
from episode38 import REQUEST
import bank37 as bank
import feedback37 as fb
import laws37
import mpc37

OUT = service38.OUT
NAMES = ("joint","plain","gru","hot")


def state_cpu(live,target,incumbent,lag):
    # Caller has already received the last packet. There are no solver-only measurements.
    obs = live.point().a
    mass = t.from_numpy(np.asarray(obs.weights,"f"))[None]
    convert = lambda v:t.from_numpy(np.ascontiguousarray(v,dtype="f"))
    candidates = static_menu(target[None],incumbent[None],lag)
    return (convert(obs.states[None]),convert(obs.models[None]),convert(obs.delay.T[None]),
            convert(obs.last[None]),convert(target[None]),convert(candidates),mass,*obs.state)


class Single:
    """Static CUDA graph storage. An enqueue copies the entire new physical and neural state."""
    def __init__(self,name,net,sample):
        self.name = "cloud" if name=="hot" else name
        self.model = net
        self.scale = bank.tensor(SCALE)
        self.unit = bank.tensor(UNIT)
        self.params = mpc37.params(17,"cuda")
        self.arrays = tuple(z.cuda().contiguous() for z in sample)
        self.horizon = sample[4].size(-1)
        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        # Warm the CUDA extensions and cuBLAS at the exact sizes used by the stream.
        with t.cuda.stream(stream):
            for _ in range(3):
                self.solve()
        t.cuda.current_stream().wait_stream(stream)
        self.graph = t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph,stream=stream):
            self.values = self.solve()
        self.graph.replay()
        t.cuda.synchronize()

    def solve(self):
        xs,ms,delay,last,target,choices,mass,*s = self.arrays
        state = tuple(s)
        obj = SimpleNamespace(xs=xs,ms=ms,delay=delay,model=self.model,name=self.name,state=state)
        a = 17
        x,m,d,z = (fb.tiles(i,a)for i in (xs,ms,delay,last))
        current = fb.branch_state(state,a)
        worlds = 1 if self.name=="gru" else 8
        prev = d[:,1,:worlds]
        packet = z[:,None].expand(-1,worlds,-1)
        mem = t.zeros_like(prev)
        trajectory = []
        # Preallocated constants make this segment fully capturable without host synchronization.
        for j in range(self.horizon):
            u,mem = laws37.action(packet,target[:,j:j+1],mem,prev,self.params[:,None],choices[0,:,j:j+1])
            current,x,d,y = fb.one_step(self.name,self.model,current,x,m,d,u,self.scale)
            packet = (y[...,:3]/self.unit).round()*self.unit
            trajectory.append(t.cat((u[...,None],y),-1))
            prev = u
        path = t.stack(trajectory,2)[None]
        w = t.ones_like(mass[:,:1]) if self.name=="gru" else mass
        price = planner.summary(path,target)
        gain = price[:,:1,:,0]-price[...,0]
        sample = price[...,1:]-price[:,:1,:,1:]
        dense,gw = planner.dense(obj,path,w)
        sel,rank,value,burden = planner.select(gain,sample,w,dense,gw,"mean")
        # All per-candidate details are kept in device memory for functional checks.
        return sel,choices[0].index_select(0,sel),value,burden

    def upload(self,inputs):
        assert len(inputs)==len(self.arrays)
        for dst,src in zip(self.arrays,inputs):
            assert src.shape==dst.shape and src.dtype==dst.dtype and src.is_cpu
            dst.copy_(src,non_blocking=True)

    def submit(self,inputs):
        self.upload(inputs)
        self.graph.replay()
        answer = self.values[1].cpu().numpy().copy()
        return answer[0]

    def verify(self,inputs):
        a = self.submit(inputs)
        reference = self.solve()
        for left,right in zip(self.values,reference):
            t.testing.assert_close(left,right,rtol=1.e-5,atol=2.e-6)
        assert np.array_equal(a,reference[1][0].cpu().numpy())
        return int(self.values[0].item())


def build(name,live,v,net):
    graphs = []
    for tick in REQUEST:
        target = v["ref"][0,tick:T]
        example = state_cpu(live,target,np.zeros(len(target),"f"),4)
        graphs.append(Single(name,net,example))
    return graphs


@t.inference_mode()
def run(name,tag,n,token):
    assert name in NAMES and tag in ("pilot_shift","price")
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.cuda.set_per_process_memory_fraction(.047)
    cpu.setup()
    net = None if name=="hot" else model38.fetch(name,6101)
    native = cpu.models(name,6101)
    view,hidden = service38.data(tag,np.arange(n+2)*2)
    trace,rx = service38.demo(tag,view,hidden)
    dev = cpu.init(name,native,view,0)
    clock = time.perf_counter()
    graphs = build(name,dev,view,net)
    startup = time.perf_counter()-clock
    readings = []
    for row in range(n+2):
        live = cpu.init(name,native,view,row)
        samples = []
        latest_ms = 0.
        for tick in range(T):
            if tick in REQUEST:
                graph = graphs[REQUEST.index(tick)]
                target = view["ref"][row,tick:T]
                offsets = np.zeros(len(target),"f")
                tic = time.perf_counter()
                current = state_cpu(live,target,offsets,4)
                choice = graph.submit(current)
                elapsed = 1000.*(time.perf_counter()-tic)
                idx = graph.verify(current)
                c,u,_ = live.consult(target,offsets,4,"mean",True)
                samples.append([tick,elapsed,latest_ms,idx,c,abs(u-choice).max()])
            tic = time.perf_counter()
            live.observe(trace[row,tick,0],rx[row,tick])
            latest_ms = 1000.*(time.perf_counter()-tic)
        if row>=2:
            readings.append(samples)
        if row%12==1:
            print(name,token,row-1,flush=True)
    a = np.array(readings)
    f = OUT/f"gpu_{token}_{name}.npz"
    save(f,queries=a)
    v = dict(tag=tag,parents=n,method=name,query_count=4*n,compile_warm_s=startup,
             source=signed(__file__,planner.__file__,model38.__file__,cpu.__file__),
             cpu_index_differences=int((a[...,3]!=a[...,4]).sum()),max_policy_diff=float(a[...,5].max()),
             gpu_allocated_mib=t.cuda.max_memory_allocated()/2**20,sha=sha(f))
    write(f.with_suffix(".json"),v)
    print("done",v["cpu_index_differences"],np.percentile(a[...,1],[50,95,100]),flush=True)


def table(token):
    result = []
    for name in NAMES:
        p = OUT/f"gpu_{token}_{name}.npz"
        m = read(p.with_suffix(".json"))
        assert sha(p)==m["sha"] and m["parents"]==48
        a = load(p)["queries"]
        cpu_info = service38.OUT/f"clock_{name}.npz"
        partner = load(cpu_info)["times"]
        assert np.array_equal(partner[...,0],a[...,0])
        val = a[...,1]
        result.append(dict(method=name,stage=token,requests=val.size,mean_ms=val.mean(),
                   median_ms=np.median(val),p95_ms=np.percentile(val,95),max_ms=val.max(),
                   above20=int((val>20).sum()),above80=int((val>80).sum()),
                   disagreements=m["cpu_index_differences"],max_plan_delta=m["max_policy_diff"],
                   old_record_differences=int((partner[...,1]!=a[...,3]).sum()),
                   startup_s=m["compile_warm_s"],peak_mib=m["gpu_allocated_mib"]))
    export(OUT/f"gpu_{token}.csv",result)


if __name__=="__main__":
    if sys.argv[1]=="check":
        run(sys.argv[2],"pilot_shift",2,"pilot")
    elif sys.argv[1]=="table":
        table(sys.argv[2])
    else:
        run(sys.argv[1],"price",48,sys.argv[2])
