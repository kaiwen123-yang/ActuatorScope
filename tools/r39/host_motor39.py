"""CPU equivalents of the two-phase motor interval, history contrast and single-stream observer."""
from base39 import *
import fcntl
import ctypes as ct
from functools import lru_cache
import subprocess as sp
import torch as t
import device39 as history
import arrival_step39 as kernel
import arrival39 as arrival
import joint39 as base
from device39 import tensor

ROOT=OUT/"single"
for child in ("kernel","proof","report","records"):
    (ROOT/child).mkdir(exist_ok=True,parents=True)
R=ROOT/"report"


def code():
    s=kernel.code().split('extern "C" int')[0]
    def edit(x,y):
        nonlocal s
        assert s.count(x)==1,x
        s=s.replace(x,y)
    edit("#include <cuda_runtime.h>","")
    s=s.replace("__device__","").replace("__global__","")
    edit("void dynamics(int n,","void dynamics(int workers,int n,")
    edit("const int index=blockIdx.x*blockDim.x+threadIdx.x;","""
    #pragma omp parallel for num_threads(workers) if(workers>1) schedule(static)
    for(int index=0;index<n;index++){""")
    edit("if(traj>=n*k*W)return;","")
    return s+"""
}
extern "C" void single(int workers,int n,const float *z,const float *previous,
        const float *cmd,float *out) {
    dynamics<false,false>(workers,n,1,1,1,z,previous,cmd,nullptr,nullptr,nullptr,out,nullptr,nullptr);
}
"""


def source():
    return {**history.sources(),**arrival.source(),**signed(__file__),
       "local_cxx":hashlib.sha256(code().encode()).hexdigest()}


@lru_cache(None)
def library():
    src=code()
    f=ROOT/"kernel"/("interval_"+hashlib.sha256(src.encode()).hexdigest()[:23]+".so")
    with (f.parent/"lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not f.is_file():
            temp=f.with_suffix(".part")
            sp.run(["g++","-O3","-ffp-contract=off","-fPIC","-fopenmp","-std=c++17","-x",
                    "c++","-shared","-","-o",str(temp)],input=src,text=True,check=True)
            temp.replace(f)
    call=ct.CDLL(str(f)).single
    call.argtypes=[ct.c_int]*2+[ct.c_void_p]*4
    call.restype=None
    return call


def setup():
    history.setup()
    library()


def step(first,second,last,cmd,workers=2):
    assert cmd.shape==last.shape==first.shape[:-1]==second.shape[:-1]
    assert 1<=workers<=8 and cmd.numel()>0 and not t.is_grad_enabled()
    z=kernel.join(first,second)
    items=[v.float().contiguous()for v in (z,last,cmd)]
    assert all(a.device.type=="cpu"for a in items)
    y=t.empty((*cmd.shape,19),dtype=t.float32)
    workers=workers if cmd.numel()>=64 else 1
    library()(workers,cmd.numel(),*[v.data_ptr()for v in (*items,y)])
    return y


class TimedBranch(arrival.Branch):
    def __init__(self,kind,workers=2):
        assert kind in ("arrival","before","carry")
        super().__init__(kind)
        self.workers=workers

    def frame(self,z,h,previous,observed,command):
        a,mem=self.update_coefficients(z,previous,previous,observed,h)
        if self.timing=="before":
            b=a
        else:
            later,mem=self.update_coefficients(z,command,previous,observed,h)
            b=later if self.timing=="arrival"else a
        out=step(a,b,previous,command,self.workers)
        return t.cat((out[...,11:],z[...,8:]),-1),mem,out[...,:11]


def load_actor(kind,s,workers):
    f,_,r=arrival.files(kind,s)
    assert read(r)["weight"]==sha(f)
    net=TimedBranch(kind,workers)
    net.load_state_dict(t.load(f,map_location="cpu",weights_only=True))
    return net.eval()


def contrast(state,last,prior,cmd,packet):
    assert state.shape==(1,31)and last.shape==(1,)and prior.shape==(1,3)
    assert cmd.shape[1]in (4,12)and packet.shape==(*cmd.shape,3)
    z=state[:,None].expand(-1,3,-1).clone()
    z[:,:,23]=0.
    z[:,1,23]=.09
    z=t.cat([z,t.zeros(1,3,1)],-1)
    z[:,2,31]=.09
    previous=last[:,None].expand(-1,3)
    rows=[]
    for tick in cmd.unbind(1):
        issued=tick[:,None].expand(-1,3)
        x=step(z,z,previous,issued)
        z=t.cat((x[...,11:],z[...,8:]),-1)
        rows.append(x[...,1:4])
        previous=issued
    clear,external,drag=t.stack(rows,1).unbind(2)
    unit=z.new_tensor([.002,.12,.08])
    coef=z.new_tensor([.08,3.,1.7])
    middle=(external+drag)/2.
    c,m,r=[x/unit for x in (middle-clear,(external-drag)/2.,packet-middle)]
    dot=lambda a,b:(a*b).sum((1,2))
    proj=lambda a,b:dot(a,b)-dot(a,c)*dot(b,c)/(1.+dot(c,c))
    cond=t.stack([proj(m,m).clamp_min(0.),proj(m,r),proj(r,r),dot(c,c),dot(c,r),dot(m,r)],1)
    delta=packet-t.cat((prior[:,None],packet[:,:-1]),1)
    delta_u=cmd-t.cat((last[:,None],cmd[:,:-1]),1)
    y=t.cat((packet/coef,delta/coef,(cmd/.08)[...,None],(delta_u/.03)[...,None],
             ((packet-clear)/unit).asinh(),c.asinh(),m.asinh(),r.asinh(),t.ones_like(cmd[...,None])),-1)
    return t.nn.functional.pad(y,(0,0,12-cmd.shape[1],0)),cond


def center(sensor):
    p,z,h=sensor.state
    return (z*p[...,None]).sum(1),h


def check_array(v,shape):
    x=np.asarray(v,dtype="d")
    if x.shape!=shape or not np.isfinite(x).all():
        raise ValueError(f"expected finite shape {shape}")
    return x.copy()


class History:
    """A calibrated 156-sample stream, then one or three four-sample updates."""
    @t.inference_mode()
    def __init__(self,model,commands,packets,calibration):
        if set(calibration)!={"fit_param","fit_score","fit_normalized","fit_residual"}:
            raise ValueError("only the four fitted parameters of the calibration interface are permitted")
        self.cmd=check_array(commands,(156,))
        self.packet=check_array(packets,(156,3))
        prior={k:np.array(v,copy=True)for k,v in calibration.items()}
        if any(len(v)!=1 or not np.isfinite(v).all()for v in prior.values()):
            raise ValueError("calibration requires one complete finite entry")
        self.core=history.Device(model)
        self.core.prime(dict(cmd=self.cmd[None],packet=self.packet[None],**prior))
        self.anchor=center(self.core)[0].clone()
        self.last=self.core.last.clone()
        self.obs=self.core.measured.clone()

    @t.inference_mode()
    def extend(self,commands,packets):
        cmd=check_array(commands,(4,))
        y=check_array(packets,(4,3))
        if len(self.cmd)>=168:
            raise ValueError("history is complete")
        self.core.update(cmd,y)
        self.cmd=np.r_[self.cmd,cmd]
        self.packet=np.vstack([self.packet,y])

    @t.inference_mode()
    def read(self,goal):
        n=len(self.cmd)
        if n not in (160,168):
            raise ValueError("expected a 160- or 168-frame decision point")
        state,context=center(self.core)
        wave,features=contrast(self.anchor,self.last,self.obs,tensor(self.cmd[None,156:]),tensor(self.packet[None,156:]))
        return state,self.anchor,context,self.core.last,self.core.measured,tensor(check_array(goal,(20,))[None]),wave,features


@t.inference_mode()
def numeric():
    setup()
    import program_data38 as program
    v,h=program.data(program.PILOT),program.data(program.PILOT,True)
    rng=np.random.default_rng(393904)
    n=128
    z=np.column_stack([h["target"][:n,-1],h["program"][:n,-1],rng.uniform(.01,.12,n)])
    z[:,14]=np.arange(n)%19+.2
    x=tensor(z)
    y=x.clone()
    y[:,list(kernel.LATE_ID)]*=tensor(rng.uniform(.93,1.04,(n,9)))
    u=tensor(v["cmd"][:n,-1])
    q=tensor(v["open"][:n,0,0])
    actual=step(x,y,u,q)
    reference=kernel.step(x.cuda(),y.cuda(),u.cuda(),q.cuda()).cpu()
    repeat=step(x,y,u,q,1)
    np.testing.assert_array_equal(actual.numpy(),repeat.numpy())
    errors=(actual-reference).abs().amax(0)
    print("CPU to GPU",float(errors.max()),flush=True)
    assert float(errors.max())<2.e-4
    old=tensor(rng.normal(size=(1,12,3)))
    h0=contrast(x[:1,:31],u[:1],old[:,-1],q[:12].reshape(1,-1),old)
    import alias_features39 as earlier
    test=earlier.history(x[:1,:31].cuda(),u[:1].cuda(),old[:,-1].cuda(),q[:12].reshape(1,-1).cuda(),old.cuda())
    diff=[float(abs(a-b.cpu()).max())for a,b in zip(h0,test)]
    print("evidence",diff,flush=True)
    # The six inner products are unbounded. A 0.25 increment at 2.936e6 is one float32 spacing.
    reference=test[1].cpu()
    normalized=float(((h0[1]-reference).abs()/(1.+abs(reference))).max())
    distance=float(abs(h0[1].asinh()-reference.asinh()).max())
    spacing=np.spacing(abs(reference.numpy()))
    ulps=float((abs(h0[1]-reference).numpy()/spacing).max())
    print("summary",normalized,distance,ulps,flush=True)
    assert diff[0]<=2.e-3 and ulps<=4 and normalized<2.e-6 and distance<2.e-6
    write(R/"host_motor_check.json",dict(source=source(),rows=n,outputs=errors.tolist(),history=diff,
          same_threads=True,normalized=normalized,asinh=distance,max_ulp=ulps))


if __name__=="__main__":
    numeric()
