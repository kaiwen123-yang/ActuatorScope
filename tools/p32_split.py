"""Two-process task-boundary handoff. No device I/O. A delayed task never substitutes for another."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import time,hashlib,ctypes as ct
import numpy as np
from p32_belief import features,posterior,reconstruct,load,pc
from p26_predict import history_fit
from p32_engine import VERSION,digest,native,PERIODS,configure,SEEDS

CODE={**VERSION,Path(__file__).name:digest(Path(__file__))}


def physical(x,d,b,rx,model):
    a=history_fit(x,rx)
    obs=features(x,d,b,a)
    w,p,s,_=posterior(x,obs,model,"joint")
    allpar=np.concatenate([a["p"],p],axis=1)
    allstate=np.concatenate([reconstruct(pc.native(x),a["rx"],a["p"])[0],s],axis=1)
    return allstate[0],allpar[0],w[0]


def initialize(x,d,b,c,v,sid,version):
    global WORK
    configure(SEEDS[sid])
    assert 0<=sid<len(SEEDS)
    assert digest(v/"private"/f"world_joint_{SEEDS[sid]}.pt")==version
    WORK=(x,d,b,load(c,v,"joint",SEEDS[sid]),version)


def slow(request,rx):
    x,d,b,model,signature=WORK
    t=time.perf_counter_ns()
    if request[1:]!=(signature,hashlib.sha256(rx.tobytes()).hexdigest()):raise ValueError("stale request")
    state=physical(x,d,b,rx,model)
    t1=time.perf_counter_ns()
    return request,state,(t1-t)*1.e-6,t1


class Handoff:
    """One outstanding next task. Poll only outside the tick loop."""
    def __init__(self,x,d,b,c,v,sid=0):
        if not 0<=sid<len(SEEDS):raise ValueError("seed index")
        sig=digest(v/"private"/f"world_joint_{SEEDS[sid]}.pt")
        self.signature=sig;self.last=-1;self.pending=None
        self.exec=ProcessPoolExecutor(1,mp_context=mp.get_context("spawn"),initializer=initialize,
                                      initargs=(x,d,b,c,v,sid,sig))

    def submit(self,epoch,rx):
        if self.pending is not None or not isinstance(epoch,int) or epoch<=self.last:raise ValueError("epoch")
        r=np.array(rx,dtype=float,order="C",copy=True)
        if r.shape!=(240,8) or not np.isfinite(r).all() or not np.isin(r[:,4],[0.,1.]).all():raise ValueError("history")
        if (r[:,4]==0).sum()<2 or not np.allclose(r[:,3],.002) or np.any(r[:,7]!=0):raise ValueError("view")
        self.key=(epoch,self.signature,hashlib.sha256(r.tobytes()).hexdigest())
        self.sent=time.perf_counter_ns()
        self.pending=self.exec.submit(slow,self.key,r)
        return self.key

    def take(self,key,wait=False):
        if self.pending is None or key!=self.key:raise ValueError("mismatched request")
        if not wait and not self.pending.done():return None
        received,snap,work,finished=self.pending.result()
        if received!=key or received[0]<=self.last:raise ValueError("stale publication")
        for a in snap:a.flags.writeable=False
        self.last=received[0];self.pending=None
        return snap,work,(finished-self.sent)*1.e-6

    def __enter__(self):return self
    def __exit__(self,*args):self.exec.shutdown(wait=True)


class Fast:
    """Admit a complete snapshot at a task boundary, then use only new measurements."""
    def __init__(self,v,h,belief,ref,rule):
        if h not in PERIODS or belief is None:raise ValueError("unavailable")
        self.ctx=None;self.lib=native(v,h)
        kind,th,cut,inc,net=rule
        a=[np.ascontiguousarray(q,dtype=float) for q in [inc,net,*belief,ref]]
        if [q.shape for q in a]!=[(1763,),(3395,),(8,19),(8,16),(8,),(200,)]:raise ValueError("shape")
        if not all(np.isfinite(q).all() for q in a) or not np.isfinite([th,cut]).all():raise ValueError("input")
        if (a[4]<0).any() or not np.isclose(a[4].sum(),1.) or not np.isin(a[3][:,7],[1,2,3,4]).all():
            raise ValueError("probability or lag")
        self.ctx=self.lib.begin32(kind,th,cut,*(q.ctypes.data for q in a))
        self.out=np.empty(3);self.ptr=self.out.ctypes.data

    def step(self,src=-1,q=0.,iq=0.):
        if self.ctx is None or int(src)!=src or not -1<=src<200:raise ValueError("invalid source")
        pick=self.lib.tick32(self.ctx,int(src),float(q),float(iq),self.ptr)
        if pick<0:raise ValueError("future sample, nonfinite or closed task")
        return pick

    def __enter__(self):return self
    def __exit__(self,*args):
        if self.ctx is not None:self.lib.end32(self.ctx);self.ctx=None
