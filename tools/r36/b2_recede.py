"""ABC2G. Sequential, teacher-isolated 12 x 20 ms simulation. Every method receives its own path."""
from common import *
import b2_plant as b,b2_data as data,b2_model as bm,b2_online as online,b2_cuda as gpu
import b2_points as pt,b2_inverse as inv,b2_limit as cap,b2_screen as scr,b2_sample as sm
from functools import lru_cache
import ctypes as ct,sys
import torch as t

DIR=b.HOME/"rolling"
DIR.mkdir(exist_ok=True)
RAW=b.SRC.split('extern "C"')[0]+r"""
extern "C" void measure(int n,int start,const double* d,const double* u,const double* cmd,
                        double* state,double* packets) {
 for(int i=0;i<n;i++){
    auto nom=d+13*i;auto c=cmd+60*i;auto x=state+7*i;
    World w(nom,u+16*i,nom[12]>.5);
    for(int k=start;k<start+20;k++){
      auto a=w.at(k);
      a.ms(x,c[(k-a.lag)/10],0,4);
      if(k%10==9){
        auto v=packets+i*4+2*((k-start)/10);
        v[0]=x[0];v[1]=x[4];
      }
    }
 }
}
"""
@lru_cache(1)
def teacher():
    fn=ct.CDLL(str(b.compile_kernel(RAW,"observe"))).measure
    fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*5
    fn.restype=None;return fn

class Channel:
    def __init__(self,d,z,c,sd,eps):
        self.d,self.z,self.ref,self.sd,self.eps=[np.array(x,dtype=float,order='C',copy=True) for x in (d,z,c,sd,eps)]
        _,rec,_,_=b.run(self.d,self.z,self.ref,sub=4)
        self.initial=rec[:,:7].copy()
        self.reset()
    def reset(self):
        self.actual=self.initial.copy()
        self.cmd=self.ref.copy()
        self.packets=[]
    def step(self,k,delta):
        check(k==len(self.packets) and k<12,"single real prefix")
        self.cmd[:,36+2*k:38+2*k]+=delta[:,None]
        out=np.empty((len(self.d),2,2))
        args=(self.d,self.z,self.cmd,self.actual,out)
        teacher()(len(self.d),360+20*k,*[a.ctypes.data for a in args])
        self.packets.append(out)
        return b.quant(out,self.eps[:,36+k*2:38+k*2],self.sd[:,None,:])
    def score(self,sub=4):
        # No action is reelected on this replay. No counterfactual label enters the observation API.
        check(len(self.packets)==12,"incomplete controller")
        off=self.cmd[:,36:]-self.ref[:,36:]
        _,_,y,events=b.run(self.d,self.z,self.ref,off[:,None],sub=sub,feedback=True)
        if sub==4:
            np.testing.assert_allclose(events[:,0],np.concatenate(self.packets,1),rtol=1.e-10,atol=1.e-10)
            np.testing.assert_allclose(y[:,0,12],self.actual[:,2]*1000,rtol=1.e-10,atol=1.e-9)
        return y[:,0]

def setup(tag,i):
    row=data.readpath(data.data_path(tag,i))
    flat=lambda k:row[k][:,::data.N].reshape(-1,row[k].shape[-1])
    channel=Channel(flat("d"),flat("z"),flat("c"),row["sd"].repeat(6,0),row["eps"].repeat(6,0))
    ctx=scr.views(tag,i)
    ctx["reference"]=ctx["c"].clone()
    with np.load(pt.path(tag,i)) as v:
        np.testing.assert_array_equal(v["sig"],[*pt.sig(),sha(inv.path(tag,i)),sha(data.data_path(tag,i))])
        ctx["start"]=gpu.tensor(v["models"][:,-1])
    return ctx,channel
def same(ctx):
    return {k:v.clone() if isinstance(v,t.Tensor) else v for k,v in ctx.items()}
def gn(ctx,loc,end,iters):
    n=len(loc);device=loc.device
    prec=loc.new_tensor([3.]*6+[7.]*5+[5.]*4+[3.]).repeat(n,1)
    prec[ctx["d"][:,12]>0,6:11]=1.e7
    eye=t.eye(16,device=device)
    eps=.018
    probes=t.cat([t.zeros_like(eye[:1]),eps*eye,-eps*eye])
    std=(ctx["sd"].square()+loc.new_tensor(b.QUANT).square()/12).sqrt()
    def residual(z):
        _,h=gpu.advance(ctx["d"],z.contiguous(),ctx["c"],end=end,reference=ctx["reference"])
        return ((h-ctx["y"][:,None])/std[:,None,None]).flatten(2)
    def loss(z,r):
        return 2.5*t.log1p(r.square()/4).sum(2)+.5*(z.square()*prec[:,None]).sum(2)
    z=loc.clone()
    for j in range(iters):
        y=residual(z[:,None]+probes)
        r=y[:,0]
        J=(y[:,1:17]-y[:,17:])/(2*eps)
        W=J*(5/(4+r.square()))[:,None]
        H=W@J.transpose(1,2)+eye[None]*prec[:,None]
        grad=W@r[:,:,None]+(z*prec)[:,:,None]
        damp=.05/(j+1)*H.diagonal(dim1=1,dim2=2)+.08
        step=t.linalg.solve_ex(H+eye[None]*damp[:,None],grad).result.transpose(1,2)
        cand=(z[:,None]-step*z.new_tensor([1.,.5,.2,.08])[:,None]).clamp(-1.,1.)
        cand=t.where(prec[:,None]>1.e6,0.,cand)
        score=loss(cand,residual(cand))
        z=t.where((score.amin(1)<loss(z[:,None],y[:,:1])[:,0])[:,None],online.at(cand,score.argmin(1)),z)
    return z.contiguous()

def menu(step,k):
    x=step.new_zeros(len(step),5,24)
    x[:,:,2*k:2*k+2]=step[:,None,None]*step.new_tensor([0.,-1.,1.,-2.,2.])[None,:,None]
    return x
def price(ctx,wstate,m,start):
    y=gpu.predict(ctx["d"],wstate["z"],ctx["c"],wstate["x"],m,start,ctx["reference"])
    delta=y-y[:,:,:1]
    p=wstate["lw"].softmax(1)
    return online.val(delta,p),y
def select(d):
    ok=(d[:,:,online.BUDGET]<=1.e-7).all(-1)
    good=ok&(d[:,:,0]<-1.e-7)
    return t.where(good.any(1),d[:,:,0].masked_fill(~good,t.inf).argmin(1),0)
def deterministic(ctx,point,end):
    if point.ndim==2:point=point[:,None]
    point=point.contiguous()
    x,_=gpu.advance(ctx["d"],point,ctx["c"],end=end,reference=ctx["reference"])
    return dict(z=point,x=x,lw=t.zeros_like(point[:,:,0]))
def updated(ctx,st,k,report,update=True):
    begin=360+20*k
    x,obs=gpu.advance(ctx["d"],st["z"],ctx["c"],begin,begin+20,st["x"],ctx["reference"])
    if not update:return dict(st,x=x)
    inc=sm.evidence(obs,report,ctx["sd"])
    h=dict(st,x=x,lw=sm.normalize(st["lw"]+inc))
    if "ll" in st:h["ll"]=st["ll"]+inc
    return h

def episode(inputs,reader,method,law=None,count=64,seed=4101):
    ctx=same(inputs);reader.reset()
    device=ctx['d'].device
    gen=t.Generator(device=device).manual_seed(seed+3391)
    first=ctx["start"]
    if method in ("hold","fixed","refit"):
        state=deterministic(ctx,first,360)
    elif method in ("interval","interval_lock"):
        support=cap.worlds(ctx["d"],first,ctx["c"])[2][:,1:].contiguous()
        state=deterministic(ctx,support,360)
    elif method in ("particle","lock","move"):
        state=online.transition(ctx,law,count,seed)
        if method=="move":state,_=online.move(ctx,law,state,gen,360)
    else:raise ValueError(method)
    picks=[];ess=[];plans=[]
    for k in range(12):
        at=360+k*20
        if k>0 and method=="refit":
            first=gn(ctx,first,at,2)
            state=deterministic(ctx,first,at)
        if k>0 and method=="move" and k%2==0:
            state["ratio"]=online.ratio_location(ctx,law,state["z"],state["m"])
            state,_=online.move(ctx,law,state,gen,at)
        m=menu(ctx["step"],k)
        d,y=price(ctx,state,m,at)
        action=select(d)
        if method=="hold":action.zero_()
        ess.append(1/state["lw"].softmax(1).square().sum(1))
        check(bool(t.isfinite(d).all()),"forecast")
        picks.append(action)
        plans.append(online.at(d,action))
        delta=online.at(m,action)[:,2*k]
        ctx["c"][:,36+2*k:38+2*k]+=delta[:,None]
        real=gpu.tensor(reader.step(k,delta.cpu().numpy()))
        ctx["y"]=t.cat([ctx["y"],real],1)
        state=updated(ctx,state,k,real,method in ("interval","particle","move"))
    return dict(actions=t.stack(picks,1).cpu().numpy().astype(np.uint8),ess=t.stack(ess,1).cpu().numpy(),
                forecast=t.stack(plans,1).cpu().numpy(),score=reader.score(),fine=reader.score(8))
def path(tag,i,variant,s,count):
    return DIR/f"{tag}_{i:05d}_{variant}_{s}_{count}.npz"
def sig():
    return [*online.signature(),sha(Path(cap.__file__)),sha(Path(__file__))]
def controls(variant):
    return ("hold","fixed","refit","interval_lock","interval") if variant=="base" else ("lock","particle","move")
@t.inference_mode()
def run(tag,variant,s,count,stop=None):
    verify();bm.setup(s)
    check(tag in ("pilot","dev","cal"),"development only")
    teacher();gpu.kernels()
    net=bm.frozen(variant,s) if variant not in ("base","physics") else None
    src=[*sig(),*([sha(bm.target(variant,s))] if net else [])]
    start=time.monotonic()
    for i in range(0,stop or b.SPLITS[tag][1],32):
        target=path(tag,i,variant,s,count)
        check0=np.array([*src,sha(data.data_path(tag,i)),sha(pt.path(tag,i)),sha(bm.feat.path(tag,i))])
        if target.exists():
            with np.load(target) as f:np.testing.assert_array_equal(f["sig"],check0)
            continue
        ctx,reader=setup(tag,i)
        law=net(*ctx["features"]) if net else None
        bundle={}
        for m in controls(variant):
            result=episode(ctx,reader,m,law,count,s+17*i)
            check(all(np.isfinite(x).all() for x in result.values()),"scores")
            for k,v in result.items():bundle[m+"_"+k]=v
        if variant=="base":
            for a,c in (("fixed","refit"),("interval","interval_lock")):
                np.testing.assert_array_equal(bundle[a+"_actions"][:,0],bundle[c+"_actions"][:,0])
            # Baseline full trajectory, including burden, against independently generated raw menu.
            y=data.readpath(data.data_path(tag,i))["y"][:,::data.N,0].reshape(-1,14)
            np.testing.assert_allclose(bundle["hold_score"],y,atol=1e-10)
        else:np.testing.assert_array_equal(bundle["lock_actions"][:,0],bundle["particle_actions"][:,0])
        save(target,sig=check0,**bundle)
        if (i//32)%4==0:print(tag,variant,s,i,round(time.monotonic()-start,1),flush=True)
    print("complete",tag,variant,s,round(time.monotonic()-start,1),flush=True)
if __name__=="__main__":
    for method in sys.argv[4:]:run(sys.argv[1],method,int(sys.argv[2]),int(sys.argv[3]))
