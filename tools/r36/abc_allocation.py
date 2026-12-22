"""ABC1S. Learn finite proposal mass from historical fit and fixed virtual intervention spread."""
from common import *
import abc_support as a,abc_info as inf,abc_plant as p
import torch as t
from torch import nn
import sys
CHS=("clean","coarse","burst")
VIEWS=("original","continuous")
DIR=a.ROOT/"proposals";DIR.mkdir(exist_ok=True)
def conditions(f):
    with np.load(f) as z:
        check(np.array_equal(z["sig"],a.source()),"support identity")
        return {k:z[k] for k in z.files}
def sensor(z,i,ch):
    rng=np.random.default_rng([int(z["seed"]),i,831])
    n=len(z["par"])
    y=z["h"].copy()
    std=np.array(inf.CHANNELS[ch])
    y+=rng.normal(size=(n,1,24,2))*std
    if ch=="burst":
        start=rng.integers(5,22,n);col=rng.integers(2,size=n)
        mag=rng.uniform(6,20,n)*rng.choice([-1.,1.],n)
        for j in range(n):y[j,:,start[j]:start[j]+3,col[j]]+=mag[j]*std[col[j]]
    u=inf.QUANT
    return np.rint(y/u)*u,std

def feature(z,i):
    # No response from actual candidates is read here.
    make=lambda x:t.as_tensor(x,device="cuda",dtype=t.float32)
    bank=make(z["bank"])
    vs=make(z["probe"])
    n=bank.shape[0]
    diffs=(vs[:,:,[0,2],:]-vs[:,:,1:2,:])/make([2.,.25,.12,.10,8.])
    effects=diffs.flatten(2)
    world=make(np.c_[np.repeat(a.GRID,32,0),np.tile(p.BITS,(27,1))])
    rows=[]
    for ch in CHS:
        obs,s=sensor(z,i,ch)
        e=(bank[:,None]-make(obs)[:,:,None])/make(s)
        rho=2*t.log1p(e.square()/3.)
        fit=-rho.sum((-1,-2))
        mass=fit.softmax(-1)
        dev=effects[:,None]-t.bmm(mass,effects)[:,:,None,:]
        rms=dev.square().sum(-1).sqrt()
        # Fixed defense against loss of mass. Only relative tilts are observed during fitting.
        baseline=(mass*(rms+.015))
        cheap=.1*mass+.9*baseline/baseline.sum(-1,keepdim=True)
        evidence=t.cat((rho.mean(-2),rho.amax(-2),e.mean(-2).asinh(),e[:,:,:,-1].asinh()),-1)
        stat=t.stack((mass,fit.log_softmax(-1).clamp_min(-30)/10.,rms.log1p()),-1)
        x=t.cat([dev.asinh(),world[None,None].expand(n,2,-1,-1),evidence,stat],-1)
        rows.append((x.clamp(-10,10),mass,cheap))
    return [t.stack(z,1).flatten(0,1).flatten(0,1) for z in zip(*rows)]

class Allocation(nn.Module):
    def __init__(self):
        super().__init__()
        self.f=nn.Sequential(nn.Linear(29,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,1))
    def forward(self,x,mass):
        tilt=(5*t.tanh(self.f(x).squeeze(-1)/5)).exp()
        p=mass*tilt
        return .1*mass+.9*p/p.sum(-1,keepdim=True)
def lineage():return [*a.source().tolist(),sha(Path(__file__)),sha(Path(inf.__file__))]
def build():
    blocks=[]
    for i,f in enumerate(a.files("fit")):
        z=conditions(f);x,mass,_=feature(z,i)
        low=t.as_tensor(inf.price(z["future"]).mean(-1),device="cuda")
        g=low-low[:,:,4:5]
        g=g.repeat_interleave(6,0)
        centered=g-(mass[:,:,None]*g).sum(1,keepdim=True)
        target=mass*(.02+centered.square().mean(-1).sqrt())
        target=target/target.sum(-1,keepdim=True)
        blocks.append((x,mass,target))
    return [t.cat(z) for z in zip(*blocks)]
def path(seed):return DIR/f"net_{seed}.pt"
def train(seed):
    t.manual_seed(seed)
    net=Allocation().cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.002,fused=True)
    gen=t.Generator(device="cuda").manual_seed(seed+11)
    src=lineage()
    if path(seed).exists():
        check(t.load(path(seed),weights_only=True)["sig"]==src,"trained");return
    pack=build()
    temp=path(seed).with_suffix(".resume")
    start=0;curve=[]
    if temp.exists():
        v=t.load(temp,weights_only=True)
        check(v["sig"]==src,"old")
        start=v["step"];net.load_state_dict(v["net"]);opt.load_state_dict(v["opt"]);gen.set_state(v["gen"].cpu());curve=v["curve"]
    for step in range(start,960):
        ix=t.randint(len(pack[0]),(128,),device="cuda",generator=gen)
        x,w,label=[v[ix] for v in pack]
        pred=net(x,w)
        loss=(label*(label.clip(1.e-38).log()-pred.clip(1.e-38).log())).sum(1).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if (step+1)%120==0:
            check(bool(t.isfinite(loss)),"loss")
            curve.append(loss.item())
            print(seed,step+1,curve[-1],t.cuda.max_memory_allocated()//2**20,flush=True)
            check(lineage()==src,"code")
            dst=path(seed) if step==959 else temp
            part=path(seed).with_suffix(".part")
            t.save(dict(sig=src,step=step+1,curve=curve,gen=gen.get_state(),net=net.state_dict(),opt=opt.state_dict()),part)
            part.replace(dst)
    if temp.exists():temp.unlink()
@t.inference_mode()
def predict(tag):
    nets=[]
    for s in SEEDS:
        net=Allocation().cuda()
        val=t.load(path(s),weights_only=True)
        check(val["sig"]==lineage() and val["step"]==960,"weights")
        net.load_state_dict(val["net"]);nets.append(net.eval())
    for j,f in enumerate(a.files(tag)):
        z=conditions(f);x,mass,cheap=feature(z,j)
        props=t.stack([mass,cheap,*[net(x,mass) for net in nets]],1).view(a.BS,3,2,5,864).cpu().numpy()
        np.testing.assert_allclose(props.sum(-1),1,atol=2.e-6)
        save(DIR/f.name,proposals=props,sig=np.array([sha(f),*lineage(),*[sha(path(s))for s in SEEDS]]))
    print("ready",tag)
if __name__=="__main__":
    verify()
    t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.18);t.backends.cuda.matmul.allow_tf32=False
    if sys.argv[1]=="fit":train(int(sys.argv[2]))
    else:
        for tag in sys.argv[1:]:predict(tag)
