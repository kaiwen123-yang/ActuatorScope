"""Physically ordered time-interval statistics for the shared six-axis trajectory model."""
from td_twin import Twin,physical,rhs,torch,np,nn
MODES=("cone","fixed_mean","dispersion","dispersion_fee","cone_fee","nodual")
def dissect(v):return v[...,3:15],v[...,18:30],v[...,31:43]
def replace(v,a,r,p):return torch.cat((v[...,:3],a,v[...,15:18],r,v[...,30:31],p,v[...,43:]),-1)
def project(v):
    """Euclidean projection of (signed mean, RMS, envelope) on |m| <= r <= p."""
    m,b,c=dissect(v);a=m.abs();ab=.5*(a+b);bc=.5*(b+c);abc=(a+b+c)/3.
    f=torch.minimum(torch.minimum(a,ab),abc).clamp_min(0.)
    g=torch.maximum(torch.minimum(ab,abc),torch.minimum(b,bc)).clamp_min(0.)
    h=torch.maximum(torch.maximum(c,bc),abc).clamp_min(0.)
    return replace(v,m.sign()*f,g,h)
def fixed(v):
    m,r,p=dissect(v)
    q=torch.maximum(r,m.abs())
    return replace(v,m,q,torch.maximum(p,q))
def deviation(v,ref,drift):
    """Start from the physical within-interval variation and fit log corrections with finite slopes."""
    mu,_,_=dissect(v)
    m0,r0,p0=dissect(ref)
    _,a,b=dissect(drift)
    # For a nearly constant interval, permit a nonzero variation. The floor is not a sensor specification.
    eps=2.e-6
    z=(r0.square()-m0.square()).clamp_min(0.)
    t=(z+eps**2)*torch.exp(4.*torch.tanh(.5*a))
    rms=(mu.square()+t).sqrt()
    slack=(p0-r0).clamp_min(eps)*torch.exp(2.*torch.tanh(.5*b))
    return replace(v,mu,rms,rms+slack)
def close(v,rule):
    return project(v) if rule=="cone"else fixed(v)
def states(y,prefix,past,base=None,learn=None,K=None,wire=None,net=None,mode="cone"):
    level=y["level"];delta=y["effect"]
    ref=level[:,None]
    stack=torch.cat((ref,ref+delta),1)
    if mode in ("dispersion","dispersion_fee"):
        A=rhs(K,wire)
        beam=torch.cat((base[:,None],base[:,None]+A),1)
        x=((level-learn)/net.n_l)[:,None]
        offset=torch.cat((x,x+(delta-A)/net.n_e),1)
        constrained=deviation(stack,beam,offset)
    else:constrained=close(stack,"fixed"if mode=="fixed_mean"else"cone")
    newlevel=constrained[:,0]
    newdelta=constrained[:,1:]-constrained[:,:1]
    # Unchanged channels use the original increment without a float32 cancellation.
    newdelta=replace(delta,*dissect(newdelta))
    nominal,power=physical(newlevel,newdelta,prefix,past,None if net is None else net.span)
    fee=power
    if mode.endswith("_fee"):fee=power+(y["fee"]-y["power"])
    return dict(y,level=newlevel,effect=newdelta,base_cost=nominal,power=power,fee=fee)
class Closed(Twin):
    def __init__(self,mode,scales):
        assert mode in MODES
        super().__init__("single" if mode=="nodual" else "paired",scales)
        self.mode=mode
    def forward(self,hist,base,learn,past,prefix,kernel,gradient,physical_grad,wire):
        y=super().forward(hist,base,learn,past,prefix,kernel,gradient,physical_grad,wire)
        return states(y,prefix,past,base,learn,kernel,wire,self,self.mode)
def unit():
    from scipy.optimize import nnls
    rng=np.random.default_rng(84899)
    x=torch.from_numpy(rng.normal(size=(40,61)))
    p=project(x)
    def flat(z):return torch.stack(dissect(z),-1).numpy().reshape(-1,3)
    y=flat(x);a=flat(p)
    basis=np.tril(np.ones((3,3)))
    u=[]
    for v in y:
        w=v.copy();w[0]=abs(v[0]);c=basis@nnls(basis,w)[0];c[0]*=np.sign(v[0]);u.append(c)
    gap=float(abs(a-np.stack(u)).max())
    assert gap<1.e-12
    # Against a feasible target, Euclidean projection cannot increase joint squared error.
    t=flat(fixed(torch.roll(x,1,0)))
    excess=((a-t)**2).sum(1)-((y-t)**2).sum(1)
    assert excess.max()<1.e-12
    near=float(abs(project(p)-p).max())
    assert near<1.e-12
    for v in (p,fixed(x),deviation(x,x,x)):
        m,r,h=dissect(v)
        assert torch.isfinite(v).all()and (abs(m)<=r+1.e-12).all()and (r<=h+1.e-12).all()
    # A two-point counterexample: projection can enlarge an action difference error.
    before=torch.zeros((2,61),dtype=torch.float64);before[:,3]=torch.tensor([3.,5.]);before[:,18]=torch.tensor([1.,4.]);before[:,31]=10.
    after=project(before)
    assert abs(float(after[1,3]-after[0,3])-2.5)<1.e-12
    return dict(triples=len(a),nnls=gap,idempotence=near,maximum_excess=float(excess.max()))
if __name__=="__main__":print(unit())
