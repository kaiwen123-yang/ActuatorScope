"""P1 low-rate synthetic preload and relaxation. No device or archived folds."""
from pathlib import Path
import os, json, hashlib, time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from scipy.special import ndtr, softmax
import common as co

HOME=co.RUN/'p1a'
for sub in ('data','models','pred','reports','tmp','state','logs'):
    (HOME/sub).mkdir(parents=True,exist_ok=True)
SPLITS=dict(pilot=(391000,256),train=(391010,12288),valid=(391011,1024),
            dev1=(391012,2048),dev2=(391013,2048),shift1=(391014,2048),shift2=(391015,2048))
EVAL=('dev1','dev2','shift1','shift2')
KINDS=('hold','constant','affine','coupled')
JSET=np.array([.012,.016,.020,.014,.019])
K,B,KT,ELL=6.,1.2,.60,np.pi/180
ACTIONS=np.array([1.5,4.,5.,5.7])
PRE=np.array([0.,.5,1.])
QUANT=np.array([.1,10.,.01])
NOISE=np.array([.024,4.,.012])
TIME=np.arange(1,11)*.02
PHASE=np.array([0.,.005,.010,.015])
GRID=np.linspace(0,1,201)
RATE=np.r_[0.,np.exp(np.linspace(-3.5,1.6,80))]
PROTOCOL=co.TOP/'experiments/r36/p1_plan.md'
SEEDS=(4111,4112,4113)
def hashfile(p):
    return co.sha(Path(p))
def sources():
    return [hashfile(p) for p in (Path(__file__),co.__file__,PROTOCOL,co.TOP/'config/r36.json')]
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def safe_json(p,x):
    co.write(p,x)
def step(j,k,eq,t,x=0.,v=0.):
    # J*x'' + B*x' + k*(x-eq) = 0. Continuous at double root.
    a=B/(2*j)
    d=np.sqrt(np.maximum(0,a*a-k/j))
    c=np.cosh(d*t)
    s=np.sinh(d*t)/np.where(d>1e-5,d,1.)
    s=np.where(d>1e-5,s,t)
    w=np.exp(-a*t)
    y=x-eq
    return eq+w*(y*c+(v+a*y)*s),w*(v*c-(a*v+k/j*y)*s)

def trajectory(j,g,r,t=TIME):
    """Positive coordinate. g is surviving magnitude. z=(-g,g), b=(1,3)."""
    j,g,r=np.broadcast_arrays(np.asarray(j,float),np.asarray(g,float),np.asarray(r,float))
    check((j>0).all() and (j<=.020).all() and (g>=0).all() and (g<=1).all() and
          (r>=0).all() and (r<=6.).all(),'analytic domain')
    t=np.asarray(t,float)
    lo=np.zeros_like(g);hi=lo+float(t.max())
    boundary=1+g
    for _ in range(33):
        m=(lo+hi)*.5
        hit=step(j,3*K,r/3,m)[0]>boundary
        lo,hi=np.where(hit,lo,m),np.where(hit,m,hi)
    _,v0=step(j,3*K,r/3,hi)
    x,v=step(j[...,None],3*K,r[...,None]/3,t)
    tail=np.maximum(0.,t-hi[...,None])
    u,w=step(j[...,None],2*K,((r-1-g)/2)[...,None],tail,boundary[...,None],v0[...,None])
    after=t>hi[...,None]
    x,v=np.where(after,u,x),np.where(after,w,v)
    check((v>=-1.e-7).all() and (x<=3-g[...,None]+1.e-8).all(),'monotonicity or second slide')
    return np.stack([x,14.*v,(K*ELL/KT)*(r[...,None]-x)],-1)

def stops(turns):
    z=np.zeros((*turns.shape[:-1],2))
    b=np.array([1.,3.])
    for delta in np.diff(turns,axis=-1).transpose(-1,*range(turns.ndim-1)):
        z=np.clip(z+delta[...,None],-b,b)
    return z
def paths(a):
    return np.stack([0*a,np.where(a>0,-3-a,0.),1+a,0*a],-1)
def memory(a):
    z=stops(paths(a))
    np.testing.assert_allclose(z.sum(-1),0.,atol=1e-12)
    return z[...,1]
@lru_cache(None)
def tables():
    # This dictionary uses only declared mechanics, known commands and known load.
    query=trajectory(JSET[:,None,None,None],GRID[None,:,None,None]*memory(PRE)[None,None,:,None],
                     ACTIONS[None,None,None,:])
    cal=trajectory(JSET[:,None,None],GRID[None,None,:],5.6,TIME[None,None,None,:]-PHASE[None,:,None,None])
    return query,cal

def calibrated(gid,phase,duration,packets,noise):
    # Invert eight *completed* calibration trials. Quantized Gaussian likelihood.
    # Exact forward values on a common grid; interpolate the two adjacent sensor predictions.
    n=len(gid)
    bank=tables()[1]
    likelihood=np.zeros((n,8,len(RATE)))
    for k in range(8):
        gamma=np.exp(-duration[:,k,None]*RATE)
        index=gamma*200
        lower=np.minimum(index.astype(int),199)
        ref=bank[gid[:,None],phase[:,k,None],lower]
        inc=bank[gid[:,None],phase[:,k,None],lower+1]-ref
        mu=ref+(index-lower)[...,None,None]*inc
        e=packets[:,k,None]-mu
        sd=noise[:,k,None,None,:]
        # Stable evaluation in the less saturated Gaussian tail.
        d=np.abs(e)
        ph=ndtr((QUANT*.5-d)/sd)-ndtr((-QUANT*.5-d)/sd)
        likelihood[:,k]=np.log(np.maximum(ph,1.e-35)).sum((-1,-2))
    return likelihood-likelihood.max(-1,keepdims=True)

def covariates(s):
    a,b,sign=s[...,0],s[...,1],s[...,2]
    return np.stack([np.ones_like(a),a,b,sign,a*b,np.sin(2.3*a)*b,sign*a],-1)
def describe(s,profile):
    z=covariates(s)
    y=np.log(np.maximum(RATE,.012))
    post=softmax(profile,-1)
    mu=post@y
    var=(post@(y*y)-mu**2).clip(0)
    info=1./(.08+var)
    # Estimate signed influence of each calibration on the query direction.
    design=z[:,:8]
    reg=np.array([.06,1.5,1.5,2.,3.,3.,3.])
    rhs=design.transpose(0,2,1)*info[:,None,:]
    gram=rhs@design+np.diag(reg)
    coeff=np.linalg.solve(gram,rhs)
    weights=(z[:,8:9]@coeff)[:,0]
    local=weights@np.ones(8)
    mean=(weights*mu).sum(1)
    conf=np.sqrt((weights**2*var).sum(1))
    q=np.stack([mean,conf,local,(weights**2).sum(1)],-1)
    return np.stack([mu,np.sqrt(var),post[:,:,0],info/12.5,weights,weights*mu],-1),q

def contexts(rng,n,shift):
    # The two coordinates encode observed numbers of 20 ms loading ticks
    # (duration of the loading ramp, duration at the positive platform).
    u=rng.integers(8,33,(n,9,2))
    if shift:
        u[:,8,:]=rng.choice([5,6,34,35],(n,2))
    sign=2*rng.integers(0,2,(n,9))-1
    s=np.concatenate([(u-20)/12,sign[...,None]],-1)
    d=rng.integers(24,76,(n,9))
    if shift:d[:,8]=rng.choice(np.r_[15:23,85:116],n)
    return s,d*.02

def hidden(rng,s,kind):
    # Plant only. No class index or coefficient passed to any learned estimator.
    n=len(s);z=covariates(s)
    weights=rng.normal(size=(n,7))*[.46,.51,.39,.22,.43,.35,.24]
    weights[:,0]-=.2
    weights[kind<=1,1:]=0
    weights[kind==2,4:]=0
    rate=np.exp(np.einsum('ncm,nm->nc',z,weights).clip(-3.3,1.55))
    rate[kind==0]=0.
    return rate

def block(job):
    root,start,shift,stress=job
    n=128
    rg=np.random.default_rng([root,start,471])
    ids=np.arange(start,start+n)
    kind=np.choose(ids%8,[0,1,1,2,2,3,3,3])
    s,d=contexts(rg,n,shift)
    Jid=rg.integers(0,3,n) if not shift else rg.integers(3,5,n)
    gc=hidden(rg,s,kind)
    phase=rg.integers(0,len(PHASE),(n,8))
    sig=NOISE*rg.choice([1.,1.8],(n,8,1),p=[.7,.3])
    eps=rg.normal(size=(n,8,10,3))
    if stress=='mass':
        Jid=rg.integers(3,5,n)
    if stress=='dwell':
        d[:,8]=rg.choice(np.r_[15:23,85:116],n)*.02
    if stress=='path':
        s[:,8,:2]=rg.choice([-1.25,1.25],(n,2))
        # Same physical coefficients, changed history. Repeat only deterministic hidden draw.
        clone=np.random.default_rng([root,start,471])
        contexts(clone,n,False);clone.integers(0,3,n)
        gc=hidden(clone,s,kind)
    if stress=='sensor':
        sig=sig*2
    gamma=np.exp(-gc*d)
    if stress=='mixture':
        gamma=.55*np.exp(-.24*gc*d)+.45*np.exp(-3.4*gc*d)
    j=JSET[Jid]
    delay=PHASE[phase]
    cal=trajectory(j[:,None],gamma[:,:8],5.6,TIME[None,None,:]-delay[...,None])
    # Mirror negative trials to the canonical reversal direction after quantization.
    sign=s[:,:8,2,None,None]
    y=np.round((cal*sign+sig[:,:,None,:]*eps)/QUANT)*QUANT*sign
    prof=calibrated(Jid,phase,d[:,:8],y,sig)
    summary,q=describe(s,prof)
    # Future response on 3 preload paths x 4 actions. No interpolation in teacher.
    a=memory(PRE)
    true=trajectory(j[:,None,None],a[None,:,None]*gamma[:,8,None,None],ACTIONS[None,None,:])
    trial=np.round((true+rg.normal(size=(n,1,1,10,3))*NOISE)/QUANT)*QUANT
    # Declared prehistory descriptors and all ten actual packets per calibration.
    # Query slot has no post-cut measurement. All network variants share scaling.
    ctx=np.stack([*s.transpose(2,0,1),d-1,np.broadcast_to((j[:,None]-.016)/.004,d.shape)],-1)
    data=np.zeros((n,9,32))
    data[:,:8,:2]=np.stack([delay/.015,sig[...,0]/NOISE[0]-1],-1)
    data[:,:8,2:]=(y/[2.,450.,1.]).reshape(n,8,-1)
    ev=np.zeros((n,9,10))
    ev[:,:8,:6]=summary
    ev[:,8,6:]=q
    return dict(ids=ids,context=ctx,obs=data,evidence=ev,load=Jid,profile=prof,
                truth=true,packet=trial,law=kind,survive=gamma[:,8])

def cache(tag):return HOME/'data'/(tag+'.npz')
def manifest(tag):return cache(tag).with_suffix('.json')
STRESS=('mass','dwell','path','sensor','mixture')
def signature(tag):
    return dict(code=sources(),tag=tag,split=list(SPLITS['dev1' if tag in STRESS else tag]))
def read(tag):
    m=json.loads(manifest(tag).read_text())
    check(m['spec']==signature(tag) and m['sha']==hashfile(cache(tag)),'stale data '+tag)
    with np.load(cache(tag),allow_pickle=False) as f:return {k:f[k] for k in f.files}
def make(tag,pool):
    if manifest(tag).exists():
        read(tag);return
    spec=signature(tag);seed,size=spec['split']
    jobs=[(seed,i,tag.startswith('shift'),tag) for i in range(0,size,128)]
    chunks=list(pool.map(block,jobs))
    d={k:np.concatenate([u[k] for u in chunks])for k in chunks[0]}
    for k,a in d.items():
        check(len(a)==size and np.isfinite(a).all(),k)
        if a.dtype.kind=='f':d[k]=a.astype(np.float32)
    np.testing.assert_array_equal(d['ids'],np.arange(size))
    np.testing.assert_array_equal(d['obs'][:,8],0.)
    check(np.max(np.ptp(d['truth'][:,:,0],axis=1))<1.e-6,'weak equality')
    check(np.ptp(d['truth'][:,0],axis=1).max()>0,'commands differ')
    co.save(cache(tag),**d)
    safe_json(manifest(tag),dict(spec=spec,sha=hashfile(cache(tag))))
    print('DATA',tag,size,cache(tag).stat().st_size,flush=True)

if __name__=='__main__':
    import sys
    co.verify()
    with ProcessPoolExecutor(int(os.getenv('P1_CPU','16')))as pool:
        for tag in sys.argv[1:]:
            check(tag in {*SPLITS,*STRESS},tag)
            make(tag,pool)
