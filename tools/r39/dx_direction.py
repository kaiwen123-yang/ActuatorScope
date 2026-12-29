"""Geometrically stratified stress directions selected before any response or risk label."""
from mx_dxtether import *
AXES=np.arange(5)
MAX_KNOWN=48.
N_AX=48
DIR_SEED=4019201
GRID_N=1024
DFILES_T=PULLFILES+("mx_dxtether.py","dx_direction.py",DIR/"dxtethercheck/summary/done.json")

@lru_cache(None)
def sphere():
    x=np.arange(GRID_N);z=1.-2.*(x+.5)/GRID_N
    r=np.sqrt(1.-z*z)
    return np.column_stack([np.cos(2.399963*x)*r,np.sin(2.399963*x)*r,z])

def screen_geometry(q):
    body=plant.robot(.39);data=mj.MjData(body)
    _,bias,_,J,p=plant.terms(body,data,q,ZERO8[0])
    g=sphere()
    projected=-g@J
    # Crossing of |bias + projected * tension| with the positive synthetic warning envelope.
    crossing=(LEVEL*plant.CAP-np.sign(projected)*bias)/np.maximum(1.e-12,abs(projected))
    k=np.argmin(crossing,axis=1)
    first=crossing.min(1)
    r=abs(bias+projected*first[:,None])/plant.CAP
    gap=LEVEL-np.sort(r,axis=1)[:,-2]
    good=(first<=MAX_KNOWN)&(first>=6.)&(gap>.01)
    possible=np.bincount(k[good],minlength=6)>0
    return k,first,gap,good,possible

def layout(seed,i):
    axis=i%5
    rng=np.random.default_rng([seed,i,81])
    for attempt in range(100):
        raw=i*100+attempt
        q,_,_=draw(seed,raw)
        k,first,gap,good,possible=screen_geometry(q)
        select=np.flatnonzero(good&(k==axis))
        if not len(select):continue
        # Among a geometry-only angular grid choose a direction independently of actuator and k draws.
        idx=int(rng.choice(select))
        ratio=(.82,.96,1.04,1.12)[(i//20)%4]
        return raw,sphere()[idx].copy(),float(first[idx]*ratio),attempt+1,float(first[idx]),float(gap[idx])
    raise RuntimeError("No prior-supported directions")

def design(seed,i):
    raw,d,level,n,fd,gap=layout(seed,i)
    return raw,d,level,n,fd,gap,C_DRIVER[(i//5)%4]

def condition(seed,i):
    raw,axis,demand,n,fd,spread,family=design(seed,i)
    shared=common(seed,raw,0)
    geo=shared[0]
    d,o,s,past,e,eta=prefix9(seed,raw,family,0,shared)
    _,sent,_=issue(d,o,s,e,eta,full=False)
    bank=filter_bank(d,compile_geo(d),geo,True)
    z,j=choose_model(compact(bank),"hard")
    base=np.vstack((d["u"][:P],sent))
    ref=load_ref(demand)
    rng=np.random.default_rng([seed,raw,691])
    perturb=rng.normal(size=(END//50,12))*NOISE
    policy=Resist(geo,z,axis,ref,base[-1],o.x[OBS]+perturb[0])
    k=float(rng.uniform(540.,900.));damping=float(rng.uniform(6.,15.))
    env=tether_env(ref,axis,policy.center,geo,k,damping,"normal")
    values=[];y=[];cmd=[];flags=[];force=[]
    for t in range(0,EARLIEST,50):
        obs=o.x[OBS]+perturb[t//50]
        u,f,flag=policy.step(obs,t,policy.q)
        cmd.append(u);flags.append(flag);y.append(obs);force.append(f)
        values.append(o.step(u,env[t:t+50]))
        if t==ACH:h=policy.snapshot()
    meta=dict(axis_design=i%5,raw=raw,screens=n,critical=fd,gap=spread)
    info=dict(d=d,axis=axis,ref=ref,demand=demand,policy=policy,history=np.stack(y)[:ACH//50+1],
           issued=np.stack(cmd)[:ACH//50+1],state=h,force=np.array(force)[:ACH//50+1],base=base,
           theta=z,mode=j,bank=bank)
    ref0=dict(initial=o.state(),policy=policy.snapshot(),history=np.vstack(values),noise=perturb,actual=o,
              env=env,flags=np.array(flags))
    policy.restore(h)
    return info,ref0,meta

def test_distribution(seed=4019203,n=768):
    values=[]
    for i in range(n):
        q,_,_=draw(seed,i)
        values.append(screen_geometry(q)[-1])
    return np.sum(values,axis=0)
