"""P1H: refit each contact-memory family from the same 50 Hz history.
Every future command inherits exactly the same state support and delay equivalence classes."""
import p1g_refine as r
from p1g_refine import b,p,T
import torch as t, numpy as np, sys,json,time,os
from pathlib import Path
H=p.co.RUN/'p1h2'
for f in ('data','state','models','logs','bank','reports','pred','tmp'):(H/f).mkdir(exist_ok=True,parents=True)
ETA=(0.,.15,.30,.45,.60)
SPLITS=dict(pilot=(393000,256),train=(393010,8192),valid=(393011,1024),
            id1=(393012,2048),id2=(393013,2048),ood1=(393014,2048),ood2=(393015,2048))
TEST=('id1','id2','ood1','ood2')
STRESS=('high','clocks','mechanics','blank')
def src():return [*r.src(),p.co.sha(__file__),p.co.sha(p.co.TOP/'experiments/r36/p1h_plan.md')]
def datafile(tag):return H/'data'/f'{tag}.npz'
def bankfile(tag):return H/'bank'/f'{tag}.npz'
def meta(f):return f.with_suffix('.json')
def get(tag,bank=False):
    f=bankfile(tag)if bank else datafile(tag)
    receipt=json.loads(meta(f).read_text())
    assert receipt['sha']==p.co.sha(f) and receipt['code']==src() and receipt['tag']==tag
    if bank:assert receipt['data']==p.co.sha(datafile(tag))
    with np.load(f,allow_pickle=False)as q:return {k:q[k]for k in q.files}
def generate(tag):
    f=datafile(tag)
    if meta(f).exists():get(tag);return
    seed,n=SPLITS['id1' if tag in STRESS else tag]
    ood=tag.startswith('ood')
    name='oodH' if ood else 'regularH'
    p.SPLIT[name]=(seed,n)
    raw=p.proc(name)
    param=raw['params'].copy()
    gen=np.random.default_rng([seed,8519])
    v=gen.uniform(.025,.54,n)
    v[gen.uniform(size=n)<.20]=0.
    if ood or tag=='high':v=gen.uniform(.615,.78,n)
    z=np.random.default_rng([seed,1949])
    if tag=='clocks':param[:,6:8]=np.rint(z.uniform([12,3],[18,6],(n,2)))
    if tag=='mechanics':
        param[:,:6]=z.uniform([.0145,35.,.007,.08,.11,3.5],[.0185,100.,.010,.34,.21,5.5],(n,6))
    param[:,8]=v
    cmd=raw['commands'];plans=raw['plans']
    h,y=p.simulate(param[:,None].copy(),cmd,plans,sub=4)
    # A second truth timeline with the same observations. Never sent to an estimator.
    shift=param.copy();shift[:,6]+=shift[:,7];shift[:,7]=0.
    obs,aligned=p.simulate(shift[:,None].copy(),cmd,plans,sub=4)
    np.testing.assert_array_equal(obs[...,:3],h[...,:3])
    np.testing.assert_array_equal(aligned[...,:3],y[...,:3])
    assert np.array_equal(y[:,0,1,:2],y[:,0,3,:2])
    eps=np.random.default_rng([seed,817]).normal(size=(n,48,3))
    rx=np.rint((h[:,0,:,:3]+eps*p.SIGMA)/p.UNIT)*p.UNIT
    valid=np.ones_like(rx)
    if tag=='blank':
        valid[:,27:30]=0;valid[:,42:46,2]=0;rx*=valid
    p.co.save(f,commands=cmd,rx=rx,valid=valid,plans=plans,truth=y[:,0,:,:,:6],
              aligned=aligned[:,0,:,:,:6],params=param)
    p.co.write(meta(f),dict(tag=tag,code=src(),seed=seed,sha=p.co.sha(f)))
    print('TEACHER',tag,n,flush=True)
def physical(z,eta):
    a=r.real(z);a[:,:,8]=eta
    return a
def residual(x,z,eta,sub=2):
    u,y,m=x
    h=p.simulate(physical(z,eta),u,sub=sub)[0]
    return (h-y[:,None])*m[:,None]
def fit(vis):
    assert set(vis)=={'commands','rx','valid'}
    x=tuple(T(vis[k])for k in ('commands','rx','valid'))
    first=b.fit(vis)
    anchor=r.identify(vis,first)
    n=len(first)
    # Two initial solutions for each mechanism. Keep the strongest single-model center.
    start=anchor[:,[0,2]].repeat(1,len(ETA),1)
    eta=T(ETA).repeat_interleave(2)[None].expand(n,-1)
    v=start.clone();W=v.size(1)
    offsets=T([0.,1.,-1.,2.,-2.])
    I=t.eye(7,device='cuda')[:6]
    def take(trial,k):
        cost=r.rloss(residual(x,trial,eta.repeat_interleave(k,1))).view(n,W,k)
        return b.gather(trial,cost.argmin(2)+t.arange(W,device='cuda')*k)
    for eps in [.045,.025,.013,.008,.004,.002]:
        delta=t.zeros(5,7,device='cuda');delta[:,6]=offsets/23
        v=take((v[:,:,None]+delta).flatten(1,2).clamp(0.,1.),5)
        diff=t.cat([t.zeros(1,7,device='cuda'),I*eps,-I*eps],0)
        local=(v[:,:,None]+diff).flatten(1,2).clamp(0.,1.)
        y=residual(x,local,eta.repeat_interleave(13,1))/T([.0012,.045,.03])
        y=y.view(n,W,13,144)
        span=(local.view(n,W,13,7)[:,:,1:7]-local.view(n,W,13,7)[:,:,7:]).diagonal(dim1=-2,dim2=-1)
        J=(y[:,:,1:7]-y[:,:,7:])/span[...,None].clamp_min(1.e-6)
        e=y[:,:,0];A=J/(1.+.2*e[:,:,None].square())
        step=t.linalg.solve_ex(A@J.transpose(-1,-2)+t.eye(6,device='cuda')*6.,A@e[...,None]).result.squeeze(-1).clamp(-.25,.25)
        step=t.cat([step,t.zeros_like(step[:,:,:1])],-1)
        v=take((v[:,:,None]-step[:,:,None]*T([0.,.25,.6,1.])[None,None,:,None]).flatten(1,2).clamp(0.,1.),4)
    test=t.cat([v.view(n,5,2,-1),start.view(n,5,2,-1)],2).flatten(1,2)
    cost=r.rloss(residual(x,test,T(ETA).repeat_interleave(4)[None],4)).view(n,5,4)
    chosen=b.gather(test,cost.argmin(2)+4*t.arange(5,device='cuda'))
    return chosen
def propagate(vis,plan,v):
    # Each model corresponds to a single joint mechanism. No action is available to fit().
    assert set(vis)=={'commands','rx','valid'}
    u,y,m=(T(vis[k]) for k in ('commands','rx','valid'))
    n=len(v);c=T(plan)
    theta=physical(v,T(ETA)[None])
    hh,yy=p.simulate(theta,u,c,sub=4)
    cost=r.rloss((hh[...,:3]-y[:,None])*m[:,None])
    theta2,pn,pw=r.clock(v)
    theta2[:,:,8]=T(ETA).repeat_interleave(7)[None]
    h,f=p.simulate(theta2,u,c,sub=4)
    f=f.reshape(n,5,7,4,10,9)[...,:6]
    assert ((h.view(n,5,7,48,9)[...,:3]-hh[:,:,None,:,:3])*pw[:,:,:,None,None]).abs().max()<1.e-6
    assert ((f[...,:3]-yy[:,:,None,:,:,:3])*pw[:,:,:,None,None,None]).abs().max()<1.e-6
    avg=(f*pn[:,:,:,None,None,None]).sum(2)
    wide=(f*pw[:,:,:,None,None,None]).sum(2)
    return dict(theta=v,history=hh,cost=cost,aligned=yy[...,:6],physical=avg,wide=wide)
def equivariant_teacher(d):
    # Training-only Rao-Blackwellization over the unseen phase split; uses teacher parameters.
    u,y=T(d['commands']),T(d['plans'])
    z=T(d['params'])[:,None,:].contiguous()
    x=(z[:,:,:7]-T(r.L))/(T(r.U)-T(r.L))
    x[:,:,6]=(z[:,:,6:8].sum(2)-1.)/23
    phi,pn,_=r.clock(x);phi[:,:,8]=z[:,:,8]
    truth=p.simulate(phi,u,y,sub=4)[1][...,:6]
    post=(truth*pn[:,0,:,None,None,None]).sum(1)
    assert post.shape==(len(z),4,10,6)
    t.testing.assert_close(post[...,:3],(truth[:,:,:,:,:3]*pn[:,0,:,None,None,None]).sum(1),rtol=1e-6,atol=1e-6)
    return post
@t.inference_mode()
def prepare(tag):
    target=bankfile(tag)
    if meta(target).exists():get(tag,True);return
    raw=get(tag);tic=time.monotonic();rows=[]
    for i in range(0,len(raw['rx']),512):
        view={k:u[i:i+512]for k,u in raw.items()}
        obs=b.visible(view)
        theta=fit(obs)
        features=propagate(obs,view['plans'],theta)
        if tag in ('train','pilot'):
            features['label_only']=equivariant_teacher(view)
        assert all(t.isfinite(x).all() for x in features.values())
        rows.append({k:x.cpu().numpy() for k,x in features.items()})
    p.co.save(target,**{k:np.concatenate([q[k]for q in rows])for k in rows[0]})
    p.co.write(meta(target),dict(tag=tag,code=src(),sha=p.co.sha(target),data=p.co.sha(datafile(tag))))
    print('FITS',tag,len(raw['rx']),round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    p.co.verify()
    if sys.argv[1]=='fit':b.setup()
    for tag in ('pilot','train','valid',*TEST,*STRESS):
        if sys.argv[1]=='generate':generate(tag)
        elif sys.argv[1]=='fit':prepare(tag)
        else:raise ValueError(sys.argv[1])
