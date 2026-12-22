"""Observation-only population fit and same-device candidate propagation."""
import torch as t
import numpy as np
import sys,os,time,json
import p1g_plant as p
from pathlib import Path
H=p.H
def signature():return [*p.src(),p.co.sha(__file__)]
def tensor(z,dev='cuda'):return t.as_tensor(z,dtype=t.float32,device=dev).contiguous()
def setup():
    p.co.verify();t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.24)
    t.backends.cuda.matmul.allow_tf32=False
def visible(d):
    return {k:d[k]for k in ('commands','rx','valid')}
def unpack(z):
    h=z*tensor(p.HIGH-p.LOW)+tensor(p.LOW)
    h[:,:,6:]=h[:,:,6:].round()
    return t.cat([h,t.zeros_like(h[:,:,:1])],2).contiguous()
def score(u,x,y,mask,sub):
    local,_=p.simulate(unpack(x),u,sub=sub)
    r=(local-y[:,None])*mask[:,None]/tensor([.0018,.065,.042])
    return (r*r*.25).log1p().mean((2,3))
def gather(x,i):return t.gather(x,1,i[...,None].expand(-1,-1,x.size(-1)))
def top(u,x,y,mask,sub,k):
    err=score(u,x,y,mask,sub)
    idx=t.argsort(err,dim=1,stable=True)[:,:k]
    return gather(x,idx)
def fit(row):
    # Fixed draws across devices. Fitting never receives a future plan.
    assert set(row)=={'rx','commands','valid'}
    u,y,mask=[tensor(row[k])for k in ('commands','rx','valid')]
    n=len(u);assert u.shape==(n,48)and y.shape==mask.shape==(n,48,3)
    assert t.isfinite(y).all()and ((mask==0)|(mask==1)).all()
    gen=t.Generator(device='cuda').manual_seed(623410)
    noise=lambda m:t.randn(1,m,8,device='cuda',generator=gen)
    z=t.quasirandom.SobolEngine(8,scramble=True,seed=537).draw(384).cuda()
    x=top(u,z[None].expand(n,-1,-1),y,mask,1,16)
    for k,d in enumerate([.23,.14,.09,.06,.04,.025,.018]):
        core=x[:,:8];draw=core.repeat(1,12,1)+noise(96)*d
        reg=core.mean(1,keepdim=True)+noise(32)*(core.std(1,keepdim=True)+d*.4)
        x=top(u,t.cat([x,draw,reg],1).clamp(0.,1.),y,mask,1 if k<5 else 2,16)
    # Refine both discrete clocks, then damped continuous Gauss-Newton from four anchors.
    clocks=t.cartesian_prod(t.arange(-1,2),t.arange(-1,2)).cuda()/tensor([13.,5.])
    delta=t.cat([t.zeros(9,6,device='cuda'),clocks],1)
    best=x[:,:4]
    for h in range(5):
        opts=(best[:,:,None]+delta).flatten(1,2).clamp(0.,1.)
        costs=score(u,opts,y,mask,2).view(n,4,9)
        idx=costs.argmin(-1)+9*t.arange(4,device='cuda')
        best=gather(opts,idx)
        eps=[.04,.024,.014,.009,.005][h]
        I=t.eye(8,device='cuda')[:6]*eps
        offsets=t.cat([t.zeros(1,8,device='cuda'),I,-I])
        test=(best[:,:,None]+offsets).flatten(1,2)
        local,_=p.simulate(unpack(test),u,sub=2)
        v=((local-y[:,None])*mask[:,None]/tensor([.0012,.045,.03])).view(n,4,13,144)
        J=(v[:,:,1:7]-v[:,:,7:])/(2*eps)
        r=v[:,:,0]; jw=J/(1+.12*r[:,:,None].square())
        G=jw@J.transpose(-1,-2)+t.eye(6,device='cuda')*18
        step=t.linalg.solve_ex(G,(jw@r[...,None])).result.squeeze(-1).clamp(-.25,.25)
        step=t.cat([step,t.zeros_like(best[:,:,6:])],-1)
        trial=(best[:,:,None]-step[:,:,None]*tensor([0,.35,.7,1.])[None,None,:,None]).flatten(1,2).clamp(0.,1.)
        cost=score(u,trial,y,mask,2).view(n,4,4)
        best=gather(trial,cost.argmin(-1)+4*t.arange(4,device='cuda'))
    # The uncertainty stencil keeps spread even when the elite population collapses.
    elite=top(u,t.cat([best,x],1),y,mask,2,4)
    scale=tensor([.04,.055,.07,.10,.06,.13,0.,0.])
    ax=t.eye(8,device='cuda')[:6]*scale
    points=(elite[:,:1]+t.cat([ax,-ax])[None]).clamp(0.,1.)
    return t.cat([elite,points],1)
def forward(row,plans,sub=4):
    pars=fit(row)
    u,c=tensor(row['commands']),tensor(plans)
    assert c.shape==(len(u),4,10)
    prior=unpack(pars)
    history,future=p.simulate(prior,u,c,sub=sub)
    y,mask=tensor(row['rx']),tensor(row['valid'])
    cost=(((history[...,:3]-y[:,None])*mask[:,None]/tensor([.0012,.045,.03])).square()*.25).log1p().mean((2,3))
    assert t.isfinite(history).all() and t.isfinite(future).all()
    assert t.equal(future[:,:,1,:2],future[:,:,3,:2]) if t.equal(c[:,1,:2],c[:,3,:2]) else True
    return {k:v.cpu().numpy()for k,v in dict(estimate=pars,past=history,roll=future,cost=cost).items()}
def bankfile(tag):return H/'bank'/f'{tag}.npz'
def taghash(tag):return [*signature(),p.co.sha(p.folder(tag))]
def read(tag):
    f=bankfile(tag);obj=json.loads(f.with_suffix('.json').read_text())
    p.check(obj['sig']==taghash(tag)and obj['sha']==p.co.sha(f),'stale bank '+tag)
    with np.load(f,allow_pickle=False)as z:return {k:z[k]for k in z.files}
@t.inference_mode()
def make(tag):
    f=bankfile(tag)
    if f.with_suffix('.json').exists():read(tag);return
    raw=p.get(tag);t0=time.monotonic();sig=taghash(tag);rows=[]
    for i in range(0,len(raw['commands']),512):
        h={k:v[i:i+512]for k,v in visible(raw).items()}
        rows.append(forward(h,raw['plans'][i:i+512]))
    out={k:np.concatenate([q[k]for q in rows])for k in rows[0]}
    assert sig==taghash(tag)
    p.co.save(f,**out)
    p.co.write(f.with_suffix('.json'),dict(tag=tag,sig=sig,sha=p.co.sha(f)))
    print('BANK',tag,round(time.monotonic()-t0,2),'loss',round(float(out['cost'].min(1).mean()),5),flush=True)
if __name__=='__main__':
    setup()
    for tag in sys.argv[1:]: make(tag)
