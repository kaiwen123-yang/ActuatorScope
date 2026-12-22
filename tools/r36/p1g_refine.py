"""Re-fit a single identifiable clock; marginalize admissible delay allocations analytically.
History and prospective plans have distinct entry points. No access to teacher states."""
import torch as t
import sys,time,json
import numpy as np
from pathlib import Path
import p1g_plant as p,p1g_bank as b
from p1g_bank import tensor as T
H=p.H
L=[.003,28.,.00025,.055,.012,.02,1.]
U=[.020,174.,.0115,.42,.24,6.5,24.]
DIR=H/'refined';DIR.mkdir(exist_ok=True)
def src():return [*b.signature(),p.co.sha(__file__)]
def real(z):
    v=T(L)+z*(T(U)-T(L))
    v[:,:,6]=v[:,:,6].round()
    return t.cat([v,t.zeros_like(v[:,:,:2])],2).contiguous()
def rloss(dy):
    return (1.+(dy/T([.0012,.045,.03])).square()*.25).log().mean((2,3))
def residual(x,pool,sub=2):
    u,y,mask=x
    h,_=p.simulate(real(pool),u,sub=sub)
    return (h-y[:,None])*mask[:,None]
def best(x,pool,k):
    loss=rloss(residual(x,pool))
    return b.gather(pool,t.argsort(loss,dim=1,stable=True)[:,:k])
def identify(vis,first):
    assert set(vis)=={'commands','rx','valid'}
    x=tuple(T(vis[k])for k in ('commands','rx','valid'))
    p0=b.unpack(T(first))
    axis=t.cat([p0[:,:,:6],p0[:,:,6:8].sum(2,keepdim=True)],-1)
    z0=(axis-T(L))/(T(U)-T(L))
    n=len(z0)
    # Expanded support independent of evaluation split. Always retain previous fitted hypotheses.
    cube=t.quasirandom.SobolEngine(7,scramble=True,seed=922).draw(384).cuda()
    z=best(x,t.cat([cube[None].expand(n,-1,-1),z0],1),12)
    gen=t.Generator(device='cuda').manual_seed(887611)
    for rad in [.22,.13,.08,.05,.03]:
        q=z[:,:6].repeat(1,20,1)+rad*t.randn(1,120,7,device='cuda',generator=gen)
        z=best(x,t.cat([z,q],1).clamp(0,1),12)
    v=z[:,:4]
    for eps in [.025,.014,.008,.004]:
        # Joint clock search: a 1 ms change remains visible even when a smooth derivative vanishes.
        du=t.zeros(5,7,device='cuda');du[:,6]=T([0.,-2.,-1.,1.,2.])/23
        clocks=(v[:,:,None]+du).flatten(1,2).clamp(0,1)
        losses=rloss(residual(x,clocks)).view(n,4,5)
        v=b.gather(clocks,losses.argmin(2)+t.arange(4,device='cuda')*5)
        I=t.eye(7,device='cuda')[:6]*eps
        probe=t.cat([t.zeros(1,7,device='cuda'),I,-I],0)
        obs=residual(x,(v[:,:,None]+probe).flatten(1,2))/T([.0012,.045,.03])
        obs=obs.reshape(n,4,13,-1)
        J=(obs[:,:,1:7]-obs[:,:,7:])/(2.*eps)
        r=obs[:,:,0];A=J/(1.+.20*r[:,:,None].square())
        G=A@J.transpose(-1,-2)+t.eye(6,device='cuda')*6.
        step=t.linalg.solve_ex(G,A@r[...,None]).result.squeeze(-1).clamp(-.2,.2)
        step=t.cat([step,t.zeros_like(step[:,:,:1])],-1)
        trial=(v[:,:,None]-step[:,:,None]*T([0.,.35,.65,1.])[None,None,:,None]).flatten(1,2).clamp(0,1)
        loss=rloss(residual(x,trial)).view(n,4,4)
        v=b.gather(trial,loss.argmin(2)+t.arange(4,device='cuda')*4)
    center=best(x,t.cat([v,z0,z],1),4)
    offsets=t.eye(7,device='cuda')[:6]*T([.018,.028,.045,.065,.043,.10,0.])
    return t.cat([center,(center[:,:1]+t.cat([offsets,-offsets])[None]).clamp(0.,1.)],1)
def clock(z):
    v=real(z)
    total=v[:,:,6:7];rx=t.arange(7,device='cuda')
    tx=total-rx
    wide=(tx>=1)&(tx<=18)
    # Nominal integer probability includes rounding of continuous uniform endpoint bins.
    narrow=wide&(tx<=14)&(rx<=5)
    prob=narrow.float()*t.where((tx==1)|(tx==14),.5,1.)*t.where((rx==0)|(rx==5),.5,1.)
    prob=t.where(prob.sum(-1,keepdim=True)>0,prob,wide.float())
    assert wide.any(2).all()
    params=v[:,:,None,:].expand(-1,-1,7,-1).clone()
    params[:,:,:,6]=t.where(wide,tx,1.)
    params[:,:,:,7]=rx
    return params.flatten(1,2).contiguous(),prob/prob.sum(-1,keepdim=True),wide.float()/wide.sum(-1,keepdim=True)
def propagate(vis,plans,z):
    u,y,mask=[T(vis[k]) for k in ('commands','rx','valid')]
    scenario,pn,pw=clock(z)
    h,f=p.simulate(scenario,u,T(plans),sub=4)
    h=h.view(len(z),16,7,48,9);f=f.view(len(z),16,7,4,10,9)
    w=pw.argmax(-1)
    canon=h.gather(2,w[:,:,None,None,None].expand(-1,-1,1,48,9)).squeeze(2)
    delta=((h[...,:3]-canon[:,:,None,:,:3])*pw[:,:,:,None,None]).abs().max()
    assert float(delta)<1e-6,float(delta)
    cost=rloss((canon[...,:3]-y[:,None])*mask[:,None])
    hmean=(h*pn[:,:,:,None,None]).sum(2)
    fmean=(f*pn[:,:,:,None,None,None]).sum(2)
    broad=(f*pw[:,:,:,None,None,None]).sum(2)
    assert t.isfinite(hmean).all() and t.isfinite(fmean).all()
    return dict(estimate=z,past=hmean,roll=fmean,broad=broad,cost=cost)
def path(tag):return DIR/(tag+'.npz')
def stamp(tag):return [*src(),p.co.sha(b.bankfile(tag)),p.co.sha(p.folder(tag))]
def read(tag):
    f=path(tag);q=json.loads(f.with_suffix('.json').read_text())
    assert q['source']==stamp(tag) and q['sha']==p.co.sha(f)
    with np.load(f,allow_pickle=False)as g:return {k:g[k] for k in g.files}
@t.inference_mode()
def build(tag):
    target=path(tag)
    if target.with_suffix('.json').exists():read(tag);return
    now=time.monotonic()
    d=p.get(tag);old=b.read(tag);out=[]
    for i in range(0,len(d['rx']),512):
        vis={k:v[i:i+512] for k,v in b.visible(d).items()}
        z=identify(vis,old['estimate'][i:i+512])
        r=propagate(vis,d['plans'][i:i+512],z)
        out.append({k:v.cpu().numpy()for k,v in r.items()})
    value={k:np.concatenate([x[k] for x in out])for k in out[0]}
    p.co.save(target,**value)
    p.co.write(target.with_suffix('.json'),dict(source=stamp(tag),sha=p.co.sha(target)))
    print('REFINE',tag,len(value['roll']),round(time.monotonic()-now,3),round(float(value['cost'].min(1).mean()),6),flush=True)
if __name__=='__main__':
    b.setup()
    for tag in sys.argv[1:]:build(tag)
