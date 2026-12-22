"""Causally priced information in the first task command and a single actual evidence update."""
from common import *
import b2_plant as b,b2_data as data,b2_points as pts,b2_refresh as ref,b2_screen as screen
import b2_sample as sm,b2_model as bm,b2_cuda as gpu
from concurrent.futures import ThreadPoolExecutor
import torch as t
import sys,math
DIR=b.HOME/"online";DIR.mkdir(exist_ok=True)
BUDGET=[1,2,3,4,6,7,8,9]
def signature():return [*screen.source(),*ref.source(),sha(Path(__file__))]
def choose(delta,default):
    # Leading batch dimensions may include virtual observations. A failed late check cannot undo action one.
    legal=(delta[...,BUDGET]<=1.e-7).all(-1)
    best=delta[...,0].masked_fill(~legal,t.inf).argmin(-1)
    return t.where(legal.any(-1),best,default)
def val(d,w):
    return t.bmm(w[:,None],d.flatten(2)).view(len(d),d.size(2),-1)
def at(x,i):
    return x[t.arange(len(x),device=x.device),i]
def extract(d,indices):
    return d.gather(1,indices[...,None].expand(-1,-1,d.size(-1)))
def resample(w,gen):
    n,p=w.shape
    # One random shift per replicate, one common shift within a stratum grid.
    grid=(t.arange(p,device=w.device)[None]+t.rand((n,1),device=w.device,generator=gen))/p
    return t.searchsorted(w.cumsum(1).contiguous(),grid.contiguous()).clamp_max(p-1)
def transition(ctx,law,count,seed):
    z,m,x,lw,ll,ratio=sm.posterior(ctx,law,count,seed)
    return dict(z=z,m=m,x=x,lw=lw,ll=ll,ratio=ratio)

def move(ctx,law,state,gen,ticks,cycles=3):
    # Posterior at a fixed measurement cut. Historical actions stay fixed.
    z,m,x,lw,ll,ratio=[state[k] for k in ("z","m","x","lw","ll","ratio")]
    n,p,_=z.shape;device=z.device
    w=lw.exp()
    ids=resample(w,gen)
    parents=(ids[:,1:]!=ids[:,:-1]).sum(1)+1
    z,m,x,ll,ratio=extract(z,ids),m.gather(1,ids),extract(x,ids),ll.gather(1,ids),ratio.gather(1,ids)
    A,G=sm.bits(device)
    generation=[]
    for step in range(cycles):
        if step==0:
            r=t.rand((n,p,19),device=device,generator=gen)
            latent=(r[:,:,0],r[:,:,1],r[:,:,2],t.special.ndtri(r[:,:,3:].clamp(1e-7,1-1e-7)))
            candidate,new_mode,new_ratio=sm.sample(ctx["d"],ctx["z"],ctx["cov"],law,p,latent=latent)
            # Independence correction. Change between distinct activation patterns in one move.
            extra=new_ratio-ratio
        else:
            # Random walk symmetric in the original physical cause coordinates, conditional on fixed history.
            # Metropolis rejection (not clipping or coordinate reflection) preserves the correlated proposal.
            L=t.linalg.cholesky(ctx["cov"].double()+t.eye(16,device=device)*1.e-9).float()
            eta=t.randn(z.shape,device=device,generator=gen)
            proposal=z+(.31 if step%2==1 else .15)*t.bmm(eta,L.transpose(1,2))*A[m]
            bad=((proposal.abs()>1.)|((proposal.abs()<G)&(A[m]>0))).any(-1)
            candidate=t.where(bad[...,None],z,proposal)
            new_mode=m;new_ratio=ratio
            extra=t.zeros_like(ratio).masked_fill(bad,-t.inf)
        xx,h=gpu.advance(ctx["d"],candidate.contiguous(),ctx["c"],end=ticks,reference=ctx["reference"])
        fresh=sm.evidence(h,ctx["y"],ctx["sd"])
        accept=t.rand(ll.shape,device=device,generator=gen).log()<(fresh-ll+extra)
        z=t.where(accept[...,None],candidate,z)
        x=t.where(accept[...,None],xx,x)
        m=t.where(accept,new_mode,m)
        ll=t.where(accept,fresh,ll)
        ratio=t.where(accept,new_ratio,ratio)
        generation.append(accept.float().mean(1))
    # A local move changes the proposal density at the particle. This function never reuses its
    # importance ratio after a local change; a fresh log-ratio is required for a later independent MH.
    return dict(z=z,m=m,x=x,ll=ll,lw=t.full_like(lw,-math.log(p))),t.stack([parents.float(),*generation],1)

def ratio_location(ctx,law,z,m):
    A,G=sm.bits(z.device)
    stream=ctx["d"][:,-1]>.5
    x=bm.natural(z,G)
    lap=sm.laplace(ctx["z"],ctx["cov"],stream,A,G)
    lp=sm.prior_log(x,m,stream,A)
    fraction=.72 if law is not None else 0.
    q=[lp+math.log(.04),sm.density_lap(x,m,lap,A)+math.log(.96-fraction)]
    if law is not None:q.append(sm.density_net(x,m,law,A)+math.log(fraction))
    return lp-t.logsumexp(t.stack(q),0)

def branch(ctx,state):
    # Five distinct committed prefixes. Remaining actions do not affect any of the first four packets.
    z=state["z"];n,p,_=z.shape
    menu=screen.control_grid(ctx["step"])
    q=gpu.predict(ctx["d"],z,ctx["c"],state["x"],menu)[:,:,:,:11]
    delta=q-q[:,:,:1]
    h=[]
    for j in range(5):
        cmd=ctx['c'].clone()
        cmd[:,36:40]+=menu[:,5*j,:4]
        _,y=gpu.advance(ctx["d"],z,cmd,360,400,state["x"],ctx["c"])
        h.append(y)
    return delta,t.stack(h,2)

def lookahead(ctx,w,delta,obs,planned,gen,samples=16):
    # Price each first action using virtual, not realized, reports. The first decision is common.
    n,p=w.shape;dev=w.device
    grid=(t.arange(samples,device=dev)[None]+t.rand((n,1),device=dev,generator=gen))/samples
    ids=t.searchsorted(w.cumsum(1).contiguous(),grid.contiguous()).clamp_max(p-1)
    y=extract(obs.flatten(2),ids).view(n,samples,5,4,2)
    noise=t.randn((n,samples,1,4,2),device=dev,generator=gen)
    unit=w.new_tensor(b.QUANT)
    y=t.round((y+noise*ctx['sd'][:,None,None,None])/unit)*unit
    # Equal priors for competing future events are unnecessary here. Model the four actual sensor draws.
    var=ctx['sd'].square()+unit.square()/12
    vals=[]
    for j in range(5):
        a=obs[:,:,j]/var[:,None,None].sqrt()
        pred=y[:,:,j]/var[:,None,None].sqrt()
        d2=(a[:,None]-pred[:,:,None]).square().sum((-1,-2))
        weight=(w.clamp_min(1e-38).log()[:,None]-.5*d2).softmax(2)
        cond=t.bmm(weight,delta[:,:,j*5:j*5+5].flatten(2)).view(n,samples,5,11)
        selected=choose(cond,planned[:,j,None].expand(-1,samples))
        scores=cond.gather(2,selected[:,:,None,None].expand(-1,-1,1,11)).squeeze(2)
        vals.append(scores.mean(1))
    return t.stack(vals,1)
def reroll(ctx,law,state,delta,obs,first,planned,reports,gen,moving):
    n,p,_=state["z"].shape;ix=t.arange(n,device=first.device)
    y=obs[ix,:,first]
    # The oracle gives the observer only packets on the chosen branch.
    got=reports[ix,first]
    extra=sm.evidence(y,got,ctx["sd"])
    lw=sm.normalize(state["lw"]+extra)
    actual=delta.view(n,p,5,5,11)[ix,:,first]
    expected=val(actual,lw.exp())
    fixed=at(planned,first)
    pick=choose(expected,fixed)
    result=[first*5+pick]
    monitor=[1/lw.exp().square().sum(1)]
    if moving:
        env=dict(ctx)
        chosen=screen.control_grid(ctx["step"])[ix,5*first]
        env["c"]=ctx['c'].clone()
        env["c"][:,36:40]+=chosen[:,:4]
        env["y"]=t.cat([ctx["y"],got],1)
        posterior=dict(state,lw=lw,ll=state["ll"]+extra)
        posterior["ratio"]=ratio_location(ctx,law,state["z"],state["m"])
        update,diag=move(env,law,posterior,gen,400)
        # Recompute every branch with the real prefix using the new device estimate. Retain
        # the unchanged reference as a counterfactual for the burden comparison.
        xx,_=gpu.advance(ctx["d"],update["z"],ctx["c"])
        menu=screen.control_grid(ctx["step"])
        plans=t.cat([menu[:,:1],menu.view(n,5,5,24)[ix,first]],1)
        metrics=gpu.predict(ctx["d"],update["z"],ctx["c"],xx,plans)
        dv=metrics[:,:,1:,:11]-metrics[:,:,:1,:11]
        selected=choose(dv.mean(1),fixed)
        result.append(first*5+selected)
        monitor+=list(diag.unbind(1))
    return result,monitor

def policy(ctx,law,state,reports,seed,moving):
    dev=ctx["d"].device
    gen=t.Generator(device=dev).manual_seed(seed)
    w=state['lw'].exp();delta,obs=branch(ctx,state)
    expected=val(delta,w)
    fallback=t.zeros(len(w),device=dev,dtype=t.long)
    initial=choose(expected,fallback)
    steps=expected.view(len(w),5,5,11)
    planned=choose(steps,fallback[:,None].expand(-1,5))
    open_first=initial//5
    full=lookahead(ctx,w,delta,obs,planned,gen)
    # The proactive rule cannot choose an initial branch without an a-priori full fallback.
    feasible=(steps[...,BUDGET]<=1.e-7).all(-1).any(2)
    full[:,:,0].masked_fill_(~feasible,t.inf)
    active=choose(full,open_first)
    check(bool(feasible.gather(1,active[:,None]).all()),"infeasible first")
    result={'open':initial}
    monitor={'ess':1/w.square().sum(1)}
    for mode,act in (("late",open_first),("active",active)):
        # Pair random numbers for the two possible initial decisions.
        g=t.Generator(device=dev).manual_seed(seed+11)
        picks,diagnostics=reroll(ctx,law,state,delta,obs,act,planned,reports,g,moving)
        result[mode]=picks[0];monitor[mode+"_ess"]=diagnostics[0]
        if moving:
            result[mode+"_move"]=picks[1]
            monitor[mode+"_ancestors"]=diagnostics[1]
            monitor[mode+"_accept"]=t.stack(diagnostics[2:]).mean(0)
    check(bool((result['open']//5==result["late"]//5).all()),"changed prefix")
    return result,monitor

def receipts(tag,i):
    with np.load(ref.path(tag,i)) as f:
        np.testing.assert_array_equal(f["sig"],[*ref.source(),sha(data.data_path(tag,i)),sha(pts.path(tag,i))])
        return f["new"]
def name(tag,mode,s,count):return DIR/f"{tag}_{mode}_{s}_{count}.npz"
def load_chunk(tag,i):
    ctx=screen.views(tag,i)
    ctx["reference"]=ctx["c"]
    return ctx,gpu.tensor(receipts(tag,i))
@t.inference_mode()
def run(tag,mode,s,count):
    verify();bm.setup(s)
    check(mode in ("physical",*bm.MODES) and tag in b.SPLITS,"inputs")
    stamp=np.array([*signature(),str(s),str(count),*[sha(ref.path(tag,i)) for i in range(0,b.SPLITS[tag][1],32)]]
                   +([sha(bm.target(mode,s))] if mode!="physical" else []))
    path=name(tag,mode,s,count)
    if path.exists():
        with np.load(path) as f:np.testing.assert_array_equal(f["sig"],stamp)
        return
    model=bm.frozen(mode,s) if mode!="physical" else None
    tic=time.monotonic();rows={}
    for k,i in enumerate(range(0,b.SPLITS[tag][1],32)):
        ctx,extra=load_chunk(tag,i)
        law=model(*ctx['features']) if model is not None else None
        init=transition(ctx,law,count,11213+17*k+s)
        gen=t.Generator(device="cuda").manual_seed(427018+s+k)
        moved,diag=move(ctx,law,init,gen,360)
        for lab,state in (("is",init),("mh",moved)):
            actions,monitor=policy(ctx,law,state,extra,3390+s+k,lab=="mh")
            for key,value in {**actions,**monitor}.items():
                rows.setdefault(lab+"_"+key,[]).append(value.cpu().numpy())
        rows.setdefault("move_diag",[]).append(diag.cpu().numpy())
        if k%8==0:print(tag,mode,k,round(time.monotonic()-tic,1),flush=True)
    out={k:np.concatenate(v) for k,v in rows.items()}
    check(all(np.isfinite(v).all() for v in out.values()),"metrics")
    save(path,sig=stamp,**out)
    print("complete",tag,mode,s,count,round(time.monotonic()-tic,1),flush=True)
if __name__=="__main__":
    for model in sys.argv[4:]:run(sys.argv[1],model,int(sys.argv[2]),int(sys.argv[3]))
