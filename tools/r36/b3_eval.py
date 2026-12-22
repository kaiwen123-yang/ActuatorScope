"""Conditioned supervised diagnostics on the two seen development panels.
Control comparisons are on independently re-executed policies and reported separately."""
from common import *
import b3_field as m,b3_basis as basis,b2_plant as b,b2_data as data,b2_fork as f
import b3_geometry as g,b2_valuebase as v
import sys,torch as t
def add(tag):
    def part(i):
        d,true,ref,sd,eps,step,_=f.inputs(tag,i)
        with np.load(g.path(tag,i))as gd,np.load(f.path(tag,i))as fn,np.load(basis.path(tag,i))as q:
            np.testing.assert_array_equal(gd["sig"],g.sig(tag,i))
            np.testing.assert_array_equal(q["sig"],basis.stamp(tag,i))
            return (true[:,[2,13]],fn["estimate"][:,:,[2,13]],gd["fit_dim"],q["profile"],q["direct"],q["effect"][:,:,60])
    rows=[part(i)for i in range(0,b.SPLITS[tag][1],32)]
    return [t.as_tensor(np.concatenate(values),dtype=t.float32,device="cuda") for values in zip(*rows)]
def reduce(x,mask):
    return (x*mask).sum()/mask.float().sum().clamp_min(1)
def pos(z):
    return (1.+.5*z[...,0])*(1.+.32*z[...,1])
def record(y,est,real,rank,h,forecast,truth):
    labels,observed_rank,_,actual=truth
    mask=(observed_rank==2)&(rank==0)
    diff=forecast-actual
    l1=abs(diff[...,1:,:])*diff.new_tensor(v.UNIT)
    err=abs(y-pos(real)[:,None])
    return dict(endpoint_mae=err.mean().item(),mae_by_tick=err.mean(0).tolist(),mae_last_cond=err[:,-1].reshape(-1,6).mean(0).tolist(),
           concealed=int(mask.sum()),concealed_mae=reduce(err,mask).item(),late_concealed=reduce(err[:,-1],mask[:,-1]).item(),
           initial_mae=abs(est[...,0]-real[:,None,0]).mean().item(),rate_mae=abs(est[...,1]-real[:,None,1]).mean().item(),
           effect_mae=l1.mean((0,1,2)).tolist(),effect_by_tick=l1[...,0].mean((0,2)).tolist(),
           concealed_effect_mae=reduce(l1[...,0].mean(2),mask).item(),effect90=float(t.quantile(l1[...,0],.9)))
def classification(rr,rank,truth):
    actual=truth[1].long()
    hard=rr.argmax(2)
    probability=rr[...,2]
    mask=(actual==2)&(rank==0)
    def confusion(pred,real):
        return t.bincount((real*3+pred).flatten(),minlength=9).reshape(3,3).cpu().tolist()
    return dict(accuracy=(hard==actual).float().mean().item(),brier=((probability-(actual==2).float())**2).mean().item(),
           late_brier=((probability[:,-1]-(actual[:,-1]==2).float())**2).mean().item(),
           late_confusion=confusion(hard[:,-1],actual[:,-1]),confusion=confusion(hard,actual),
           late_recovered=int(((hard[:,-1]==2)&mask[:,-1]).sum()),
           late_errors=int(((hard[:,-1]==2)&(actual[:,-1]!=2)).sum()))
def posterior(p,shape,real,rank,truth,rr=None,loss=None):
    n=len(p)
    labels,observed,values,actual=truth
    grid=p.new_tensor(basis.GRID)
    scale=grid.new_tensor([1./6.,.39])[None].expand(60,2).clone()
    scale[24:36,1]=0.
    # For an ensemble, pass the exact joint first moments if available.
    if isinstance(shape,tuple):
        eta,cross=shape
        z=grid+eta*scale/6.
        endpoint=pos(z)+(.5*.32)*scale[:,0]*scale[:,1]*(cross-eta[...,0]*eta[...,1])/36.
    else:
        eta=shape;z=grid+eta*scale/6.;endpoint=pos(z)
    mean=(p[...,None]*z).sum(2)
    y=(p*endpoint).sum(2)
    pred=t.empty_like(actual)
    for i in range(0,n,512):
        sl=slice(i,i+512)
        pred[sl]=(p[sl].unsqueeze(2)@values[sl].float().flatten(3)).reshape(-1,12,5,9)
    report_=record(y,mean,real,rank,None,pred,truth)
    nll=m.terms(p,eta,labels) if loss is None else loss
    still=p[:,:,24:36].sum(2)
    brier=((still-(1-labels[:,None,3]))**2).mean()
    report_.update(nll=nll.mean().item(),nll_time=nll.mean(0).tolist(),stationary_brier=float(brier),
                   nll_case_last=nll[:,-1].reshape(-1,6).mean(0).tolist(),
                   effective=(1./p.square().sum(2)).mean(0).tolist())
    if rr is not None:report_["classification"]=classification(rr,rank,truth)
    return report_
def physical(full,aux):
    real,fit,rank,cost,direct,point=aux
    prior=m.raw_prior(full[3])[:,None].expand_as(cost)
    truth=full[4:]
    rows={"point":record(pos(fit),fit,real,rank,None,point,truth)}
    rows["point"]["classification"]=classification(t.nn.functional.one_hot(rank.long(),3).float(),rank,truth)
    for key,q in (("prior",0.*cost),("direct",direct),("profile",cost),("tempered",cost/4.)):
        p=(prior.log()-.5*q).softmax(-1)
        rows[key]=posterior(p,t.zeros((*p.shape,2),device=p.device),real,rank,truth)
    return rows
@t.inference_mode()
def evaluate(full,aux,name):
    inputs=full[:4];truth=full[4:]
    real,fit,rank,*_=aux
    output={};rows=[];normalizers=[]
    for s in data.SEEDS:
        model=m.ready(name,s)
        m.test(model,m.base.take(full,slice(0,24)))
        parts=[]
        for i in range(0,len(real),128):
            block=m.base.take(inputs,slice(i,i+128))
            parts.append(model(*block))
        p,tilt,logits=[t.cat(y,0)for y in zip(*parts)]
        rr=logits.softmax(-1)
        check(bool(t.isfinite(p).all()),"posterior")
        nll=m.terms(p,tilt,truth[0])
        output[str(s)]=posterior(p,tilt,real,rank,truth,rr,nll)
        rows.append((p,p[...,None]*tilt,p*tilt[...,0]*tilt[...,1],rr))
        normalizers.append(-nll)
    # Use the exact within-cell mixture for density scoring and both first and cross moments.
    prob,u,c,rr=[t.stack(a,0).mean(0)for a in zip(*rows)]
    eta=u/prob[...,None].clamp_min(1.e-12);cross=c/prob.clamp_min(1.e-12)
    nll=math.log(len(rows))-t.logsumexp(t.stack(normalizers,0),0)
    output["ensemble"]=posterior(prob,(eta,cross),real,rank,truth,rr,nll)
    return output
import math
def show(tag,key,x):
    z=x.get("classification",{})
    print(tag,key,round(x["endpoint_mae"],6),round(x["effect_mae"][0],6),round(x.get("nll",0),5),
          z.get("late_recovered"),z.get("late_errors"),round(z.get("late_brier",0),5),flush=True)
@t.inference_mode()
def run(tag,names):
    verify();m.base.old.setup(4101,.14)
    check(tag in ("dev","cal"),"seen panels only")
    full=m.dataset(tag)
    extra=add(tag)
    root,n=b.SPLITS[tag]
    physics=physical(full,extra)
    for k,x in physics.items():show(tag,k,x)
    report("b3_field_"+tag+"_physical",root=root,parents=n,results=physics,code=[*m.source(),sha(Path(__file__))])
    for name in names:
        while not all(m.path(name,s).exists()for s in data.SEEDS):
            status=RUN/"state"/"b3_field_fit.rc"
            check(not status.exists(),"training exited before weights")
            time.sleep(7)
        rows=evaluate(full,extra,name)
        show(tag,name,rows["ensemble"])
        report("b3_field_"+tag+"_"+name,root=root,parents=n,results=rows,
             hashes=[sha(m.path(name,s)) for s in data.SEEDS],code=[*m.source(),sha(Path(__file__))])
if __name__=="__main__":run(sys.argv[1],sys.argv[2:] or m.MODES)
