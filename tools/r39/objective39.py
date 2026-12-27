"""Supervision on paired command, mechanism and feedback branches. CPU truth stays outside Joint."""
from base39 import *
import torch as t
from torch.nn import functional as F
import teacher39 as teach
import joint39 as model
import laws37 as laws
from latent_train38 import norm
from core38 import SPEC

FIELDS=("loss","state_ce","state_robust","moment","driver","q10_mrad","shaft10_Nm","q50_mrad",
        "shaft50_Nm","ext_MAE_Nm","q_dev_mrad","shaft_dev_Nm","charge","double","brier","unsafe","gain_mae_mrad")
BATCH=512
NODIFF=("nodiff","never")


def one(tag,stop=None):
    old=teach.u.data(tag)
    gold=teach.u.data(tag,True)
    new=teach.branch(tag)
    values=[{k:r[:stop]for k,r in group.items()}for group in (old,gold,new)]
    v,g,e=values
    cmd=np.concatenate((v["cmd"],e["command"]),1)
    packet=np.concatenate((v["packet"],e["packet"]),1)
    feat=model.prev.base.features(dict(v,cmd=cmd,packet=packet))
    assert np.array_equal(feat[:,:-8],model.prev.base.features(v))
    items=(feat,cmd,packet,v["open"],g["gold"],g["action"],g["long"],g["target"],g["classes"],g["program"],
           v["ref"],e["a"],e["initial"],e["b"],e["follow"])
    return tuple(t.from_numpy(np.ascontiguousarray(x, x.dtype if j in (0,8) else 'f')).cuda()
                for j,x in enumerate(items))


def cross(d):
    # First 4 rows of each complete parent are standard and variable drives x paired histories.
    r=d.unflatten(0,(-1,2,2))
    return norm(r[:,:,1]-r[:,:,0]).mean()+norm(r[:,1]-r[:,0]).mean()


def rms(x):
    return x.square().mean(-1).sqrt().mean()


def given(net,state,last,observed,commands,label,ref):
    p,z,h=state
    point=(p[...,None]*z).sum(1,keepdim=True)
    _,y=net.given(t.ones_like(p[:,:1]),point,h,last,observed,commands)
    y=y[:,:,0]
    err=(y-label)/net.step_scale
    act=err[:,1:]-err[:,:1]
    def score(a):
        q,s,i=a[...,3],a[...,4],a[...,5]
        if net.variant!="origin":
            q=q-ref[:,None,:q.shape[-1]]
        magnitude=lambda v:(v.square().mean(-1)+1.e-10).sqrt()
        return t.stack((magnitude(q)/.005,i.abs().amax(-1)/.15,magnitude(i)/.10,
                      s.abs().amax(-1)/.15,magnitude(s)/.09),-1)
    penalty=score(y)-score(label)
    objective=norm(err).mean()+.65*norm(act).mean()+.34*norm(penalty[:,1:]-penalty[:,:1]).mean()
    if net.variant not in NODIFF:
        objective=objective+.19*cross(act)
    with t.no_grad():
        stats=(1000.*rms(y[...,3]-label[...,3]),rms(y[...,4]-label[...,4]))
    return objective,stats


def teacher(y):
    return t.cat([t.zeros_like(y[...,:1]),y],-1)


def control(net,state,last,packet,ref,plans,y,coeff):
    path=net.roll(state,last,packet,ref,plans,coeff)
    if net.variant=="separate":
        path=path.detach()
    delta,logits,effects=net.assess(state,path,ref,plans)
    truth=teacher(y)
    target=model.changes(model.metrics(truth,ref))
    d=delta-target
    if net.variant=="origin":
        q=model.changes(model.metrics(path[:,:,0],ref,True))-model.changes(model.metrics(truth,ref,True))
        d=t.cat([q[:,:,:1],d[:,:,1:]],-1)
    rel=d[:,1:]/net.effect_unit
    err=(path[:,:,0,:,1:]-y)/net.tau_scale
    action=err[:,1:]-err[:,:1]
    double=cross(action)+.35*cross(rel)
    charge=norm(rel).mean()
    outcome=(target[:,1:,1:]>model.EPS)
    actual=outcome.any(-1,keepdim=True)
    lab=t.cat([actual,outcome],-1).float()
    classification=F.binary_cross_entropy_with_logits(logits[:,1:],lab,reduction="none")
    hazard=classification[...,0].mean()+.5*classification[...,1:].mean()
    loss=.65*norm(err).mean()+.55*norm(action).mean()+.38*charge+.32*hazard
    if net.variant not in NODIFF:
        loss=loss+.15*double
    with t.no_grad():
        stats=t.stack([1.e3*rms(path[:,:,0,:,4]-y[...,3]),rms(path[:,:,0,:,5]-y[...,4]),
                    charge,double,(logits[:,1:,0].sigmoid()-lab[...,0]).square().mean(),
                    lab[...,0].mean(),(delta[:,1:,0]-target[:,1:,0]).abs().mean()])
    return loss,stats


def objective(net,batch,coeff):
    x,u,y,short,qshort,long,qlong,truth,roles,drive,goal,first,ya,second,yb=batch
    p,z,h,logits,obs=net.posterior(x,u,y,True)
    n=truth.shape[1]
    assert z.shape[1]==n+2 and (n+2)*4+48==y.size(1)
    def before(a):
        return a[:,:n]
    def cut(j):
        return p[:,j],z[:,j],h[:,j]
    mean=lambda v:.35*v.mean()+.65*v[:,-1].mean()
    chosen=before(z)[...,:24].gather(2,roles.long()[...,None,None].expand(-1,-1,1,24)).squeeze(2)
    ce=mean(-before(logits).log_softmax(-1).gather(-1,roles.long()[...,None]).squeeze(-1))
    local=mean(norm((chosen-truth)/net.units).mean(-1))
    ext=(before(z)[...,23]*before(p)).sum(2)-truth[...,23]
    moment=mean((ext/.04).square())
    activity=mean(F.binary_cross_entropy_with_logits(before(obs),drive[...,6],reduction="none"))
    gain=mean(norm((before(z)[:,:,0,24:30]-drive[...,:6])/net.device_units[:6]).mean(-1))
    identification=ce+4.*local+.45*moment+.55*activity+1.25*gain
    a,aa=given(net,cut(n-1),u[:,-9],y[:,-9],short,qshort,goal)
    b,bb=given(net,cut(n-1),u[:,-9],y[:,-9],long,qlong,goal)
    c,cc=control(net,cut(n-1),u[:,-9],y[:,-9],goal[:,:20],first,ya,coeff)
    d,dd=control(net,cut(n+1),u[:,-1],y[:,-1],goal[:,8:20],second,yb,coeff)
    loss=identification+a+b+.85*(c+d)
    with t.no_grad():
        signals=t.stack([loss,ce,local,moment,gain,*aa,*bb,ext[:,-1].abs().mean(),*((cc+dd)*.5).unbind()])
    return loss,signals


def config():
    return laws.config((laws.CONTINUE,)*7,"cuda")
