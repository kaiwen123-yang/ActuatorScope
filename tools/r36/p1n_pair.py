"""Additional P1N/O diagnostics after observing streaming drift. No updates or model selection."""
import numpy as np, torch as t,json,fcntl
import p1n as n
from p1n import p,m,co,batch,tr,D
from p1k_data import SCALES
from p1o_score import score
SEED=395201
def teacher():
    # Common exogenous noise, parameters, rest interval, final re-start, four prospective commands.
    # The sign of the old preload and rest length are crossed, not demographic subgroups.
    m.TAGS['pair']=(SEED,512,7)
    z,u,v,eps,*_=m.sample('pair')
    shift=np.sign(u[:,-1:])
    out=[]
    for duration in (5,17):
        for direction in (-1,1):
            x=u.copy()
            x[:,20:43]=0
            end=43-duration
            x[:,end-6:end]=direction*.088*shift
            x[:,43:]=np.linspace(.2,1.,5)*u[:,-1:]
            h,y=m.simulate(z,x,v)
            packets=np.rint((h[:,:,:3]+eps)/p.UNIT)*p.UNIT
            view=dict(commands=x.astype('f'),rx=packets.astype('f'),valid=np.ones_like(packets,'f'))
            out.append((view,y))
    for i in (0,2):
        a,b=[q[0]['commands']for q in out[i:i+2]]
        np.testing.assert_array_equal(a[:,-(10 if not i else 22):],b[:,-(10 if not i else 22):])
    return out,v.astype('f')
def interaction(pred):
    # shape: seeds x duration(2) x direction(2) x N x action x ticks x channels
    y=pred[...,3]
    act=1000*(y[...,1:,:]-y[...,:1,:])
    sign=act[:,:,1]-act[:,:,0]
    return dict(short=sign[:,0],long=sign[:,1],joint=sign[:,0]-sign[:,1])
def magnitude(x):return float(np.sqrt((x*x).mean((-2,-1))).mean())
def spec(k):return [batch.job(k,s=s)for s in tr.SEEDS]
@t.inference_mode()
def evaluate(models,x,c,plan):
    out={}
    for k,learners in models.items():
        y=t.stack([model(x,c,plan)for model in learners])
        assert t.isfinite(y).all()
        t.testing.assert_close(y[:,:,1,:2],y[:,:,3,:2],atol=.00005,rtol=.00005)
        out[k]=y.cpu().numpy()*SCALES
    return out
@t.inference_mode()
def main():
    co.verify();tr.setup(4611)
    modes=('joint','nomemory','untied','gru','attention','cold','rawgru','rawattn')
    assert (D/'state'/'stage0.json').exists()
    models={k:[tr.load(s)for s in spec(k)]for k in modes}
    # Freeze the initial physics and advance it using only issued commands.
    d=m.read('stream',['commands','rx','valid','plans'])
    v=d.pop('plans')
    libs={k:n.library(k)for k in ('base','bend')}
    family,z,ctx,_,_=n.calibrate({k:a[:,:48]for k,a in d.items()},v)
    base=n.Reference(family,z,libs)
    base.run(d['commands'][:,None],True)
    fitted=base.run(v)
    x=n.feed(d).cuda();c=t.from_numpy(ctx).cuda();query=n.future(v,fitted).cuda()
    pred=evaluate(models,x[:,-48:],c,query)
    pred.update({k+'_full':a for k,a in evaluate({k:models[k]for k in ('joint','cold','gru','rawgru')},x,c,query).items()})
    truth=m.read('stream',['truth'])['truth'][...,:6].astype(float)
    stream={k:score(truth,a)[0]for k,a in pred.items()}
    print('stream',[(k,round(r['primary'],4))for k,r in stream.items()],flush=True)
    cases,plans=teacher()
    preds=[];labels=[]
    for view,y in cases:
        family,z,ctx,base,_=n.calibrate(view,plans)
        row=evaluate(models,n.feed(view).cuda(),t.from_numpy(ctx).cuda(),n.future(plans,base).cuda())
        row['physical']=base[None]
        labels.append(y[...,:6])
        preds.append(row)
    label=interaction(np.stack(labels).reshape(1,2,2,512,4,10,6))
    compare={}
    for name in preds[0]:
        f=np.stack([q[name]for q in preds],1).reshape(-1,2,2,512,4,10,6)
        effect=interaction(f)
        compare[name]={k:dict(error=magnitude(a-label[k]),predicted=magnitude(a))for k,a in effect.items()}
    null={k:magnitude(a)for k,a in label.items()}
    out=dict(code=co.sha(__file__),stream_code=co.sha(n.__file__),score_code=co.sha(score.__code__.co_filename),
        weights={k:[batch.receipt(s)['sha']for s in spec(k)]for k in modes},
        hardware=False,sealed=False,scope='secondary diagnostics only',stream_n=len(x),stream=stream,
        pair_n=512,seed=SEED,pair=compare,ignore_preload=null)
    print('pair',null,compare['joint'],compare['gru'],flush=True)
    co.write(D/'reports'/'interaction.json',out)
if __name__=='__main__':
    with (D/'state'/'pair.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
