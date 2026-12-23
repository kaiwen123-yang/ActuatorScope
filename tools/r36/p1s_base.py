"""P1S locked reference forecasts plus an optional P1R transfer audit. No network gets labels."""
import sys,fcntl,json
import numpy as np
import torch as t
import p1r_score as r
import p1r_actions as C
import p1s_ident as A
from p1s_data import co,D,TEST,SCALE
def physical(tag):
    src,b,u,rx,h=A.views(tag)
    w=A.legacy.posterior(A.legacy.evidence(rx,h))[:,A.OFFSETS]
    worlds=b['plan'].transpose(0,2,1,3,4,5)
    choice=w.argmax(-1)
    best=np.take_along_axis(worlds,choice[:,:,None,None,None,None],axis=2)[:,:,0]
    return dict(fixed=worlds[:,:,0],soft=(worlds*w[:,:,:,None,None,None]).sum(2),map=best)
def transfer_inputs(tag):
    src,b,u,rx,h=A.views(tag)
    x,o,w=A.legacy.log_tape(u,rx,h,b['j'],A.legacy.evidence(rx,h))
    f=A.legacy.features(src['plans'],b['plan'].transpose(0,2,3,4,1,5),w[:,A.OFFSETS,None,None],b['j'])
    return b['context'],x,o,f
def code():return [co.sha(__file__),*A.sign()]
@t.inference_mode()
def run():
    co.verify();r.tr.setup(4811)
    t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    groups=('joint','gru')
    models={k:[r.tr.load(r.q.spec(k,seed))for seed in r.tr.SEEDS]for k in groups}
    digests={k:[r.tr.receipt(r.q.spec(k,j))['sha']for j in r.tr.SEEDS]for k in groups}
    out={}
    for tag in TEST:
        x=[t.from_numpy(np.ascontiguousarray(v)).cuda()for v in transfer_inputs(tag)]
        preds={}
        for k,systems in models.items():
            rows=[]
            for m in systems:
                samples=[]
                for c,u,a,f in zip(*(v.split(256)for v in x)):
                    _,_,anchors=m.scan(m.initial(c),u,a,A.OFFSETS)
                    states=tuple(t.stack(v,1).flatten(0,1)for v in zip(*anchors))
                    pred=m.forecast(states,f.flatten(0,1)).reshape(len(u),3,8,10,6)
                    assert t.isfinite(pred).all()
                    t.testing.assert_close(pred[:,:,1,:2],pred[:,:,3,:2],rtol=.0001,atol=.0001)
                    samples.append(pred.cpu().numpy()*SCALE)
                rows.append(np.concatenate(samples))
            preds[k]=np.stack(rows)
        f=D/'pred'/('previous_'+tag+'.npz')
        co.save(f,**preds)
        truth=A.d.read(tag,['truth'])['truth'].astype(float)
        metrics={}
        for k,values in preds.items():
            by=[C.metrics(truth[:,:,:4],z[:,:,:4])for z in values]
            metrics[k]={n:np.mean([v[n]for v in by],(0,1)).tolist()for n in ('main','changed','interaction','absolute','current','shaft')}
        out[tag]=dict(metrics=metrics,sha=co.sha(f))
        print('FROZEN REFERENCE',tag,flush=True)
    co.write(D/'reports'/'prior_weights.json',dict(code=code(),P1R=digests,rows=out,scope='frozen P1R synthesis only'))
if __name__=='__main__':
    with (D/'state'/'legacy.lock').open('a') as g:
        fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
