"""P1P autonomous scoring. Never update or select a weight from any of these results."""
import sys,os,time,json,fcntl,subprocess as sp
from pathlib import Path
import numpy as np
import torch as t
from scipy.stats import t as student
import p1p_queue as q
import p1p_data as d
import p1p_fit as fit
from p1p_queue import D,tr,co
from p1k_data import SCALES,controls
import p1g_score as g
PRIMARY=('mix1','mix2','far','load1','load2')
PAIRS=('idle1','idle2')
ALL=(*q.PRIMARY,*q.CONTROL)
def signature():return [co.sha(__file__),co.sha(g.__file__),*q.signature()]
def read(f):return json.loads(f.read_text())
def archive(s):return D/'pred'/(tr.name(s)+'.npz')
def verify(s):
    f=archive(s)
    r=read(f.with_suffix('.json'))
    assert r['source']==signature() and r['weight']==tr.receipt(s)['sha'] and r['sha']==co.sha(f)
    return r
def movement(y):
    z=1000.*y[...,3].astype(float)
    return z[...,1:,:]-z[...,:1,:]
def interaction(effect):
    # [seeds,rows,3,10] -> [seeds,parents,2,3,10]. No seed pooling before norms.
    u=effect.reshape(len(effect),-1,2,2,3,10)
    delta=u[:,:,:,1]-u[:,:,:,0]
    return dict(short=delta[:,:,0],long=delta[:,:,1],contrast=delta[:,:,0]-delta[:,:,1])
def norms(a):return np.sqrt(np.mean(a**2,(-1,-2)))
def score(y,preds,paired):
    traces=[g.metric(y,p.astype(float))for p in preds]
    a=np.stack([z['primary']for z in traces])
    z={k:np.mean([r[k]for r in traces],(0,1)).tolist()for k in traces[0]}
    raw=a.mean(0).reshape(-1,4 if paired else 1).mean(1)
    z.update(seed=a.mean(1).tolist(),tail5=float(np.sort(raw)[-int(np.ceil(.05*len(raw))):].mean()))
    arrays={'primary':raw}
    if paired:
        target=interaction(movement(y[None]))
        changes=interaction(movement(np.stack(preds)))
        for name,truth in target.items():
            loss=norms(changes[name]-truth)
            arrays[name]=loss.mean(0)
            z[name]=dict(error=float(loss.mean()),estimate=float(norms(changes[name]).mean()),
                         target=float(norms(truth).mean()),seeds=loss.mean(1).tolist())
    return z,arrays
def compare(alt,port):
    x=alt-port;n=len(x)
    assert n in (1024,2048)
    se=x.std(ddof=1)/np.sqrt(n)
    return dict(gain=float(x.mean()),lower=float(x.mean()-student.ppf(1-.025/21,n-1)*se),
          upper=float(x.mean()+student.ppf(1-.025/21,n-1)*se),worse=int((x<-1.e-6).sum()),
          better=int((x>1.e-6).sum()),worst=int(x.argmin()),worst_loss=float(-x.min()),n=n)
def physics(tag):
    fits=[fit.load(k,tag)for k in ('base','bend')]
    a,c,*_=controls(*[{k:r[k]for k in ('physical','wide','cost','theta')}for r in fits])
    return a,c
def group(spec):
    return spec[0] if spec[1:4]==(1,'rich',24)else tr.name(spec)
def lane_ready(s):return tr.dest(s).with_suffix('.json').exists()
@t.inference_mode()
def compute(s,box):
    f=archive(s)
    if f.with_suffix('.json').exists():verify(s);return
    model=tr.load(s)
    pred={};small={}
    for tag in d.TEST:
        x,c,u=box[tag]
        y=t.cat([model(*b)for b in zip(x.split(128),c.split(128),u.split(128))])
        assert t.isfinite(y).all()and y.shape==(len(x),4,10,6)
        t.testing.assert_close(y[:,1,:2],y[:,3,:2],atol=.0001,rtol=.0001)
        pred[tag]=y.cpu().numpy()*SCALES
        truth=d.read(tag,['truth'])['truth'].astype(float)
        val,_=score(truth,[pred[tag]],tag in PAIRS)
        small[tag]={k:val[k]for k in ('primary','tail5','q_mrad','shaft_Nm','current_A','changed_best',
                           *(['short','long','contrast']if tag in PAIRS else []))}
    # Check that the prospective tail and the other actions cannot affect a prediction.
    x,c,u=[a[:64]for a in box['mix1']]
    alt=u.clone();alt[:,:,7:]=-alt[:,:,7:]
    y=model(x,c,u)
    order=[3,0,2,1]
    t.testing.assert_close(y[:,order],model(x,c,u[:,order]),atol=.00015,rtol=.00015)
    t.testing.assert_close(y[:,:,:7],model(x,c,alt)[:,:,:7],atol=.00015,rtol=.00015)
    co.save(f,**pred)
    co.write(f.with_suffix('.json'),dict(small=small,source=signature(),sha=co.sha(f),weight=tr.receipt(s)['sha']))
    print('SCORED',tr.name(s),flush=True)
def parent_arrays(tag,y):
    paired=tag in PAIRS
    baseline,ctx=physics(tag)
    with np.load(tr.pack.file(tag))as x:
        np.testing.assert_array_equal(x['context'],ctx)
        np.testing.assert_array_equal(x['plan'][...,1:],baseline['best']/SCALES)
    stats={};rows={}
    for mode in (*baseline,*ALL):
        if mode in baseline:pred=[baseline[mode]]
        else:
            pred=[]
            for s in q.jobs():
                if group(s)!=mode:continue
                with np.load(archive(s))as w:pred.append(w[tag])
            assert len(pred)==(3 if mode in q.PRIMARY else 1)
        table,values=score(y,pred,paired)
        stats[mode]=table
        for key,x in values.items():rows[mode+'_'+key]=x
    if paired:
        for k,x in interaction(movement(y[None])).items():rows['zero_'+k]=norms(x)[0]
    return stats,rows
def final():
    signed=read(D/'state'/'trained.json')
    assert signed['signature']==q.signature()
    scale={}
    for s in q.jobs():
        key=tr.name(s);r=tr.receipt(s);f=verify(s)
        assert signed['models'][key]==r['sha']
        scale[key]=dict(params=r['params'],steps=r['steps'],seen=r['seen'],peak=r['peak'],curve=r['curve'],
           weight=r['sha'],forecast=f['sha'],spec=list(s),summary=f['small'])
    roots={};tested=passed=0
    for tag in d.TEST:
        data=d.read(tag,['truth','group','paired'])
        assert data['paired'].all() if tag in PAIRS else not data['paired'].any()
        y=data['truth'].astype(float)
        stats,raw=parent_arrays(tag,y)
        compares={}
        if tag in PRIMARY or tag in PAIRS:
            k='long'if tag in PAIRS else 'primary'
            names=('best','gru','zero')if tag in PAIRS else ('best','soft','gru')
            for mode in names:
                row=compare(raw[mode+'_'+k],raw['port_'+k])
                compares[mode]=row;tested+=1;passed+=int(row['lower']>0)
        n=len(set(data['group']))
        assert all(len(v)==n for v in raw.values())
        f=D/'scores'/(tag+'.npz')
        co.save(f,**raw)
        roots[tag]=dict(seed=d.TAGS[tag][0],n=n,metrics=stats,comparison=compares,archive=co.sha(f))
    guard=roots['exact']['metrics']
    out=dict(scope='synthetic P1P development only',hardware=False,sealed=False,source=signature(),
        n=sum(x['n']for x in roots.values()),roots=roots,tested=tested,passed=passed,
        protected=guard['port']['primary']<=1.05*guard['best']['primary'])
    assert (tested,out['n'],len(scale))==(21,18432,28)
    co.write(D/'reports'/'main.json',out)
    co.write(D/'reports'/'runs.json',dict(source=signature(),models=scale))
    co.write(D/'state'/'scored.json',dict(source=signature(),results={k:co.sha(D/'reports'/(k+'.json'))for k in ('main','runs')}))
    print('FINAL',passed,'of',tested,out['protected'],flush=True)
def wait_for_queue():
    if (D/'state'/'trained.json').exists():return
    if sp.run(['tmux','has-session','-t','as-p1ptrain'],capture_output=True).returncode:
        raise RuntimeError('training ended without signature')
def main(follow):
    co.verify();tr.setup(4711)
    with (D/'state'/'score.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        left=q.jobs()
        box=None
        while left:
            ready=[s for s in left if lane_ready(s)]
            if not ready:
                if not follow or (D/'state'/'trained.json').exists():raise RuntimeError(left)
                wait_for_queue();time.sleep(8);continue
            if box is None:box={k:tr.tensors([k])[:3]for k in d.TEST}
            for s in ready:compute(s,box);left.remove(s)
        while follow and not (D/'state'/'trained.json').exists():wait_for_queue();time.sleep(3)
        final()
if __name__=='__main__':main('follow'in sys.argv)
