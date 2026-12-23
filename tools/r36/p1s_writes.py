"""Causal ablations of individual write paths with the same weights and visible inputs.
Block each route only at observation time. Keep the event embedding, measured values, and simulated drive.
"""
import sys,os,fcntl,time,subprocess as sp
import numpy as np,torch as t
import p1s_score as s
from p1s_score import co,q,pred,C,d,tr,D,read,TEST
from p1s_data import SCALE
NAMES=('all','no_inertia','no_friction','no_gear','no_flex','frozen')
COLUMNS=((),(0,),(1,),(2,3),(4,5),(0,1,2,3,4,5))
def signature():return [co.sha(__file__),*s.sign()]
@t.inference_mode()
def simulate(m,inputs):
    c,x,o,f=inputs
    n=len(c);k=len(NAMES)
    tile=lambda a:a.repeat(k,*([1]*(a.ndim-1)))
    u=tile(x);ev=tile(o)
    state=m.initial(tile(c))
    drive=m.drive(u)
    # Keep all input features to other paths; only the scalar physical permission is suppressed.
    encoded=m.signal(ev)
    limited=ev.clone().reshape(k,n,112,-1)
    for i,channels in enumerate(COLUMNS):
        for col in channels:limited[i,:,:,12+col*4]=0.
    limited=limited.reshape(-1,112,44)
    anchors=[];movement=[];support=[]
    for i in range(112):
        state,y,z=m.advance(state,u[:,i],drive[:,i])
        old=state
        state=m.observe(state,u[:,i],y,limited[:,i],encoded[:,i])
        change=(state[0]-old[0]).reshape(k,n,4,-1)
        motion=change.square().mean(-1).sqrt()
        movement.append(motion[0])
        support.append(state[3].reshape(k,n,3)[0].sigmoid())
        if i in (0,55,111):
            for j in range(4):
                assert not motion[j+1,:,j].any()
            assert not motion[-1].any()
        if i+1 in tr.A.OFFSETS:anchors.append(state)
    stacked=tuple(t.stack(v,1).flatten(0,1)for v in zip(*anchors))
    y,r=m.forecast(stacked,tile(f).flatten(0,1))
    return dict(y=y.reshape(k,n,3,8,10,6).cpu().numpy()*SCALE,
        r=r.reshape(k,n,3,8,12).cpu().numpy(),step=t.stack(movement,1).cpu().numpy(),
        confidence=t.stack(support,1).cpu().numpy())
def trace(x):
    return dict(early=x[:,:32].mean((0,1)).tolist(),middle=x[:,32:64].mean((0,1)).tolist(),
       late=x[:,64:].mean((0,1)).tolist(),last=x[:,-1].mean(0).tolist())
def result(spec,m,tag):
    f=D/'intervention'/(tr.key(spec)+'_'+tag+'.npz')
    signal=[*signature(),co.sha(pred.signed(spec)),co.sha(pred.path(spec,tag))]
    if f.with_suffix('.json').exists():
        a=read(f.with_suffix('.json'))
        assert a['source']==signal and a['sha']==co.sha(f)
        return a
    inp=tr.A.load(tag,False)
    parts=[]
    for i in range(0,len(inp[0]),128):
        study=simulate(m,tuple(t.from_numpy(v[i:i+128]).cuda()for v in inp))
        parts.append(study)
    output={key:np.concatenate([r[key]for r in parts],axis=1 if key in ('y','r')else 0)for key in parts[0]}
    base=pred.forecast(spec,tag)
    max_gap=float(abs(output['y'][0]-base['y']).max())
    risk_gap=float(abs(output['r'][0]-base['risk']).max())
    np.testing.assert_allclose(output['y'][0],base['y'],atol=8e-5,rtol=8e-5)
    np.testing.assert_allclose(output['r'][0],base['risk'],atol=.001,rtol=2.e-4)
    y=d.read(tag,['truth','plans'])
    lock=read(pred.calibrator(spec))['locks']['8']
    stats={};raw={}
    z=C.signal(y['truth'][:,2])
    for j,name in enumerate(NAMES):
        future=output['y'][j]
        idx,v=C.scores(future[:,2],output['r'][j,:,2],y['plans'][:,2],'learn')
        act=C.apply(idx,v,lock)
        consequences=C.outcome(z,act)
        x=s.evaluate(y['truth'].astype('d'),future)
        metrics={k:x[k].mean(0).tolist()for k in ('interaction','average','stable','changed')}
        metrics.update({k:float(consequences[k].mean())for k in ('change','gain','bad','harm')})
        stats[name]=metrics
        for case,field,at in s.cases(tag):raw[case+'_'+name]=x[field][:,at]
        raw['interaction_'+name]=x['interaction'][:,-1]
        raw['bad_'+name]=C.paired(consequences['bad'])
        raw['gain_'+name]=C.paired(consequences['gain'])
    co.save(f,**raw)
    features=inp[2][:,:,12:].reshape(len(inp[0]),112,8,4)[:,:,:,0]
    rec=dict(source=signal,sha=co.sha(f),gap=max_gap,risk_gap=risk_gap,metrics=stats,
       quality=trace(features),movement=trace(output['step']),control=trace(output['step'][::2]),
       changed=trace(output['step'][1::2]),confidence=trace(output['confidence']))
    co.write(f.with_suffix('.json'),rec)
    return rec
def summarize(out):
    rows={};tests={}
    for tag in TEST:
        tables=[]
        for seed in tr.SEEDS:
            with np.load(D/'intervention'/(tr.key(q.spec('abc',seed))+'_'+tag+'.npz'))as a:
                tables.append({k:a[k]for k in a.files})
        entry={k:np.mean([r[k]for r in tables],0)for k in tables[0]}
        labels=[case for case,_,_ in s.cases(tag)]+['interaction','gain','bad']
        means={}
        for case in labels:
            nominal=entry[case+'_all']
            stat={}
            for key in NAMES[1:]:
                loc=entry[case+'_'+key]
                delta=(nominal-loc)if case=='gain'else (loc-nominal)
                stat[key]=dict(value=float(loc.mean()),paired=s.diff(delta,285))
            means[case]=dict(intact=float(nominal.mean()),ref=stat)
        rows[tag]=means
    # 18 conditions including exact + 13 each for final interaction, gain, and breach x 5.
    assert sum(len(a)for a in rows.values())*5==285
    co.write(D/'reports'/'switches.json',dict(source=signature(),effects=rows,observation=out))
def main(follow):
    co.verify();tr.setup()
    (D/'intervention').mkdir(exist_ok=True)
    out={}
    with (D/'state'/'switches.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for seed in tr.SEEDS:
            spec=q.spec('abc',seed)
            while not pred.signed(spec).exists():
                if not follow or (sp.run(['tmux','has-session','-t','as-p1sforecast'],capture_output=True).returncode and not pred.signed(spec).exists()):
                    raise RuntimeError('missing forecast')
                time.sleep(12)
            pred.cert(spec);m=tr.load(spec)
            out[str(seed)]={}
            for tag in TEST:
                a=result(spec,m,tag)
                out[str(seed)][tag]={k:v for k,v in a.items()if k not in ('source','metrics')}
                print('WRITES',seed,tag,a['gap'],a['risk_gap'],flush=True)
        summarize(out)
if __name__=='__main__':main('follow'in sys.argv)
