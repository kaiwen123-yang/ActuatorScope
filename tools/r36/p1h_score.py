"""P1H freeze, raw-packet replay and paired per-parent assessment."""
import numpy as np,torch as t
import json,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import p1h_net as net,p1g_score as g
from p1h_net import H,T,h,p,b
CONTROLS=('single','best','soft','gru','ordinary','wrong','point')
TAGS=('valid',*h.TEST,*h.STRESS)
def source():
    return [*net.sources(),p.co.sha(__file__),p.co.sha(g.__file__),
            p.co.sha(Path(__file__).with_name('p1h_run.py')),p.co.sha(H/'state'/'trained.json')]
def signature(tag):
    return [*source(),p.co.sha(h.datafile(tag)),p.co.sha(h.bankfile(tag))]
def path(tag):return H/'pred'/f'{tag}.npz'
def weights(x,prior,models):
    n=len(x)
    out=dict(single=np.eye(5)[np.zeros(n,int)],best=np.eye(5)[prior.argmax(1).cpu().numpy()],
        soft=prior.softmax(1).cpu().numpy(),uniform=np.full((n,5),.2))
    for name in net.MODES:
        tasks=[]
        for seed in net.SEEDS:
            m=models[name,seed]
            z=t.cat([m(a,b)for a,b in zip(x.split(128),prior.split(128))])
            tasks.append(z.cpu().numpy())
        out[name]=np.stack(tasks)
    for a in out.values():
        assert np.isfinite(a).all() and a.min()>=0
        np.testing.assert_allclose(a.sum(-1),1.,atol=1.e-6)
    return out
@t.inference_mode()
def forecast(tag,models):
    f=path(tag)
    if f.exists():
        with np.load(f,allow_pickle=False)as q:np.testing.assert_array_equal(q['sig'],signature(tag))
        return
    x,prior=net.pack(tag,False)
    w=weights(x,prior,models)
    p.co.save(f,sig=np.array(signature(tag)),**w)
    print('FROZEN',tag,flush=True)
def avg(w,y):
    return np.einsum('nj,njbtc->nbtc',w.astype(float),y)
def one(tag):
    obs=h.get(tag);q=h.get(tag,True)
    n=len(obs['truth']);full={};raw={};time={};alt={};mech={}
    with np.load(path(tag),allow_pickle=False)as w:
        np.testing.assert_array_equal(w['sig'],signature(tag))
        for name in ('single','best','soft','uniform',*net.MODES):
            v=w[name]
            if v.ndim==2:v=v[None]
            ids=[];tape=[];other=[];est=[];peak=[]
            for coeff in v:
                pred=avg(coeff,q['physical'])
                np.testing.assert_allclose(pred[:,1,:2],pred[:,3,:2],atol=1.e-7)
                ids.append(g.metric(obs['truth'],pred))
                tape.append(g.metric(obs['aligned'],avg(coeff,q['aligned']))['primary'])
                other.append(g.metric(obs['truth'],avg(coeff,q['wide']))['primary'])
                est.append(abs(coeff@np.asarray(h.ETA)-obs['params'][:,8]))
                peak.append(pred[:,1,:,3])
            stats={k:np.mean([row[k]for row in ids],0)for k in ids[0]}
            err=stats['primary'];raw[name]=err;time[name]=np.mean(tape,0)
            alt[name]=np.mean(other,0);mech[name]=np.mean(est,0)
            full[name]=dict(**{k:np.mean(v,0).tolist()for k,v in stats.items()},
                seed=[float(y['primary'].mean())for y in ids],eta_mae=float(mech[name].mean()),
                source_time=float(time[name].mean()),broad_prior=float(alt[name].mean()),
                tail5=float(np.sort(err)[-int(np.ceil(n*.05)):].mean()),worst=float(err.max()),
                first_pulse=np.mean(peak,(0,1)).tolist())
    count=len(CONTROLS)*len(h.TEST)
    def tests(table):return {k:g.diff(v,table['graph'],count)for k,v in table.items()if k!='graph'}
    paired=tests(raw)
    passed=all(paired[k]['lower']>0 for k in CONTROLS)
    p.co.save(H/'reports'/('pairs_'+tag+'.npz'),**raw,**{'aligned_'+k:v for k,v in time.items()})
    print(tag,passed,{k:round(v['primary'],6)for k,v in full.items()},flush=True)
    return tag,dict(n=n,root=h.SPLITS['id1' if tag in h.STRESS else tag][0],methods=full,primary=paired,
           source_time=tests(time),broad_prior=tests(alt),passed=passed,data=signature(tag),
           teacher_first_pulse=obs['truth'][:,1,:,3].mean(0).tolist())
def run():
    net.setup(4311)
    receipts=json.loads((H/'state'/'trained.json').read_text())
    assert {m['sha']for m in receipts['models']}=={p.co.sha(net.path(k,s))for k in net.MODES for s in net.SEEDS}
    models={(k,s):net.load(k,s)[0] for k in net.MODES for s in net.SEEDS}
    jobs=[]
    with ThreadPoolExecutor(5)as pool:
        for tag in TAGS:
            forecast(tag,models)
            jobs.append(pool.submit(one,tag))
        result=dict(f.result()for f in jobs)
    passed=all(result[tag]['passed']for tag in h.TEST)
    p.co.write(H/'reports'/'results.json',dict(scope='synthetic only P1H development',hardware=False,
         sealed=False,code=source(),train=receipts,controls=CONTROLS,comparisons=28,passed=passed,scores=result))
    print('VERIFIED P1H',passed)
if __name__=='__main__':run()
