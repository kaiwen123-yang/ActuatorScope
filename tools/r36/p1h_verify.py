"""Independent aggregation and error accounting. Only retrospective scores use true clocks."""
import numpy as np,json
from pathlib import Path
import p1g_score as g,p1h_score as s
from p1h_score import net,p,H,h
from concurrent.futures import ThreadPoolExecutor
def read(f):return json.loads(f.read_text())
def direct(y):
    return 1.e3*(y[:,:,1:,:,3]-y[:,:,:1,:,3]).reshape(len(y),y.shape[1],30)
def RMS(A):return np.sqrt((A*A).mean(-1))
def confirm(stage,tag,result):
    d=h.get(tag)if stage=='H' else p.get(tag)
    methods=result['methods'];n=len(d['truth'])
    assert result['n']==n
    target=direct(d['truth'][:,None])
    stats={}
    if stage=='H':
        bank=h.get(tag,True)
        with np.load(H/'reports'/f'clock_{tag}.npz',allow_pickle=False) as u:
            np.testing.assert_array_equal(u['source'],[p.co.sha(Path(__file__).with_name('p1h_bound.py')),p.co.sha(h.datafile(tag))])
            true=u['actions'];weights=u['weights'];optimal=u['center']
            lower=u['lower'];oracle=u['mean_loss']
        source=s.path(tag)
        np.testing.assert_array_equal(true[np.arange(n),d['params'][:,7].astype(int)],target[:,0])
    else:source=g.filepath(tag)
    assert p.co.sha(source)==result.get('forecast',p.co.sha(source))
    with np.load(source,allow_pickle=False)as preds:
        np.testing.assert_array_equal(preds['sig'],s.signature(tag) if stage=='H' else g.tagsig(tag))
        for mode,m in methods.items():
            v=preds[mode].astype('d')
            if stage=='H':
                v=v[None] if v.ndim==2 else v
                np.testing.assert_allclose(v.sum(-1),1.,atol=1.e-6)
                assert v.min()>=0
                y=np.einsum('snm,nmafc->nsafc',v,bank['physical'])
            else:y=v[:,None] if v.ndim==4 else v.transpose(1,0,2,3,4)
            np.testing.assert_allclose(y[:,:,1,:2],y[:,:,3,:2],rtol=1.e-5,atol=2.e-6)
            diff=direct(y)
            values=RMS(diff-target).mean(1)
            np.testing.assert_allclose(values.mean(),m['primary'],rtol=1.e-9,atol=1.e-9)
            record=dict(mean=float(values.mean()),angles=RMS((diff-target).reshape(n,y.shape[1],3,10).transpose(0,1,3,2)).mean((0,1)).tolist(),
                    trajectory=y[:,:,1].mean((0,1)).tolist())
            if stage=='H':
                # Marginalize counterfactual labels only for diagnosis, never send them to the network.
                err=RMS(diff[:,:,None]-true[:,None])
                marginal=(err*weights[:,None]).sum(2).mean(1)
                assert (marginal+1.e-6>=lower).all()
                gap=(diff-optimal[:,None])**2
                variance=((true-optimal[:,None])**2*weights[:,:,None]).sum(1)
                actual=((diff[:,:,None]-true[:,None])**2*weights[:,None,:,None]).sum(2)
                np.testing.assert_allclose(actual,gap+variance[:,None],atol=1.e-9,rtol=1.e-8)
                record.update(expected=float(marginal.mean()),clock_var_share=float(variance.mean()/actual.mean()),
                             rmse_vs_conditional_mean=float(np.sqrt(gap.mean())),
                             gain_over_oracle_mean=float((oracle-marginal).mean()))
            stats[mode]=record
    a1=[];candidates=('graph',)if stage=='H' else g.SPECIAL
    controls=s.CONTROLS if stage=='H'else g.CONTROLS
    with np.load((H if stage=='H'else p.H)/'reports'/f'pairs_{tag}.npz',allow_pickle=False)as ar:
        for k in candidates:
            for ctl in controls:
                q=g.diff(ar[ctl],ar[k],28 if stage=='H'else 64)
                r=result['primary'][ctl] if stage=='H'else result['paired'][k][ctl]
                assert abs(q['lower']-r['lower'])<1.e-9
                a1.append(q['lower']>0)
    return stage+tag,dict(n=n,methods=stats,total=len(a1),passed=int(sum(a1)),teacher=d['truth'][:,1,:,:6].mean(0).tolist())
def main():
    p.co.verify()
    G=read(p.H/'reports'/'results.json');D=read(H/'reports'/'results.json')
    g.trained()
    assert G['signature']==g.version() and D['code']==s.source()
    for m in net.MODES:
        for seed in net.SEEDS:
            assert p.co.sha(net.path(m,seed)) in {u['sha']for u in D['train']['models']}
    with ThreadPoolExecutor(6)as pool:
        fs=[pool.submit(confirm,z,t,d['scores'][t]) for z,d in [('G',G),('H',D)]for t in p.TEST]
        stats=dict(f.result()for f in fs)
    result=dict(scope='synthetic score audit only',hardware=False,sealed=False,
       signatures=[p.co.sha(__file__),p.co.sha(p.H/'reports'/'results.json'),p.co.sha(H/'reports'/'results.json')],
       roots=stats,weights=45,steps=sum(q['step']for trial in (G,D) for q in trial['train']['models']),
       checked=sum(len(v['methods'])for v in stats.values()),comparisons=sum(v['total']for v in stats.values()))
    p.co.write(H/'reports'/'audit.json',result)
    print(result['weights'],result['steps'],result['checked'],result['comparisons'],'PASS')
if __name__=='__main__':main()
