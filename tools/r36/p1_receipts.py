"""Validate published P1 statistics against controlled weight and parent receipts, without training."""
import json
import numpy as np
import p1_data as a,p1_net as na,p1b_net as nb,p1b_data as b,p1f_net as nf
import p1_score as sa,p1b_score as sb,p1d as d,p1f_score as sf
from pathlib import Path

def read(p):return json.loads(p.read_text())
def extra_f():
    import numpy as np
    result={}
    bank=a.tables()[0][:,::2]
    for r in nf.ROOTS:
        d={k:v[:512]for k,v in sf.read(r).items()}
        with np.load(nf.H/'reports'/f'{r}_weights.npz',allow_pickle=False)as w:
            np.testing.assert_array_equal(w['signature'],sf.signature())
            def error(masses):
                return np.mean([sa.analyze(d,z,bank)['primary']for z in masses],0)
            y=error(w['physics'][None,:512])
            f=error(w['gru'][:,:512]);b0=error(w['gru_reverse'])
        with np.load(nf.H/'reports'/f'{r}_pairs.npz',allow_pickle=False)as v:
            np.testing.assert_allclose(v['gru'][:512],f,rtol=0.,atol=1e-10)
            np.testing.assert_allclose(v['physics'][:512],y,rtol=0.,atol=1e-10)
            g=sa.compare(v['physics'],v['gru'],1)
            g['pct']=100*g['gain']/float(v['physics'].mean())
            g['worst_increase']=float(np.max(v['gru']-v['physics']))
            result[str(r)]=dict(gru_vs_physics_descriptive=g,n=512,physics=float(y.mean()),
                gru=float(f.mean()),reversed_gru=float(b0.mean()),mae_change=float(abs(f-b0).mean()),
                outcome_flips=int(((y-f)*(y-b0)<0).sum()))
    return result
def verify():
    a.co.verify()
    versions={};updates=0
    for stage,module in [('A',na),('B',nb),('F',nf)]:
        home=module.H if stage!='A' else a.HOME
        reg=read(home/'state'/'trained.json')
        stamps={row['sha']for row in reg['models']}
        assert len(stamps)==len(module.MODES)*3
        for mode in module.MODES:
            for seed in a.SEEDS:
                path=module.path(mode,seed)
                obj=read(path.with_suffix('.json'))
                sig=module.sig(mode,seed)if stage=='F' else module.signature(mode,seed)
                assert obj['signature']==sig
                assert a.hashfile(path)==obj['sha'] and obj['sha'] in stamps
                assert sig['steps']==2560
                updates+=sig['steps']
        versions[stage]=len(stamps)
    t=read(a.HOME/'reports'/'results.json');v=read(b.FOLDER/'reports'/'results.json')
    r=read(d.H/'reports'/'replicate.json');z=read(nf.H/'reports'/'scores.json')
    assert t['sealed']==v['sealed']==r['sealed']==z['sealed']==False
    assert t['hardware']==v['hardware']==r['hardware']==z['hardware']==False
    assert r['code']==d.digest() and z['sources']==sf.signature() and v['source']==sb.sha()
    for tag in sa.TAGS:
        for k,seed,y in sa.getweights(tag):assert np.isfinite(y).all()
    for tag in sb.TAGS:
        for k,seed,y in sb.seq(tag):assert np.isfinite(y).all()
    n=0;roots=[]
    for stage,results,folder,tags,key in [('A',t,a.HOME,a.EVAL,'summary'),('B',v,b.FOLDER,b.ROOTS,'methods'),
                       ('D',r,d.H,d.ROOTS,'metrics'),('F',z,nf.H,nf.ROOTS,'methods')]:
        for tag in tags:
            data=results['scores'][str(tag)]
            p='pairs_'+tag if stage in ['A','B'] else str(tag)+('_paired' if stage=='D'else '_pairs')
            root=data.get('root',tag)
            assert root not in roots
            roots.append(root)
            with np.load(folder/'reports'/(p+'.npz'),allow_pickle=False)as arr:
                assert set(arr.files)==set(data[key])
                for k in arr.files:
                    x=arr[k];n+=1
                    assert np.isfinite(x).all() and len(x)==data['n']
                    np.testing.assert_allclose(x.mean(),data[key][k]['primary'],atol=1e-12,rtol=0.)
                if stage=='D':
                    check=sa.compare(arr['physical'],arr['gru'],8)
                    assert abs(check['lower']-data['groups']['all']['lower'])<1.e-10
                else:
                    count={'A':48,'B':24,'F':20}[stage]
                    for k in results['controls']:
                        expected=(data['contrasts'] if stage=='A' else data['vs']['primary'] if stage=='B' else data['paired'])[k]
                        assert abs(sa.compare(arr[k],arr['signed'],count)['lower']-expected['lower'])<1.e-10
    assert len(roots)==16 and n>0
    report=dict(hardware=False,sealed=False,scope='offline synthetic',verified_weights=versions,steps=updates,
                primary_roots=roots,method_root_checks=n,diagnostic_f=extra_f(),source=a.hashfile(__file__),
                accepted={'P1A':t['passed'],'P1B':v['passed'],'P1D_GRU_vs_original':r['passed'],'P1F':z['passed']})
    a.safe_json(nf.H/'reports'/'audit.json',report)
    print(report)
if __name__=='__main__':verify()
