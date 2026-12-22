"""Parent-level confirmation on new development roots, with no refit."""
from pathlib import Path
import numpy as np, torch as t, json, time, os
import concurrent.futures as cf
import p1_data as a,p1b_data as b,p1_net as old,p1b_net as net,p1_score as sc
H=b.FOLDER
(H/'pred_v2').mkdir(exist_ok=True)
TAGS=(*b.ROOTS,*b.STRESS)
REFERENCES=('physical','plain','gru','mlp','wrong','noalign')
LEGACY=('signed','plain','gru')
def sha():return [*net.sources(),a.hashfile(sc.__file__),a.hashfile(__file__),
                  a.hashfile(Path(__file__).with_name('p1b_run.py'))]
def status():
    r=json.loads((H/'state'/'trained.json').read_text())
    assert {a.hashfile(net.path(m,s))for m in net.MODES for s in a.SEEDS}=={x['sha']for x in r['models']}
    return r
def file(tag,k,s):return H/'pred_v2'/f'{tag}_{k}_{s}.npz'
def sig(tag,k,s):
    f=old.path(k[4:],s)if k.startswith('old_')else net.path(k,s)
    return [a.hashfile(f),a.hashfile(H/'data'/('prior_'+tag+'.npz')),a.hashfile(__file__)]
def weights(tag,k,s):
    with np.load(file(tag,k,s),allow_pickle=False)as f:
        np.testing.assert_array_equal(f['sig'],sig(tag,k,s))
        return f['weights']
@t.inference_mode()
def predict():
    old.setup(4111)
    data={}
    for tag in TAGS:
        x,w,j=net.inputs(tag,'cuda')
        if tag=='short':
            # Inactive rows have a numerical variance sentinel for the physics solve only.
            # Neither this sentinel nor an invented observation is an input token.
            assert not x[:,:4,:37].any()
            x[:,:4]=0.
        assert bool(t.isfinite(x).all()) and x.abs().max()<100
        data[tag]=(x,w,net.features(w))
    for k in (*net.MODES,*('old_'+x for x in LEGACY)):
        for s in a.SEEDS:
            before=k.startswith('old_')
            m=(old.load(k[4:],s,'cuda') if before else net.load(k,s,'cuda'))[0]
            for tag,h in data.items():
                if file(tag,k,s).exists():
                    weights(tag,k,s);continue
                blocks=[]
                for x,w,phi in zip(*[d.split(512) for d in h]):
                    if before:
                        with t.autocast('cuda',dtype=t.bfloat16):
                            out=m(x).softmax(-1)
                    else:out=m(x,w,phi)
                    blocks.append(out)
                val=t.cat(blocks).cpu().numpy()
                assert np.min(val)>=0 and np.isfinite(val).all(),(tag,k,s)
                a.co.save(file(tag,k,s),weights=val,sig=np.array(sig(tag,k,s)))
            print('PRED',k,s,flush=True)
def seq(tag):
    pr=b.prior(tag)
    yield 'physical',0,pr
    median=sc.quantile_index(pr,.50)
    yield 'physical_median',0,np.eye(101)[median]
    for k in (*net.MODES,*('old_'+x for x in LEGACY)):
        for s in a.SEEDS:yield k,s,weights(tag,k,s)
def score(tag):
    d=b.get(tag);n=len(d['ids'])
    bank=a.tables()[0][:,::2]
    extra=b.actions();truth2=b.more(d)
    metrics={};seeds={};raw={}
    for k,s,w in seq(tag):
        m=sc.analyze(d,w,bank)
        q=w.astype(float);q/=q.sum(1,keepdims=True)
        new=sc.grouped(q,d['load'],extra)
        er=new-truth2
        m['newrefs']=sc.rms(er[:,1:,1:,:,0]-er[:,1:,:1,:,0])*sc.UNIT
        # It is not possible to infer the sign of a future random shock in this protocol.
        # Compare ordered probability scores on the common physical terminal response.
        q0=bank[d['load'],:,2,2,-1,0]
        y=d['truth'][:,2,2,-1,0]
        m['crps_terminal']=((np.abs(q0-y[:,None])-q0*(1.-2.*q.cumsum(1)+q))*q).sum(1)*sc.UNIT
        assert np.isfinite(m['newrefs']).all() and m['crps_terminal'].min()>-1.e-6
        metrics.setdefault(k,[]).append(m)
        seeds.setdefault(k,[]).append([s,float(m['primary'].mean()),float(m['newrefs'].mean())])
    summary={}
    for k,allruns in metrics.items():
        M={a:np.stack([r[a]for r in allruns]).mean(0)for a in allruns[0]}
        raw[k]=M
        summary[k]=dict(**{x:float(z.mean()) for x,z in M.items()if x!='pred_gamma'},
            tail5=float(np.sort(M['primary'])[-int(np.ceil(.05*n)):].mean()),worst=float(max(M['primary'])),
            by_seed=seeds[k],laws={z:float(M['primary'][d['law']==i].mean())for i,z in enumerate(a.KINDS)})
    comparisons={metric:{k:sc.compare(z[metric],raw['signed'][metric],4*len(REFERENCES))
                     for k,z in raw.items()if k!='signed'}for metric in ('primary','newrefs','slip_brier')}
    passed=all(comparisons['primary'][k]['lower']>0 for k in REFERENCES)
    a.co.save(H/'reports'/('pairs_'+tag+'.npz'),**{k:z['primary']for k,z in raw.items()})
    out=dict(tag=tag,root=b.sign(tag)['root'][0],n=n,methods=summary,vs=comparisons,passed=passed,
             parents_by_kind=np.bincount(d['law']).tolist(),sha=a.hashfile(b.datafile(tag)))
    print('RESULT',tag,passed,{k:round(v['primary'],6)for k,v in summary.items()},flush=True)
    return tag,out
def main():
    a.co.verify()
    r=status()
    predict()
    with cf.ThreadPoolExecutor(7)as pool:
        scores=dict(pool.map(score,TAGS))
    a.safe_json(H/'reports'/'results.json',dict(stage='P1B',source=sha(),scope='synthetic development',
           hardware=False,sealed=False,train=r,scores=scores,primary_unit='mrad',controls=REFERENCES,
           compared=24,passed=all(scores[k]['passed'] for k in b.ROOTS)))
    print('P1B SCORED')
if __name__=='__main__':main()
