"""P1 paired development comparisons. Metrics average seeds within each parent."""
import numpy as np
import sys,os,time,json
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import t as student
from pathlib import Path
import p1_data as p,p1_physics as phys
H=p.HOME
TAGS=('valid',*p.EVAL,*p.STRESS)
BENCH=('constant','const_post','wls','local','affine','rich','model_avg','plain','gru','mlp','wrong','noalign')
UNIT=np.pi*1000/180
def quantile_index(w,a):
    return (w.cumsum(1)<a).sum(1).clip(0,100)
def frozen():
    from p1_net import MODES,path,signature
    manifest=json.loads((H/'state'/'trained.json').read_text())
    check=manifest['models']
    assert len(check)==len(MODES)*len(p.SEEDS)
    assert {q['sha']for q in check}=={p.hashfile(path(m,s))for m in MODES for s in p.SEEDS}
    return manifest
def infer():
    import torch as t
    import p1_net as net
    net.setup(4111)
    records=frozen()
    d={tag:t.tensor(net.select(p.read(tag)),device='cuda') for tag in TAGS}
    prior=[]
    with t.inference_mode():
        for kind in net.MODES:
            for seed in p.SEEDS:
                model,metadata=net.load(kind,seed,'cuda')
                for tag,inp in d.items():
                    target=H/'pred'/f'{tag}_{kind}_{seed}.npz'
                    sig=np.array([p.hashfile(net.path(kind,seed)),p.hashfile(p.manifest(tag)),p.hashfile(__file__)])
                    # The same PyTorch precision and decoding are used for all methods.
                    with t.autocast('cuda',dtype=t.bfloat16):
                        weights=t.cat([model(v).float().softmax(1) for v in inp.split(512)])
                    p.co.save(target,sig=sig,weights=weights.cpu().numpy())
                prior.append(metadata['count'])
                print('PRED',kind,seed,flush=True)
    return records
def getweights(tag):
    import p1_net as net
    with np.load(H/'pred'/('phys_'+tag+'.npz'),allow_pickle=False) as g:
        np.testing.assert_array_equal(g['sig'],[p.hashfile(phys.__file__),p.hashfile(p.manifest(tag))])
        for name in g.files:
            if name!='sig':yield name,0,g[name]
    for mode in net.MODES:
        for seed in p.SEEDS:
            with np.load(H/'pred'/f'{tag}_{mode}_{seed}.npz',allow_pickle=False)as a:
                np.testing.assert_array_equal(a['sig'],[p.hashfile(net.path(mode,seed)),p.hashfile(p.manifest(tag)),p.hashfile(__file__)])
                yield mode,seed,a['weights']
def estimate(w,load,bank):
    return np.einsum('ng,ng...->n...',w,bank[load]) if len(w)<64 else grouped(w,load,bank)
def grouped(w,load,bank):
    o=np.zeros((len(w),*bank.shape[2:]))
    for j in np.unique(load):
        ix=load==j
        o[ix]=(w[ix]@bank[j].reshape(len(bank[j]),-1)).reshape((-1,*o.shape[1:]))
    return o
def rms(x):return np.sqrt((x*x).reshape(len(x),-1).mean(1))
def analyze(d,weights,bank):
    w=weights.astype(float)
    n=len(w)
    assert np.isfinite(w).all() and w.min()>=0
    np.testing.assert_allclose(w.sum(-1),1.,atol=2.e-6)
    w=w/w.sum(1,keepdims=True);j=d['load']
    y=d['truth'].astype(float)
    pred=grouped(w,j,bank)
    err=pred-y
    effect=err[:,1:,1:,:,0]-err[:,1:,:1,:,0]
    full=rms(effect)*UNIT
    terminal=rms(effect[...,-1])*UNIT
    # When all three paths share the same answer the sign class is a tie.
    diff=lambda a:a[:,1:,1:,-1,0]-a[:,:1,1:,-1,0]
    sign=lambda x:np.sign(x)*(np.abs(x)>.05)
    gt=diff(y);pro=diff(pred)
    frac=(sign(gt)!=sign(pro)).mean((1,2))
    # Strong action first crossing versus weak in terminal absolute error.
    target=1.1
    act=lambda a:abs(a[:,1:,2,-1,0]-target)<abs(a[:,1:,0,-1,0]-target)
    wrong=(act(y)!=act(pred)).mean(-1)
    idx=quantile_index(w,.05);idu=quantile_index(w,.95)
    lower=bank[j,idu,2,2,-1,0];upper=bank[j,idx,2,2,-1,0]
    endpoint=y[:,2,2,-1,0]
    coverage=(endpoint>=lower-1.e-6)&(endpoint<=upper+1.e-6)
    # Physical slip in the first slider on the full-preload, 5 deg path.
    limit=bank[j,-1,2,2,-1,0]-1.
    brier=((w*(np.arange(101)/100<limit[:,None])).sum(1)-(d['survive']<limit))**2
    bytime=np.sqrt((effect*effect).mean((1,2)))*UNIT
    result=dict(primary=full,terminal=terminal,angle=rms(err[...,0])*UNIT,
                speed_erpm=rms(err[...,1]),current_mA=rms(err[...,2])*1000,
                burden_peak_mA=rms(pred[...,2].max(3)-y[...,2].max(3))*1000,
                packet_angle_mrad=rms(np.round(pred[...,0]/.1)*.1-d['packet'][...,0])*UNIT,
                packet_i_mA=rms(np.round(pred[...,2]/.01)*.01-d['packet'][...,2])*1000,
                sign_error=frac,wrong_terminal=wrong,coverage=coverage.astype(float),
                width=(upper-lower)*UNIT,slip_brier=brier,
                pred_gamma=(w@np.arange(101))/100,
                **{'ms'+str(20*(i+1)):bytime[:,i]for i in [0,1,3,5,9]})
    assert all(len(a)==n and np.isfinite(a).all() for a in result.values())
    return result
def compare(x,y,count):
    gain=x-y;n=len(x);delta=gain.mean();se=gain.std(ddof=1)/n**.5
    crit=student.ppf(1-.025/count,n-1)
    return dict(gain=float(delta),CI95=[float(delta-u*se) for u in (student.ppf(.975,n-1),-student.ppf(.975,n-1))],
       lower=float(delta-crit*se),positive=int((gain>1.e-8).sum()),negative=int((gain<-1.e-8).sum()))
def score_one(tag):
    d=p.read(tag);bank=p.tables()[0][:,::2]
    metrics={};seedrows={}
    for k,s,w in getweights(tag):
        res=analyze(d,w,bank)
        metrics.setdefault(k,[]).append(res)
        seedrows.setdefault(k,[]).append([s,float(res['primary'].mean())])
    n=len(d['ids']);summary={};pool={}
    for k,rr in metrics.items():
        a={v:np.mean([z[v]for z in rr],0) for v in rr[0]}
        pool[k]=a['primary']
        summary[k]=dict(**{v:float(z.mean())for v,z in a.items() if v!='pred_gamma'},
          tail5=float(np.sort(pool[k])[-int(np.ceil(n*.05)):].mean()),
          worst=float(pool[k].max()),by_seed=seedrows[k],
          laws={name:float(pool[k][d['law']==i].mean())for i,name in enumerate(p.KINDS)})
    contrasts={k:compare(x,pool['signed'],4*len(BENCH))for k,x in pool.items()if k!='signed'}
    p.co.save(H/'reports'/('pairs_'+tag+'.npz'),**pool)
    print('SCORED',tag,n,[(k,round(summary[k]['primary'],5)) for k in ('erased','held',*BENCH,'signed')],flush=True)
    return tag,dict(n=n,root=p.signature(tag)['split'][0],data=p.hashfile(p.manifest(tag)),
              groups=np.bincount(d['law']).tolist(),summary=summary,contrasts=contrasts,
              pass_all=all(contrasts[k]['lower']>0 for k in BENCH))
def main():
    p.co.verify()
    with ThreadPoolExecutor(2)as prep:
        work=prep.submit(lambda:[phys.generate(tag) for tag in TAGS])
        records=infer()
        work.result()
    with ThreadPoolExecutor(8)as pool:
        scores=dict(pool.map(score_one,TAGS))
    p.safe_json(H/'reports'/'results.json',dict(scope='synthetic development only',hardware=False,sealed=False,
        signatures=[*p.sources(),*[p.hashfile(Path(__file__).with_name('p1_'+k+'.py'))for k in ('net','check','physics','score','run')]],
        corrected_comparisons=len(BENCH)*4,controls=BENCH,primary_unit='mrad',trained=records,
        scores=scores,passed=all(scores[k]['pass_all'] for k in p.EVAL)))
    print('P1 SCORE DONE',flush=True)
if __name__=='__main__':main()
