"""Independent P1B device roots. New commands and paired diagnostics are held out of fitting."""
import os,time,sys
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import p1_data as a
import p1_physics as phys
import json

FOLDER=a.co.RUN/'p1b'
for p in ('data','state','models','pred','reports','logs','tmp'):
    (FOLDER/p).mkdir(parents=True,exist_ok=True)
ROOTS=dict(dev3=(391022,3072),dev4=(391023,3072),shift3=(391024,3072),shift4=(391025,3072))
STRESS=('noise','blend','short')
EXTRA=np.array([1.25,3.7,4.6,5.35,5.9])
def src():
    return [*a.sources(),a.hashfile(__file__),a.hashfile(phys.__file__),
            a.hashfile(a.co.TOP/'experiments/r36/p1_results.md')]
def datafile(tag):return FOLDER/'data'/(tag+'.npz')
def sign(tag):
    return dict(code=src(),tag=tag,root=list(ROOTS.get(tag,ROOTS['dev3'])))
def prepare(tag,pool):
    meta=datafile(tag).with_suffix('.json')
    if meta.exists():get(tag);return
    seed,n=ROOTS.get(tag,ROOTS['dev3'])
    condition={'blend':'mixture','noise':'sensor'}.get(tag,'regular')
    jobs=[(seed,i,tag.startswith('shift'),condition)for i in range(0,n,128)]
    batches=list(pool.map(a.block,jobs));d={k:np.concatenate([v[k] for v in batches])for k in batches[0]}
    d={k:v.astype('f') if v.dtype.kind=='f' else v for k,v in d.items()}
    assert not d['obs'][:,8].any()
    if tag=='short':
        # First four calibration events absent. No duplicate observed data.
        d['context'][:,:4]=0
        d['obs'][:,:4]=0
        d['profile'][:,:4]=0
        ev=d['evidence']
        ev[:,:4]=0
        ev[:,:4,1]=1.e8
        ev[:,:4,3]=1.e-20
        z=a.covariates(d['context'][:,:,:3].astype(float))
        w=ev[:,:8,3]*12.5
        M=z[:,:8].transpose(0,2,1)*w[:,None]
        gram=M@z[:,:8]+np.diag([.06,1.5,1.5,2.,3.,3.,3.])
        c=(z[:,8:9]@np.linalg.solve(gram,M))[:,0]
        m=c*ev[:,:8,0]
        ev[:,:8,4]=c;ev[:,:8,5]=m
        ev[:,8,6:]=np.stack([m.sum(1),np.sqrt(((c*ev[:,:8,1])**2).sum(1)),c.sum(1),(c*c).sum(1)],1)
    a.co.save(datafile(tag),**d)
    a.safe_json(meta,dict(sig=sign(tag),sha=a.hashfile(datafile(tag))))
    print('DATA',tag,n,flush=True)
def get(tag):
    if tag in ('train','valid','pilot'):return a.read(tag)
    meta=json.loads(datafile(tag).with_suffix('.json').read_text())
    a.check(meta['sig']==sign(tag) and meta['sha']==a.hashfile(datafile(tag)),'data signature')
    with np.load(datafile(tag),allow_pickle=False)as f:return {k:f[k]for k in f.files}
def ph(d):
    # Identical physical prior for every method, recomputed only from admissible inputs.
    return phys.physical(d['context'],d['profile'],d['evidence'])['model_avg']
def warm(tag):
    d=get(tag)
    prob=ph(d)
    a.check(np.isfinite(prob).all() and (prob>=0).all(),'prior')
    a.co.save(FOLDER/'data'/('prior_'+tag+'.npz'),weights=prob.astype('f'),
              sig=np.array([*src(),a.hashfile(a.cache(tag) if tag in a.SPLITS else datafile(tag))]))
    print('PRIOR',tag,flush=True)
def prior(tag):
    with np.load(FOLDER/'data'/('prior_'+tag+'.npz'),allow_pickle=False) as f:
        np.testing.assert_array_equal(f['sig'],[*src(),a.hashfile(a.cache(tag) if tag in a.SPLITS else datafile(tag))])
        return f['weights']
def more(d):
    return a.trajectory(a.JSET[d['load']][:,None,None],d['survive'].astype(float)[:,None,None]*a.PRE[None,:,None],EXTRA)
def actions():
    return a.trajectory(a.JSET[:,None,None,None],a.GRID[None,::2,None,None]*a.PRE[None,None,:,None],EXTRA)
if __name__=='__main__':
    a.co.verify()
    with ProcessPoolExecutor(int(os.getenv('P1_CPU','16')))as pool:
        for tag in (*ROOTS,*STRESS):prepare(tag,pool)
        list(pool.map(warm,('pilot','train','valid',*ROOTS,*STRESS)))
    for tag in STRESS:
        u,v=get('dev3'),get(tag)
        for f in ['ids','load','law']:np.testing.assert_array_equal(u[f],v[f])
        if tag!='blend':np.testing.assert_array_equal(u['truth'],v['truth'])
    print('INPUTS OK')
