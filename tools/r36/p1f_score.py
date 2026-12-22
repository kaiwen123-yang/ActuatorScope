"""Compare reset-invariant readers on new development parents with a shared physical prior."""
import os,time,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch as t
import numpy as np
import p1f_net as n,p1_net as old,p1_data as a,p1_score as sc,p1_forward as fw,p1b_net as b
H=n.H
CONTROLS=('physics','plain','noalign','pool','gru')
def read(root):
    with np.load(H/'data'/f'{root}.npz',allow_pickle=False)as u:
        np.testing.assert_array_equal(u['signature'],[*n.sources(),str(root)])
        return {k:u[k]for k in u if k!='signature'}
def signature():
    return [*n.sources(),a.hashfile(sc.__file__),a.hashfile(fw.__file__),a.hashfile(__file__),
        a.hashfile(Path(__file__).with_name('p1f_run.py')),a.hashfile(H/'state'/'trained.json')]
@t.inference_mode()
def predict(root):
    d=read(root);w=n.spike(d)
    x=old.select({k:d[k]for k in ['context','obs','evidence']})
    out=dict(physics=w)
    perm=[7,6,5,4,3,2,1,0,8]
    changed={k:d[k][:,perm]for k in ('context','obs','evidence')}
    changed['profile']=d['profile'][:,::-1].copy()
    np.testing.assert_allclose(n.spike(changed),w,atol=3.e-6)
    x=t.tensor(x,device='cuda');w=t.tensor(w,device='cuda')
    phi=b.features(w)
    for name in n.MODES:
        vals=[];rev=[]
        for seed in a.SEEDS:
            model=n.ready(name,seed,'cuda')[0]
            preds=t.cat([model(q,u,f)for q,u,f in zip(x.split(512),w.split(512),phi.split(512))])
            assert t.isfinite(preds).all()
            vals.append(preds.cpu().numpy())
            rev.append(model(x[:512,perm],w[:512],phi[:512]).cpu().numpy())
        out[name]=np.stack(vals)
        out[name+'_reverse']=np.stack(rev)
    a.co.save(H/'reports'/f'{root}_weights.npz',signature=np.array(signature()),**out)
    print('FROZEN',root,flush=True)
def summarize(root):
    d=read(root);bank=a.tables()[0][:,::2]
    nparent=len(d['ids']);assert nparent==4096
    scores={};arrays={};checks={}
    with np.load(H/'reports'/f'{root}_weights.npz',allow_pickle=False)as f:
        np.testing.assert_array_equal(f['signature'],signature())
        for name in ('physics',*n.MODES):
            vals=f[name]
            if vals.ndim==2:vals=vals[None]
            if name!='physics':
                dif=vals[:,:512]-f[name+'_reverse']
                effect=np.stack([sc.grouped(v.astype(float),d['load'][:512],bank) for v in dif])
                err=np.sqrt(np.mean(effect[:,:,1:,1:,:,0]**2,axis=(2,3,4)))*sc.UNIT
                checks[name]=dict(reverse_mrad=float(err.mean()),P95=float(np.percentile(err,95)),max_prob=float(np.abs(dif).max()))
            terms=[sc.analyze(d,u,bank)for u in vals]
            raw={k:np.stack([q[k]for q in terms]).mean(0) for k in terms[0]}
            v=raw['primary']; arrays[name]=v
            scores[name]=dict(**{k:float(arr.mean())for k,arr in raw.items()if k!='pred_gamma'},
                   tail5=float(np.sort(v)[-205:].mean()),worst=float(v.max()),seeds=[float(q['primary'].mean())for q in terms],
                   law={k:float(v[d['law']==i].mean())for i,k in enumerate(a.KINDS)})
    paired={k:sc.compare(arrays[k],arrays['signed'],20)for k in CONTROLS}
    a.co.save(H/'reports'/f'{root}_pairs.npz',**arrays)
    print('TEST',root,{k:round(v['primary'],6)for k,v in scores.items()},flush=True)
    return str(root),dict(n=nparent,methods=scores,paired=paired,reverse=checks,passed=all(c['lower']>0 for c in paired.values()),
         source=a.hashfile(H/'data'/f'{root}.npz'))
if __name__=='__main__':
    a.co.verify();old.setup(4111)
    reg=json.loads((H/'state'/'trained.json').read_text())
    assert {a.hashfile(n.path(k,s))for k in n.MODES for s in a.SEEDS}=={m['sha']for m in reg['models']}
    for root in n.ROOTS:predict(root)
    with ThreadPoolExecutor(4)as pool:scores=dict(pool.map(summarize,n.ROOTS))
    a.safe_json(H/'reports'/'scores.json',dict(scope='P1F synthetic only',sealed=False,hardware=False,
        controls=CONTROLS,train=reg,sources=signature(),scores=scores,passed=all(z['passed']for z in scores.values())))
    print('FINISHED',flush=True)
