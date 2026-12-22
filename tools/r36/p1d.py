"""Frozen paired replication. Does a GRU on the physics prior help beyond the atom?"""
import sys,time,json,os
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import p1_data as a, p1_physics as phys,p1b_data as b

ROOTS=(391032,391033,391034,391035)
METHODS=('gru','signed','plain','small')
H=a.co.RUN/'p1d'
for sub in ('data','evidence','reports'):(H/sub).mkdir(exist_ok=True,parents=True)
N=4096
def digest():
    return [*b.src(),*[a.hashfile(Path(__file__).with_name(t+'.py'))for t in
                  ('p1_net','p1b_net','p1_run','p1b_run','p1_score','p1b_score','p1_forward','p1d')],
                  a.hashfile(a.co.TOP/'experiments/r36/p1c_review.md')]
def data(root):
    assert root in ROOTS
    q=H/'data'/f'{root}.npz'
    with np.load(q,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['signature'],[*digest(),str(root)])
        return {k:z[k]for k in z.files if k!='signature'}
def prepare(pool):
    for root in ROOTS:
        q=H/'data'/f'{root}.npz'
        if q.exists():
            data(root);continue
        jobs=[(root,i,root>=391034,'regular')for i in range(0,N,128)]
        u=list(pool.map(a.block,jobs))
        z={k:np.concatenate([f[k]for f in u])for k in u[0]}
        assert np.array_equal(z['ids'],np.arange(N))
        assert (z['obs'][:,8]==0).all()
        a.co.save(q,signature=np.array([*digest(),str(root)]),
                 **{k:v.astype('f')if v.dtype.kind=='f'else v for k,v in z.items()})
        print('CREATED',root,flush=True)
def infer_chunk(job):
    import p1_forward as forward
    h=forward.observed(*job)
    x,w,j=forward.encode(h)
    return x,w,j
def predict(pool):
    import torch as t
    import p1_net as old,p1b_net as net,p1_forward as fw
    old.setup(4111)
    frozen=json.loads((b.FOLDER/'state'/'trained.json').read_text())
    versions={}
    for k in METHODS:
        for s in a.SEEDS:
            z=a.hashfile(net.path(k,s))
            assert z in {r['sha']for r in frozen['models']}
            versions[f'{k}_{s}']=z
    for root in ROOTS:
        d=data(root)
        pairs=[(d['context'][i:i+128],d['obs'][i:i+128])for i in range(0,N,128)]
        x,w,j=[np.concatenate(q)for q in zip(*pool.map(infer_chunk,pairs))]
        np.testing.assert_array_equal(j,d['load'])
        np.testing.assert_allclose(x,old.select(d),atol=1.e-6)
        np.testing.assert_allclose(w,b.ph(d),atol=2.e-6)
        out={'physical':w,'median':np.eye(101,dtype='f')[(w.cumsum(1)<.5).sum(1)]}
        u=t.as_tensor(x,device='cuda');p=t.as_tensor(w,device='cuda');phi=net.features(p)
        with t.inference_mode():
            for name in METHODS:
                pred=[]
                for seed in a.SEEDS:
                    model=fw.model(name,seed,'cuda')
                    val=t.cat([model(x0,w0,f0)for x0,w0,f0 in zip(u.split(512),p.split(512),phi.split(512))])
                    pred.append(val.cpu().numpy())
                out[name]=np.stack(pred)
        a.co.save(H/'evidence'/f'{root}.npz',**out,signature=np.array(digest()),ids=d['ids'])
        print('INFERRED',root,flush=True)
    return versions

def paired(root):
    import p1_score as sc
    d=data(root);bank=a.tables()[0][:,::2]
    slots={};metrics={};byseed={};curves={};temporal={}
    with np.load(H/'evidence'/f'{root}.npz',allow_pickle=False)as g:
        np.testing.assert_array_equal(g['signature'],digest())
        np.testing.assert_array_equal(g['ids'],d['ids'])
        for name in ('physical','median',*METHODS):
            stack=g[name]
            if stack.ndim==2:stack=stack[None]
            parts=[sc.analyze(d,v,bank) for v in stack]
            full={k:np.stack([u[k] for u in parts]).mean(0) for k in parts[0]}
            slots[name]=full['primary']
            metrics[name]={k:float(x.mean())for k,x in full.items() if k!='pred_gamma'}
            metrics[name].update(laws={k:float(slots[name][d['law']==i].mean())for i,k in enumerate(a.KINDS)},
                          tail5=float(np.sort(slots[name])[-int(np.ceil(.05*N)):].mean()),
                          pooled=float(np.sqrt(np.mean(np.stack([u['primary']for u in parts])**2))))
            byseed[name]=[float(q['primary'].mean())for q in parts]
            # Vectorized rescoring from the emitted probability distributions, no stored targets in inference.
            y=d['truth'].astype('d')
            pr=[]
            for post in stack:
                norm=post.astype(float)/post.astype(float).sum(1,keepdims=True)
                pred=sc.grouped(norm,d['load'],bank)
                residual=(pred[:,1:,1:,:,0]-pred[:,1:,:1,:,0])-(y[:,1:,1:,:,0]-y[:,1:,:1,:,0])
                pr.append((pred,residual))
            check=np.array([np.linalg.norm(r.reshape(N,60),axis=1)/np.sqrt(60)*sc.UNIT for _,r in pr]).mean(0)
            np.testing.assert_allclose(check,slots[name],atol=1.e-11)
            temporal[name]=np.mean([np.sqrt((r*r).mean((1,2))).mean(0)*sc.UNIT for _,r in pr],0).tolist()
            curves[name]=np.mean([u[:,2,2].mean(0) for u,_ in pr],0).tolist()
    curves['teacher']=d['truth'][:,2,2].astype('d').mean(0).tolist()
    parts={'all':np.ones(N,bool),'nonzero':d['law']!=0,'hold':d['law']==0,
           'constant':d['law']==1,'affine':d['law']==2,'coupled':d['law']==3}
    report={}
    for key,sel in parts.items():
        p=slots['physical'][sel];q=slots['gru'][sel]
        report[key]=dict(n=int(sel.sum()),physical=float(p.mean()),gru=float(q.mean()),
                percent=float(100*(1-q.mean()/p.mean())),**sc.compare(p,q,8))
    other={k:sc.compare(v,slots['gru'],8)for k,v in slots.items()if k!='gru'}
    np.testing.assert_equal(report['nonzero']['n'],N*7//8)
    success=all(report[k]['lower']>0 for k in ('all','nonzero'))
    a.co.save(H/'reports'/f'{root}_paired.npz',**slots)
    print(root,'GRU',metrics['gru']['primary'],'physics',metrics['physical']['primary'],
          'lower',report['all']['lower'],report['nonzero']['lower'],flush=True)
    return str(root),dict(n=N,passed=success,metrics=metrics,seed=byseed,groups=report,others=other,
             avg_5deg_full_preload=curves,times=temporal,inputs=a.hashfile(H/'data'/f'{root}.npz'))
def main():
    a.co.verify()
    with ProcessPoolExecutor(int(os.getenv('P1_CPU','16')))as pool:
        prepare(pool);versions=predict(pool)
    with ThreadPoolExecutor(4)as pool:scores=dict(pool.map(paired,ROOTS))
    result=dict(scope='P1D synthetic replication',hardware=False,sealed=False,code=digest(),source=versions,
                scores=scores,passed=all(r['passed']for r in scores.values()))
    a.safe_json(H/'reports'/'replicate.json',result)
    print('P1D DONE',result['passed'])
if __name__=='__main__':main()
