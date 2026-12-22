"""Paired support check with unchanged estimators. P1I synthetic development only."""
import json,time,sys,os
from pathlib import Path
import numpy as np,torch as t
import p1h_score as s
from p1h_score import net,p,H,h,b,g
OUT=p.co.RUN/'p1i'
OUT.mkdir(exist_ok=True)
ROOTS={'id3':394012,'id4':394013,'ood3':394014,'ood4':394015}
CANDIDATES={'original':(0.,.15,.30,.45,.60),'expanded':(0.,.20,.40,.60,.80)}
def signature():
    return [*s.source(),p.co.sha(__file__),p.co.sha(p.co.TOP/'experiments/r36/p1i_plan.md')]
def prepare():
    for tag,seed in ROOTS.items():
        h.SPLITS[tag]=(seed,1024)
        h.generate(tag)
def controls(x,prior,models):
    data=s.weights(x,prior,models)
    return {k:v for k,v in data.items()if k in ['graph','best','soft','gru','ordinary','point','instant','wrong','single']}
@t.inference_mode()
def both(tag,models):
    d=h.get(tag);vis=b.visible(d);plans=d['plans']
    store={}
    original=h.ETA
    assert original==CANDIDATES['original']
    for family,grid in CANDIDATES.items():
        target=OUT/f'{tag}_{family}.npz'
        if not target.exists():
            # Only the assumed mechanism coordinate varies. Never change a checkpoint or a teacher.
            h.ETA=grid
            try:
                runs=[]
                for i in (0,512):
                    past={k:v[i:i+512]for k,v in vis.items()}
                    u=h.fit(past)
                    ans=h.propagate(past,plans[i:i+512],u)
                    x,cost=net.features(past,{k:ans[k]for k in ('theta','history','cost')})
                    w=controls(x,cost,models)
                    runs.append({**{k:v[None]if v.ndim==2 else v for k,v in w.items()},
                                 'y':ans['physical'].cpu().numpy(),'a':ans['aligned'].cpu().numpy()})
                saved={k:np.concatenate([m[k]for m in runs],0 if k in ('y','a')else 1)for k in runs[0]}
                p.co.save(target,**saved,grid=grid,sig=np.array([*signature(),p.co.sha(h.datafile(tag))]))
            finally:h.ETA=original
        with np.load(target,allow_pickle=False) as r:
            np.testing.assert_array_equal(r['sig'],[*signature(),p.co.sha(h.datafile(tag))])
            np.testing.assert_array_equal(r['grid'],grid)
            data={k:r[k] for k in r.files}
        y=data.pop('y');a=data.pop('a')
        assert np.isfinite(y).all() and np.isfinite(a).all()
        np.testing.assert_array_equal(y[:,:,1,:2],y[:,:,3,:2])
        if family=='original':first=y[:,0].copy()
        else:np.testing.assert_array_equal(y[:,0],first)
        for m,z in data.items():
            if m in ('sig','grid'):continue
            samples=[];extra=[]
            for w in z:
                np.testing.assert_allclose(w.sum(1),1.,atol=1e-6)
                pred=s.avg(w,y)
                samples.append(g.metric(d['truth'],pred))
                extra.append(g.metric(d['aligned'],s.avg(w,a))['primary'])
            key=family+'_'+m
            pooled=np.stack([row['primary']for row in samples]).mean(0)
            store[key]=(pooled,dict(mean=float(pooled.mean()),tail5=float(np.sort(pooled)[-52:].mean()),
                    source_time=float(np.mean(extra)),edge_mass=float(z[:,:,-1].mean()),
                    seed_means=[float(k['primary'].mean())for k in samples],
                    by_time=np.mean([k['by_time']for k in samples],(0,1)).tolist(),
                    encoder_mrad=float(np.mean([k['encoder_mrad']for k in samples])),
                    shaft_Nm=float(np.mean([k['shaft_Nm']for k in samples]))))
        print(tag,family,store[family+'_graph'][1]['mean'],flush=True)
    keys=('original_graph','expanded_best','expanded_soft','expanded_gru','expanded_ordinary')
    diffs={k:g.diff(store[k][0],store['expanded_graph'][0],10)for k in keys}
    p.co.save(OUT/(tag+'_paired.npz'),**{k:u[0]for k,u in store.items()})
    return dict(root=ROOTS[tag],n=len(d['truth']),metrics={k:u[1]for k,u in store.items()},
            comparisons=diffs,passed=all(v['lower']>0 for v in diffs.values()),
            data=p.co.sha(h.datafile(tag)))
def main():
    p.co.verify()
    prepare()
    net.setup(4311)
    models={(k,seed):net.load(k,seed)[0] for k in net.MODES for seed in net.SEEDS}
    result={tag:both(tag,models)for tag in ROOTS}
    p.co.write(OUT/'scores.json',dict(scope='P1I synthetic support test',hardware=False,sealed=False,
              code=signature(),grids=CANDIDATES,roots=result,
              passed=all(result[tag]['passed']for tag in ('ood3','ood4'))))
    print('P1I DONE')
if __name__=='__main__':main()
