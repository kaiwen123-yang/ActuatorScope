"""Post-hoc geometry of the learned motion increment. No optimization, training or replacement predictor."""
from pathlib import Path
import numpy as np
import json
from p1o_score import archive,batch,tr,D,co,m,ph,controls
from p1o_verify import effect as tensor_effect
def effect(y):return tensor_effect(y).reshape(len(y),30)
def detail(tag):
    d=m.read(tag,['truth'])
    true=effect(d['truth'])
    first,second=[ph.load(k,tag)for k in ('base','bend')]
    y,ctx,*_=controls(first,second)
    nominal=effect(y['best'])
    target=true-nominal
    result={}
    for k in ('joint','untied','nomemory','gru','attention','point','ssm','residual'):
        samples=[]
        for s in tr.SEEDS:
            with np.load(archive(batch.job(k,s=s)))as f:
                samples.append(effect(f[tag]))
        delta=np.stack(samples)-nominal
        start=float(np.mean(target**2))
        motion=float(np.mean(delta**2))
        align=float(np.mean(delta*target))
        final=float(np.mean((delta-target)**2))
        np.testing.assert_allclose(start+motion-2*align,final)
        # <= 0 means the signed increment points away from the required correction, averaged per parent.
        projection=np.mean(delta*target,axis=2).mean(0)
        parent0=np.sqrt((target**2).mean(1))
        parent1=np.sqrt(((delta-target)**2).mean(2)).mean(0)
        assert projection.shape==parent1.shape==parent0.shape==(1024,)
        with np.load(D/'scores'/('paired_'+tag+'.npz'))as known:
            np.testing.assert_allclose(parent0,known['best'],atol=1.e-7)
            np.testing.assert_allclose(parent1,known[k],atol=1.e-7)
        result[k]=dict(physics_mse=start,increment_mse=motion,twice_alignment=2*align,output_mse=final,
                       cosine=align/np.sqrt(start*motion),adverse=int((projection<=0).sum()),
                       worse=int((parent1>parent0+1e-6).sum()),lost_mrad=float((parent1-parent0).mean()))
    return dict(n=len(true),bend_won=int(ctx[:,8].sum()),scores=result)
if __name__=='__main__':
    co.verify()
    source=co.sha(D/'state'/'scored.json')
    results={k:detail(k)for k in m.TEST}
    co.write(D/'reports'/'geometry.json',dict(source=source,code=co.sha(__file__),roots=results))
    print('GEOMETRY',results['m7']['scores']['joint'],flush=True)
