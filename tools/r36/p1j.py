"""Non-deployable P1J convex projection. One simplex per parent, all 30 coordinates together."""
import itertools,json
from pathlib import Path
import numpy as np
import common as co

D=co.RUN/'p1jo'
def project(a):
    # columns are candidate-minus-truth, mrad. Visit all relative interiors.
    n,d,k=a.shape
    best=np.full(n,np.inf)
    p=np.zeros((n,k))
    for m in range(1,k+1):
        for subset in itertools.combinations(range(k),m):
            b=a[:,:,subset]
            u=b[:,:,-1:]
            if m>1:
                diff=b[:,:,:-1]-u
                v=-np.linalg.pinv(diff,rcond=1.e-12)@u
                v=np.concatenate([v,1-v.sum(1,keepdims=True)],1)[:,:,0]
            else:v=np.ones((n,1))
            ok=(v>=-1.e-9).all(1)
            v=v.clip(0,1)
            v/=v.sum(1,keepdims=True)
            score=np.mean(((b@v[:,:,None])[:,:,0])**2,1)
            mask=ok&(score<best)
            best[mask]=score[mask]
            p[mask]=v[mask]@np.eye(k)[list(subset)]
    r=(a@p[:,:,None])[:,:,0]
    # KKT: the directional derivative to every vertex must be nonnegative.
    gap=best-(r[:,:,None]*a).mean(1).min(1)
    np.testing.assert_allclose(p.sum(1),1.)
    assert (gap<1.e-7*(1+best)).all() and (p>=0).all()
    return best**.5,float(gap.max())

def compare(y,w,gold):
    n=len(y)
    def effects(x):
        return 1000*(x[...,1:,:,3]-x[...,:1,:,3])
    a=(effects(y.astype(float))-effects(gold)[:,None]).reshape(n,5,30).transpose(0,2,1)
    graph=np.sqrt(np.mean(np.einsum('ndk,snk->snd',a,w)**2,2)).mean(0)
    floor,gap=project(a)
    pick=np.sqrt((a*a).mean(1)).min(1)
    assert np.all(graph>=floor-1.e-5) and np.all(pick>=floor-1.e-6)
    return dict(graph=float(graph.mean()),best_vertex=float(pick.mean()),best_mixture=float(floor.mean()),
                potential=float((graph-floor).mean()),max_kkt_gap=gap,parents=n,
                nonzero_floor_gt_01=int((floor>.1).sum()))
def main():
    co.verify();D.mkdir(exist_ok=True)
    tab={}
    summary=json.loads((co.TOP/'experiments/r36/p1i_results.json').read_text())
    for tag,r in summary['roots'].items():
        f=co.RUN/'p1h2'/'data'/(tag+'.npz')
        assert co.sha(f)==r['data']
        with np.load(f,allow_pickle=False)as q:
            for grid in ('original','expanded'):
                key=tag+'_'+grid
                path=co.RUN/'p1i'/(key+'.npz')
                with np.load(path,allow_pickle=False)as b:
                    assert b['sig'][-1]==r['data']
                    stats=dict(sha=co.sha(path),root=r['root'])
                    for y,a,m in [('y','truth','mean'),('a','aligned','source_time')]:
                        stats[a]=compare(b[y],b['graph'],q[a])
                        ref=r['metrics'][grid+'_graph'][m]
                        np.testing.assert_allclose(stats[a]['graph'],ref,rtol=1.e-5,atol=1.e-6)
                    tab[key]=stats
                    print(key,stats['truth'],stats['aligned']['best_mixture'],flush=True)
    co.write(D/'projection.json',dict(scope='P1J diagnostic only, uses truth, no training',code=co.sha(__file__),rows=tab))
if __name__=='__main__':main()
