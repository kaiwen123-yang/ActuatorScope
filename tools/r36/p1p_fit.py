"""Two independent physical families. The held-back suffix does not enter the early fit."""
import time,sys,json,fcntl
import numpy as np
import torch as t
import p1p_data as data
import p1o_physics as ph
from p1p_data import co,D
from p1h_bank import T,p
K=28
def sig(kind):return [co.sha(__file__),*data.sign(),*ph.signature(kind)]
def path(kind,tag):return D/kind/(tag+'.npz')
def load(kind,tag):
    f=path(kind,tag);meta=json.loads(f.with_suffix('.json').read_text())
    assert meta['src']==sig(kind) and meta['sha']==co.sha(f) and meta['raw']==co.sha(data.label(tag))
    with np.load(f,allow_pickle=False)as q:return {k:q[k]for k in q.files}
def prefix(vis):
    assert set(vis)=={'commands','valid','rx'}
    v={k:a.copy()for k,a in vis.items()}
    for a in v.values():a[:,K:]=0
    return v
def fit_early(vis):
    v=prefix(vis)
    z=ph.h.fit(v)
    past=T(v['commands']);rx=T(v['rx']);mask=T(v['valid'])
    a=ph.h.physical(z,T(ph.BASIC)[None])
    y=p.simulate(a,past,sub=4)[0]
    s=ph.h.r.rloss((y-rx[:,None])*mask[:,None])
    idx=t.arange(len(z),device=z.device)
    return a[idx,s.argmin(1)][:,None].contiguous(),s.min(1).values
@t.inference_mode()
def compute(vis,plans,probe=False):
    # An open-loop replay of each actual command after frame 28. No retrospective fit to frames 29..48.
    early,loss=fit_early(vis)
    if probe:
        suffix={k:v.copy()for k,v in vis.items()}
        for a in suffix.values():a[:,K:]*=-2
        for a,b in zip((early,loss),fit_early(suffix)):t.testing.assert_close(a,b,atol=0,rtol=0)
    held=p.simulate(early,T(vis['commands']),sub=4)[0][:,0]
    z=ph.h.fit(vis)
    out=ph.h.propagate(vis,plans,z)
    i=t.arange(len(z),device=z.device)
    best=out['cost'].argmin(1)
    arrays={k:out[k]for k in ('theta','cost','physical','wide')}
    arrays.update(replay=out['history'][i,best,:,:3],early=held,first_cost=loss,first_par=early[:,0])
    if probe:
        alt=plans.copy();alt[:,:,5:]*=-1.
        rep=ph.h.propagate(vis,alt,z)
        for k in ('cost','history','theta'):t.testing.assert_close(out[k],rep[k],atol=0,rtol=0)
        t.testing.assert_close(out['physical'][:,:,:,:5],rep['physical'][:,:,:,:5],atol=0,rtol=0)
    return {k:v.cpu().numpy() for k,v in arrays.items()}
def main(kind):
    co.verify()
    with (D/'state'/('fit_'+kind+'.lock')).open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ph.init(kind)
        for tag in data.ORDER:
            f=path(kind,tag)
            if f.with_suffix('.json').exists():load(kind,tag);continue
            z=data.read(tag,['commands','valid','rx','plans'])
            v=z.pop('plans')
            assert len(v)%512==0
            tic=time.monotonic()
            parts=[compute({k:a[i:i+512]for k,a in z.items()},v[i:i+512],tag=='pilot')
                   for i in range(0,len(v),512)]
            arrays={k:np.concatenate([r[k]for r in parts])for k in parts[0]}
            assert all(np.isfinite(a).all() for a in arrays.values())
            np.testing.assert_array_equal(arrays['physical'][:,:,1,:2],arrays['physical'][:,:,3,:2])
            co.save(f,**arrays)
            co.write(f.with_suffix('.json'),dict(src=sig(kind),sha=co.sha(f),raw=co.sha(data.label(tag))))
            print('OK',kind,tag,len(v),round(time.monotonic()-tic,2),flush=True)
        co.write(D/'state'/(kind+'.json'),dict(src=sig(kind),files={k:co.sha(path(kind,k))for k in data.ORDER}))
if __name__=='__main__':main(sys.argv[1])
