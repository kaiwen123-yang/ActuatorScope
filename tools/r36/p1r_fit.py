"""Initial physics calibration uses only 48 old command / packet pairs. Independent family workers."""
import json,fcntl,sys,time,subprocess as sp
import numpy as np,torch as t
import p1r_data as d
import p1o_physics as ph
from p1r_data import co,D
from p1h_bank import T
def signature(kind):return [co.sha(__file__),*d.sign(),*ph.signature(kind)]
def path(kind,tag):return D/kind/(tag+'.npz')
def load(kind,tag):
    f=path(kind,tag);meta=json.loads(f.with_suffix('.json').read_text())
    assert meta['src']==signature(kind)and meta['sha']==co.sha(f)and meta['raw']==co.sha(d.path(tag))
    with np.load(f)as v:return {k:v[k]for k in v.files}
@t.inference_mode()
def estimate(view):
    assert set(view)=={'commands','rx'}and view['commands'].shape[1]==48 and view['rx'].shape[1:]==(48,3)
    z=ph.h.fit(dict(**view,valid=np.ones_like(view['rx'])))
    params=ph.h.physical(z,T(ph.BASIC)[None])
    h=ph.p.simulate(params,T(view['commands']),sub=4)[0]
    loss=ph.h.r.rloss(h-T(view['rx'])[:,None])
    I=t.arange(len(z),device=z.device);j=loss.argmin(1)
    chosen=z[I,j]
    a,pn,pw=ph.h.r.clock(chosen[:,None])
    a[:,:,8]=T(ph.BASIC)[j,None]
    return dict(coordinates=chosen,par=a,mass=pn[:,0],score=loss[I,j])
def run(kind):
    co.verify()
    with (D/'state'/('cal_'+kind+'.lock')).open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ph.init(kind)
        for tag in d.ORDER:
            f=path(kind,tag)
            if f.with_suffix('.json').exists():load(kind,tag);continue
            view={k:v[:,:48]for k,v in d.load(tag,['commands','rx']).items()}
            rows=[estimate({k:v[i:i+512]for k,v in view.items()})for i in range(0,len(view['rx']),512)]
            result={k:t.cat([r[k]for r in rows]).cpu().numpy()for k in rows[0]}
            assert all(np.isfinite(a).all()for a in result.values())
            np.testing.assert_allclose(result['mass'].sum(1),1.,atol=1.e-6)
            co.save(f,**result);co.write(f.with_suffix('.json'),dict(sha=co.sha(f),src=signature(kind),raw=co.sha(d.path(tag))))
            print('CALIBRATED',kind,tag,flush=True)
        co.write(D/'state'/(kind+'.json'),dict(sig=signature(kind),files={k:co.sha(path(kind,k))for k in d.ORDER}))
if __name__=='__main__':run(sys.argv[1])
