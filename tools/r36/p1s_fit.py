"""Initial calibration and choice of reference. No branch or teacher input."""
import sys,json,fcntl,subprocess as sp,time
import numpy as np
import p1r_fit as legacy
import p1s_data as d
from p1s_data import co,D
def sign():return [co.sha(__file__),*d.sign(),*legacy.signature('base'),*legacy.signature('bend')]
def path(kind,tag):return D/kind/(tag+'.npz')
def load(kind,tag):
    f=path(kind,tag)
    rec=json.loads(f.with_suffix('.json').read_text())
    assert rec['source']==sign()and rec['sha']==co.sha(f)and rec['raw']==co.sha(d.path(tag))
    with np.load(f)as box:return {k:box[k]for k in box.files}
def pick(tag):
    a,b=[load(kind,tag)for kind in ('base','bend')]
    which=(a['score']>b['score']).astype(int)
    r={k:np.where(which.reshape((len(which),)+(1,)*(v.ndim-1)),b[k],v)for k,v in a.items()}
    c=np.column_stack([2*r['coordinates']-1,r['par'][:,0,8],which,np.log1p(r['score'])]).astype('f')
    return which,r['par'],r['mass'],c
def main(kind,follow):
    co.verify()
    with (D/'state'/('fit_'+kind+'.lock')).open('a')as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        legacy.ph.init(kind)
        for tag in d.ORDER:
            f=path(kind,tag)
            if f.with_suffix('.json').exists():load(kind,tag);continue
            ready=d.path(tag).with_suffix('.json')
            while follow and not ready.exists():
                if sp.run(['tmux','has-session','-t','as-p1sgen'],capture_output=True).returncode and not ready.exists():raise RuntimeError(tag)
                time.sleep(2)
            view={k:r[:,:48]for k,r in d.read(tag,['commands','rx']).items()}
            parts=[legacy.estimate({k:v[i:i+512]for k,v in view.items()})for i in range(0,len(view['rx']),512)]
            out={k:np.concatenate([r[k].cpu().numpy()for r in parts])for k in parts[0]}
            assert all(np.isfinite(x).all()for x in out.values())
            np.testing.assert_allclose(out['mass'].sum(1),1.,atol=1.e-6)
            co.save(f,**out)
            co.write(f.with_suffix('.json'),dict(source=sign(),sha=co.sha(f),raw=co.sha(d.path(tag))))
            print(kind,tag,len(view['rx']),flush=True)
        co.write(D/'state'/(kind+'.json'),dict(source=sign(),files={k:co.sha(path(kind,k))for k in d.ORDER}))
if __name__=='__main__':main(sys.argv[1],'follow'in sys.argv)
