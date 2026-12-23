"""Post hoc: separate changing physical paths from changing posterior weights in paired preloads."""
from pathlib import Path
import numpy as np
from p1r_score import co,A,C,D,d
def rms(x):return float(C.rms(x).mean())
def one(tag):
    _,b,u,rx,h,cost=A.view(tag)
    w=A.posterior(cost)
    v=C.effects(b['plan'][:,:,2])
    mid=(v[1::2]+v[::2])/2
    weights=w[:,-1]
    change=weights[1::2]-weights[::2]
    weightmean=(weights[1::2]+weights[::2])/2.
    path=((v[1::2]-v[::2])*weightmean[:,:,None,None]).sum(1)
    quality=(mid*change[:,:,None,None]).sum(1)
    result=(v*weights[:,:,None,None]).sum(1)
    total=result[1::2]-result[::2]
    np.testing.assert_allclose(path+quality,total,rtol=1e-5,atol=3e-5)
    true=C.effects(d.load(tag,['truth'])['truth'][:,2])
    y=true[1::2]-true[::2]
    contribution=total-y
    locked=path-y
    cross=float((quality*locked).mean()*2)
    np.testing.assert_allclose((contribution**2).mean(),(quality**2).mean()+(locked**2).mean()+cross)
    return dict(n=len(path),truth=rms(y),same_mass_error=rms(locked),soft_error=rms(contribution),
         difference_due_to_mass=rms(quality),due_to_paths=rms(path),cross_mrad2=cross,
         total_mse=float((contribution**2).mean()),same_mass_mse=float((locked**2).mean()),
         share_worse=int((C.rms(contribution)>C.rms(locked)).sum()),
         mass_gap=[float(abs(w[1::2,k]-w[::2,k]).sum(1).mean())for k in (-6,-1)])
if __name__=='__main__':
    co.verify()
    r={tag:one(tag)for tag in ('rest24','rest60','up','down')}
    co.write(D/'reports'/'attribution.json',dict(source=[co.sha(__file__),*A.signature()],scope='paired oracle decomposition only, mean paired weights are not deployable',rows=r))
    print(r)
