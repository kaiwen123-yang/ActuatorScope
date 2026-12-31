"""Orthogonal split of common vs candidate-specific command errors on the same six slots."""
from mx_qyarena import GRID,key,FORE,name
from qx_stats import *
import os
def compute(out):
    totals=[];gap=0.
    for r,i in GRID:
        with np.load(verify(DIR/"qyarena"/key(r,i))/"sealed.npz")as v:
            pred=v["command"][i%6].transpose(1,0,2,3,4)[:,:,:6].astype(float)
        with np.load(verify(DIR/"qyarena"/name(r,i))/"truth.npz")as v:
            true=v["cmd"][:,:,:6]
        e=(pred[:,:,None]-true[None])*1000.
        assert e.shape==(7,3,4,6,39,6)
        common=e.mean(3,keepdims=True);specific=e-common
        ms=lambda a:np.square(a).mean(axis=tuple(range(1,a.ndim)))
        m,c,d=ms(e),ms(common),ms(specific)
        gap=max(gap,float(abs(m-c-d).max()))
        totals.append(np.stack((m,c,d),1))
    assert gap<1.e-10
    a=np.stack(totals);rows=[]
    for group,ix in panels():
        for k,z in zip(FORE,a[ix].mean(0)):
            rows.append(dict(group=group.replace("r31","r51").replace("r32","r52"),method=k,n=len(ix),
                total_mrad2=z[0],common_mrad2=z[1],specific_mrad2=z[2],common_fraction=z[1]/z[0],
                parent_rms_mrad=np.sqrt(a[ix,FORE.index(k),0]).mean()))
    export(out/"energies.csv",rows)
    result(dict(n=len(a),slots=6,residual=gap))
def plan():
    return {"split":Task("mx_qydecomp.py",files=receipt("qyarena")+("qx_stats.py","mx_qyarena.py"))}
if __name__=="__main__":compute(Path(os.environ["MX_OUT"]))
