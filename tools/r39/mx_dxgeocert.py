"""Tighten the diagnostic bound and distinguish peak versus whole-trajectory RMS constraints."""
from dx_geocert import *
import scipy

def replay(j0,out):
    ids=(j0,j0+C_BLOCK)
    items=[]
    for first in ids:
        p=verify(DIR/"dxgeometry"/f"p{first}")
        previous=np.load(p/"geometry.npz")["results"]
        for i in range(first,first+C_BLOCK):
            frames,z,j=common_task(C_SEED,i,C_DRIVER[i%2],C_MATERIALS[:2])
            for m,tr in enumerate(frames):
                current=[]
                for a,(name,index)in enumerate(BASE_MODES):
                    v,r=integrate_servo(tr,z,j,{},name,SETTINGS[index],save_all=True)
                    current.append(compute_geometry(tr,r[0],previous[2*(i-first)+m,a]))
                items.append(current)
            plant.robot.cache_clear()
    y=np.asarray(items)
    assert np.isfinite(y).all()
    save(out/"cert.npz",y=y)
    result(dict(first=j0,n=len(items)))

def summarize(out):
    yy=np.concatenate([np.load(dep(f"p{j}")/"cert.npz")["y"]for j in range(0,C_N,2*C_BLOCK)])
    rows=[];pairs=[]
    assert yy.shape==(C_N*2,2,len(SCENES),7)
    for j,(kind,idx)in enumerate(BASE_MODES):
        full=yy[:,j,SCENES.index("full")]
        for k,method in enumerate(SCENES):
            x=yy[:,j,k]
            rows.append(dict(reference=kind,index=idx,mode=method,n=C_N,conditions=len(x),
                   lower_gain_N=x[:,0].mean(),upper_gain_N=x[:,1].mean(),median_N=np.median(x[:,0]),
                   max_gap_N=x[:,2].max(),gaps_over_1e5=int((x[:,2]>1.e-5).sum()),
                   primal_over_001=int((x[:,0]>.01).sum()),dual_over_001=int((x[:,1]>.01).sum()),
                   solver_unsuccessful=int(x[:,3].sum()),peak_delta_Nm=x[:,5].max(),
                   squared_rms_delta_Nm2=x[:,6].max()))
            if method=="full":continue
            a=(x[:,0]-full[:,0]).reshape(C_N,2).mean(1)
            pad=student.ppf(1.-.025/12,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
            pairs.append(dict(reference=kind,mode=method,n=C_N,minus_full_N=a.mean(),lo=a.mean()-pad,hi=a.mean()+pad))
    export(out/"bounds.csv",rows);export(out/"contrasts.csv",pairs)
    result(dict(scipy=scipy.__version__,parents=C_N,n=int(np.prod(yy.shape[:-1])),max_gap=float(yy[...,2].max()),
        max_full_gap=float(yy[:,:,SCENES.index("full"),2].max()),stages=SCENES))
def plan():
    verify_graph("dxgeometry",True)
    jobs={f"p{i}":Task("mx_dxgeocert.py",(i,),files=CERT_F)for i in range(0,C_N,2*C_BLOCK)}
    jobs["summary"]=Task("mx_dxgeocert.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    ask=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if ask=="summary":summarize(out)
    else:replay(int(ask),out)
