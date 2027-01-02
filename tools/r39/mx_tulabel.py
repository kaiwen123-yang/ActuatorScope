"""Label generation only. The network never receives these simulator coordinates."""
from mx_trdata import DIR,TOP,verify,Task,dep,result,export,Path,np,plant,material,hidden_profile,GROUPS,os,sys,json
from mx_trfit import SOURCE
from tl_plant import SEEN,UNSEEN,TASKS,system
from dx_plant import BASE
from dx_classic import DAMP
from dx_rate import model_vector,Geometry
SPLITS=tuple(GROUPS)
def population(split):
    return [(r,i)for r,n in GROUPS[split] for i in range(n)]
def labels(r,i,split):
    """Generate a common target after the change at 100 ms, with one mass label solely for braking."""
    q,_,delta=plant.sample(r,i)
    rng=np.random.default_rng([r,i,86401])
    mass=rng.uniform(.14,.52)
    rng.choice([350,450,600]);rng.uniform(570.,1220.);rng.choice([-1.,1.])
    shift=rng.uniform(.10,.235)*rng.uniform(.85,1.15,6)
    fam=UNSEEN if split=="dev"else SEEN
    shape=fam[i%len(fam)]
    p,delay=hidden_profile(r,i,shape)
    gain0=np.stack([1.-shift,1.+shift])
    z=np.zeros((2,67));z[:,0]=(mass-.39)/.21
    z[:,1:7]=((1.+delta[0])*gain0-1.)/.18
    z[:,7:13]=delta[1]/.30
    z[:,13:19]=(p[0]-1.)/.13
    z[:,19:25]=(p[1]-1.)/.24
    z[:,25:31]=(delay-BASE-2.)/2.
    z[:,31:37]=(p[2]-115.)/53.
    z[:,37:43]=(p[3]/DAMP-1.)/.45
    z[:,43:49]=(p[4]-.003)/.0014
    # No limit is an inactive label. It does not mean a physical limit at the maximum allowed rate.
    z[:,49:55]=(np.where(p[5]>0.,p[5],2.55)-1.40)/1.15
    z[:,55:61]=p[6]/.0009-1.
    z[:,61:67]=p[7]/.40
    return z,shape
def verify_sim(r,i,s,z,shape):
    peak=0.
    for h in (0,1):
        for task in TASKS:
            tr,pr,gain=material(r,i,task,h,s)
            sys=system(tr,pr,r,i,2);args=sys.args[0].copy()
            args[30:36]*=gain
            p=model_vector(Geometry(tr.q0),z[h],2)
            # Shape law and mass occupy different positions between simulation and reduced forecasting.
            assert pr==shape
            diffs=[abs(args[:78]-p[:78]).max(),abs(p[78:84]-hidden_profile(r,i,shape)[1]).max(),
                   abs((p[108]if task=="brake"else 0.)-args[96]),abs(p[115:127]-args[84:96]).max()]
            if shape!="memory":diffs.append(abs(p[109:115]-args[78:84]).max())
            peak=max(peak,*diffs)
    assert peak<1.e-9,peak
    plant.robot.cache_clear();return peak
def write(out,lim=None):
    rows=[];peak=0.
    for s in SPLITS:
        pop=population(s)[:lim]
        z=[]
        checked=0
        for r,i in pop:
            v,shape=labels(r,i,s)
            if i<4 or i in (15,61,94):
                peak=max(peak,verify_sim(r,i,s,v,shape));checked+=8
            z.append(v)
        a=np.stack(z)
        assert a.shape==(len(pop),2,67)and np.isfinite(a).all()
        rows.append(dict(group=s,parents=len(pop),validated_worlds=checked,
          gmax=abs(a[:,:,1:7]).max(),shape_max=abs(a[:,:,49:]).max()))
        if out is not None:np.savez(out/(s+".npz"),z=a.astype("f"),parents=np.array(pop))
    if out is None:return rows,peak
    export(out/"labels.csv",rows)
    result(dict(rows=rows,gap=peak))
def plan():
    f=SOURCE+("dx_rate.py","dx_classic.py","dx_plant.py",TOP/"experiments/r39/tu_design.md",DIR/"trgrade/summary/done.json")
    return {"summary":Task("mx_tulabel.py",files=f)}
if __name__=="__main__":write(Path(os.environ["MX_OUT"]))
