"""Paired posture audit at one common quasistatic force. No new plan selection."""
from common import *
import control26 as p, score26 as r, tether26 as w, engine26 as e, sense26 as s
from concurrent.futures import ProcessPoolExecutor

def check_case(job):
    tag,i=job
    mass,q,n,d,_,_=s.parent(p.ROOTS[tag],i)
    sim=e.Simulator(mass,q)
    pos=sim.nominal.tip0
    out={}
    with p.read(tag,i) as a:
        target=float(a["levels"][2])
        z=pos-n*(target/w.KSPRING)
        for label,menu in p.MENUS.items():
            entries=[]
            for seed in SEEDS:
                index=r.decision(a,menu,"B",seed,.02)[0]
                check(index>=0,"no selected posture")
                pose=a["poses"][index//9]
                loaded,lim,J,g,err=w.fixpoint(sim,pose,z,n)
                moment=J.T@n
                tau=g-moment*target
                util=abs(tau)/s.a.CAP
                bound=np.max(abs(moment)/s.a.CAP)
                keep=((loaded>=sim.model.jnt_range[:,0])&(loaded<=sim.model.jnt_range[:,1])).all()
                entries.append(np.r_[target,err,keep,np.linalg.norm(pose-q),bound,util.max(),util.argmax(),lim,
                                   moment,g,tau,util])
            out[label]=np.stack(entries)
    return out

def main():
    verify();e.compile_engine()
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",3))) as pool:
        rows=list(pool.map(check_case,[(mode,i) for mode in p.ROOTS for i in range(p.N)]))
    result={}
    for j,mode in enumerate(p.ROOTS):
        data={k:np.stack([z[k] for z in rows[j*p.N:(j+1)*p.N]]) for k in p.MENUS}
        valid=np.stack([(v[:,:,1]<=1e-5)&(v[:,:,2]>0) for v in data.values()]).all((0,2))
        check(valid.any(),"geometry")
        tab={}
        for k,a in data.items():
            x=a[valid]
            tab[k]=dict(force_N=x[:,:,0].mean(),pre_angle_norm=x[:,:,3].mean(),weighted_arm=x[:,:,4].mean(),
                 utilization=x[:,:,5].mean(),bottleneck=np.bincount(x[:,:,6].astype(int).flatten(),minlength=6).tolist(),
                 static_bound_N=x[:,:,7].mean(),axis_usage=x[:,:,26:32].mean((0,1)).tolist())
        effects={}
        for key in ("fixed","line"):
            v=data[key][valid];x=data["team"][valid]
            gain=(v[:,:,5]-x[:,:,5]).mean(1)
            draws=np.random.default_rng(368441).integers(0,len(gain),(10000,len(gain)))
            effects[key]=dict(gain=gain.mean(),ci=np.quantile(gain[draws].mean(1),[.025,.975]).tolist(),
                   better=int((gain>1.e-7).sum()),worse=int((gain< -1.e-7).sum()),
                   bottleneck_change=(v[:,:,6]!=x[:,:,6]).mean(),
                   any_joint_up=(x[:,:,26:32]>v[:,:,26:32]+1.e-7).any(2).mean())
        result[mode]=dict(n=int(valid.sum()),omitted=np.where(~valid)[0].tolist(),table=tab,effects=effects)
        save(e.ROOT/f"paired_geom_{mode}.npz",valid=valid,**data)
    report("e26geom",groups=result,roots=p.ROOTS)
if __name__=="__main__":main()
