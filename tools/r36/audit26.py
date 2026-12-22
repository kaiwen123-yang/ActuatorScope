"""Offline E26 timings, constrained-candidate diagnostics and step-size audit. No device API."""
from common import *
import score26 as r, engine26 as e, control26 as p, sense26 as s, jointnet as n, tether26 as w
import validate26 as v, replica26 as f, long26, drop26
import torch as t
import sys
from concurrent.futures import ProcessPoolExecutor

def profile():
    verify();n.setup(3601)
    raw=s.data("dev");qraw=n.select(raw,"clean")
    table={};diff=[]
    for size in (1,96):
        ref={}
        for device in ("cpu","cuda"):
            sync=(lambda:None) if device=="cpu" else t.cuda.synchronize
            nets={k:n.model(k,3601,device) for k in ("plain","B","random")}
            batch={k:t.tensor(x[:size],dtype=t.float32,device=device) for k,x in qraw.items()}
            rows={k:[] for k in (*nets,"fixed")}
            rng=np.random.default_rng(368214)
            with t.inference_mode():
                for j in range(-4,31):
                    for key in rng.permutation(list(rows)).tolist():
                        sync();start=time.perf_counter_ns()
                        feat,J,err,M,init,r0=n.observations(batch,"clean",device)
                        if key=="fixed":ans=r0.clamp(-1.15,1.15)
                        else:
                            net,(mu,sd)=nets[key]
                            ans=net(((feat-mu)/sd).clamp(-8,8),J,err,M)
                        sync();elapsed=(time.perf_counter_ns()-start)*1.e-6
                        if j>=0:rows[key].append(elapsed)
                        if j==0:
                            if device=="cpu":ref[key]=ans.cpu().numpy()
                            else:diff.append(float(np.max(abs(ref[key]-ans.cpu().numpy()))))
            table[f"{device}_{size}"]={k:np.percentile(value,[50,95]).tolist() for k,value in rows.items()}
            print(size,device,table[f"{device}_{size}"],flush=True)
    runs=[]
    for i in range(9):
        mass,q,axis,teacher,hist,_=s.parent(p.ROOTS["clean"],i)
        sim=e.Simulator(mass,q)
        with np.load(p.ROOT/"est_clean.npz") as a:
            x=a["B_3601"][i].reshape(2,6)
            start=time.perf_counter()
            s.probe(sim,hist,np.zeros(12));jac=time.perf_counter()
            v.nonlinear(sim,hist,a["obs"][i],a["ls"][i]);extra=time.perf_counter()
            poses,levels=w.make_menu(sim,axis,p.ROOTS["clean"],i)
            cmds=np.array([w.schedule(sim,poses[j],axis,F)[0] for j in w.TEAM for F in levels])
            menu=time.perf_counter()
            for cmd in cmds:w.run(sim,x,cmd,axis,2)
            done=time.perf_counter()
            if i:runs.append(np.diff([start,jac,extra,menu,done])*1000)
    report("e26time",percentiles=[50,95],net_wall_ms=table,head_output_gap=max(diff),torch=t.__version__,
       phases=["common_jacobian","additional_GN2","geometry_and_54_plans","54_full_rollouts"],
       wall_ms=np.percentile(runs,[50,95],axis=0).tolist(),cpu_runs=len(runs),gpu=t.cuda.get_device_name(0))

def check_trial(job):
    tag,i=job
    mass,q,axis,d,hist,_=s.parent(p.ROOTS[tag],i)
    sim=e.Simulator(mass,q)
    with p.read(tag,i) as a:
        cmds,geom,poses,levels=p.candidates(sim,axis,p.ROOTS[tag],i)
        np.testing.assert_allclose(poses,a["poses"],atol=1.e-11)
        chosen={r.decision(a,menu,name,seed,.02)[0] for menu in p.MENUS.values()
                      for name in ("B","plain","gn3") for seed in SEEDS}
        results={}
        for idx in sorted(chosen):
            if idx<0:continue
            old=a["actual"].reshape(-1,17)[idx]
            fine=w.run(sim,d,cmds[idx],axis,8)
            delta=np.abs(fine-old)
            results[idx]=[delta[0],delta[7],delta[8],delta[13],int(w.feasible(fine)!=w.feasible(old))]
        out=[len(results),*np.max(list(results.values()),axis=0)]
        longgap=None
        if i in (4,39):
            k=r.decision(a,w.TEAM,"B",3601,.02)[0]
            h=cmds[k]
            wire=np.r_[axis,w.KSPRING,w.DAMPING]
            long=np.vstack([h[:3100],np.repeat(h[3099:3100],8000,0),h[3100:]])
            runs=[]
            for sub in (4,8):
                y=sim.run(d,long,sub,wire=wire)
                tension=y[1100:11100,45]
                slide=np.convolve(tension,np.ones(20)/20,mode="valid")
                lateral=y[:,42:45]-sim.nominal.tip0
                lateral=np.linalg.norm(lateral-(lateral@axis)[:,None]*axis,axis=1)
                runs.append([float(slide.min()),float(tension.max()),float(lateral.max()*1000),
                    float(abs(y[:,24:30]/s.a.IMAX).max()),float(abs(y[:,30:36]/s.a.CAP).max()),
                    float(np.linalg.norm(y[11100:,18:24],axis=1).max()),float(np.argmax(lateral)*.001)])
            longgap=runs
    return tag,i,out,longgap

def verify_steps():
    e.compile_engine()
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",3))) as pool:
        runs=list(pool.map(check_trial,[(tag,i) for tag in p.ROOTS for i in sorted({*range(12),39,71})]))
    z=np.array([v[2] for v in runs])
    report("e26step",parents=len(runs),unique_plans=int(z[:,0].sum()),max_diff=z[:,1:5].max(0).tolist(),
           changed=int(z[:,-1].sum()),long={f"{k}_{i}":v for k,i,_,v in runs if v is not None},
           long_columns=["held_N","peak_N","lateral_mm","max_current_fraction","max_torque_fraction","exit_speed","time_max_lateral"])
if __name__=="__main__":
    verify()
    if sys.argv[1]=="profile":profile()
    else:verify_steps()
