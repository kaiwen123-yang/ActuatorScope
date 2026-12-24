"""Public offline inference entry. Simulation only, calibrated from one known reset and no future labels."""
from common import *
from dataclasses import dataclass
import torch as t
import engine26 as e, sense26 as s, jointnet as n, tether26 as w, validate26 as v
import reserve26 as j, dual26 as h, control26 as p

@dataclass
class World:
    simulator:e.Simulator
    delta:np.ndarray
    estimator:str
    seed:int

    @classmethod
    @t.inference_mode()
    def identify(cls,mass,q0,history,measurement,estimator="B",seed=3601,device="cpu"):
        """Known mass and initial equilibrium; 240 command rows, 24 angle/current snapshots."""
        verify()
        check(mass in s.a.LOADS and np.shape(q0)==(6,),"known simulated configuration")
        check(np.shape(history)==(s.T,6) and np.shape(measurement)==(24,6,2),"calibration view")
        check(all(np.isfinite(x).all() for x in (q0,history,measurement)),"invalid history")
        check(seed in SEEDS,"unknown seed")
        check(estimator in ("nominal","ls","irls","gn3","B","plain","random","B3","plain3"),"unknown estimator")
        sim=e.Simulator(mass,np.array(q0,dtype=float,copy=True))
        if estimator=="nominal":d=np.zeros(12)
        else:
            base,J=s.probe(sim,history,np.zeros(12))
            fields=dict(q=q0,mass=mass,history=history[8::10]-q0,observed=measurement,nominal=base,jac=J,
                        M=sim.nominal.mass0,gravity=sim.nominal.gravity)
            a={k:np.asarray(x)[None] for k,x in fields.items()}
            feat,mat,err,corr,first,robust=n.observations(a,"observed",device)
            if estimator in ("ls","gn3"):x=first
            elif estimator=="irls":x=robust
            else:
                model,(mu,sd)=n.model(estimator.removesuffix("3"),seed,device)
                x=model(((feat-mu)/sd).clamp(-8,8),mat,err,corr)
            d=x[0].clamp(-1.15,1.15).cpu().numpy().astype(float)*s.D
            if estimator.endswith("3"):d=v.nonlinear(sim,history,measurement,d)
        check(np.isfinite(d).all(),"identification")
        d.setflags(write=False)
        return cls(sim,d.reshape(2,6),estimator,seed)

    def trajectory(self,reference,axis,release=None):
        """Evaluate a planned reference in the common world; release cuts the line only."""
        check(np.shape(reference)==(w.T,6) and np.isfinite(reference).all(),"plan")
        check(np.shape(axis)==(3,) and abs(np.linalg.norm(axis)-1)<1e-8,"unit direction")
        check(release is None or 0<=release<=w.T,"release")
        return self.simulator.run(self.delta,reference,2,wire=np.r_[axis,w.KSPRING,w.DAMPING],release=release)

    def select(self,axis,root,parent,menu="team",reserve=True):
        """Return a predicted plan and both exit paths, or None. No hardware output."""
        check(menu in p.MENUS,"menu")
        check(np.shape(axis)==(3,) and abs(np.linalg.norm(axis)-1)<1e-8,"direction")
        commands,_,poses,levels=p.candidates(self.simulator,axis,root,parent)
        ids=(p.MENUS[menu][:,None]*9+np.arange(9)).flatten()
        y=np.zeros((len(commands),len(w.COLUMNS)));checked={}
        for index in ids:
            trace=self.trajectory(commands[index],axis)
            y[index]=w.evaluate(self.simulator,trace,axis)
        def sudden(index):
            if index not in checked:
                checked[index]=h.contingent(self.simulator,self.delta,commands[index],axis,2)
            return checked[index]
        i=j.select(y,p.MENUS[menu],sudden,reserve)
        if i<0:return None
        return dict(index=i,pose=poses[i//9].tolist(),level_N=levels[i%9],normal=y[i].tolist(),
            triggered=sudden(i).tolist(),queries=len(ids),exit_queries=len(checked))

def verify_examples():
    """Reconstruct choices using the single-instance API, then consult the stored actions."""
    t.set_num_threads(1)
    cases=[];diff=[]
    for i in (0,1,2,5,84):
        mass,q,axis,_,history,_=s.parent(j.SEED,i)
        with np.load(j.ROOT/"input.npz") as a:obs=a["obs"][i]
        model=World.identify(mass,q,history,obs)
        selected=model.select(axis,j.SEED,i)
        with np.load(j.ROOT/"input.npz") as a:diff.append(float(abs(a["B_3601"][i]-model.delta.flatten()).max()))
        with np.load(j.ROOT/f"{i:03d}.npz") as a:
            known=int(a["selected_B_3601"][2,1])
            check(known==selected["index"],"replayed choice")
            actual=a["B_3601"][2,1]
        cases.append(dict(id=i,plan=known,predicted=selected["normal"][0],measured=actual[0,0],
             passed=bool(w.feasible(actual).all()),exits=selected["exit_queries"]))
    print("CPU isolated API",cases,max(diff),flush=True)
    report("e26api",examples=cases,max_parameter_difference=max(diff),seed=3601)
if __name__=="__main__":verify_examples()
