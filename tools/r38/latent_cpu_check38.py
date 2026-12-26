"""Independent CPU increments, selected features and action equivalence on known synthetic pilots."""
from pathlib import Path
import numpy as np
import torch as t
from core38 import D,SEEDS,read,write,signed,sha,SRC,checked
import latent_cpu38 as cpu
import latent_predict38 as net
import latent_planner38 as p
import latent_risk_run38 as risk
from latent_data38 import N
from firmware38 import X
from base37 import SCALE


def version():
    return dict(source=signed(cpu.__file__,cpu.api.__file__,cpu.api.base.__file__,
          SRC/"latent38.cu",SRC/"latent_observer38.py"),algorithms=p.code(),policy=sha(risk.ROOT/"selected.json"),
          checkpoints={str(seed):p.signature("belief",seed) for seed in SEEDS},
          detectors=sha(risk.ROOT/"fitted.json"))


@t.inference_mode()
def check():
    cpu_nets,heads=cpu.weights()
    net.setup()
    gpu=net.network("belief",6101)
    models=risk.fit.fetch()
    result=[]
    for tag in ("pilot","pilot_shift"):
        v=p.old.visible(tag,24)
        fit={k:b for k,b in v.items() if k.startswith("fit_")}
        h=checked(tag,"physics",net.FIELDS)
        x=cpu.ob.signals(v["cmd"],v["packet"],{k:b[:24] for k,b in h.items()})
        live=[]
        signals=[]
        for j in range(24):
            a,raw=cpu.construct(cpu_nets[6101],v,j,2,112)
            signals.append(raw)
            live.append(a)
        ctx=np.stack(signals)
        cpu_state=tuple(t.cat([b.state[i]for b in live]) for i in range(3))
        # Conditionally compare initial physical estimates using a common history and weight.
        print("features",tag,abs(ctx-x).max(),np.mean(abs(ctx-x)>0),flush=True)
        snap=p.Snapshot("belief",gpu,v["cmd"],v["packet"],fit)
        mass,latent,_=snap.state
        diff=abs(latent.cpu()-cpu_state[1])
        scales=cpu_nets[6101].units
        stat_err=float((diff/scales).amax())
        mass_err=float((mass.cpu()-cpu_state[0]).abs().max())
        print("state",stat_err,mass_err,flush=True)
        # Isolate feature ordering and the gate from the two propagation implementations.
        for lag in (4,1):
            name=cpu.profiles()[str(lag)]
            ref=v["ref"][:,:20]
            initial=np.zeros_like(ref)
            panel=p.features(snap,ref,initial,lag,"mean_dir","native",True)
            a,b=risk.ranks(models,snap,panel,initial,ref,lag)
            chosen=a[:,risk.OPTIONS.index(name)]
            ids=b[:,risk.OPTIONS.index(name),0].astype(int)
            proposals,gain,sample,w,grid,gw,path=panel
            columns=10 if lag==1 else 71
            mirror=cpu.representation(snap.state,proposals,gain,sample,grid,path,
                         p.tensor(initial),p.tensor(ref),lag,cpu.RATE[lag][0])
            f=risk.extract(snap,panel,p.tensor(initial),ref,lag)
            t.testing.assert_close(f[...,:columns],mirror[...,:columns],rtol=0.,atol=1.e-7)
            values=[]
            for j,q in enumerate(live):
                state=tuple(v.clone()for v in q.state)
                offsets,k,debug=q.solve(ref[j],initial[j],lag,heads,True)
                for m,v0 in enumerate(state):
                    t.testing.assert_close(v0,q.state[m],atol=0.,rtol=0.)
                cpu_trajectory=debug[-1]
                # Replay the CPU's exact state and candidate controls with the CUDA implementation.
                _,copy=gpu.control(*[s.cuda()for s in state],t.tensor(q.prev,device="cuda"),
                   p.tensor(q.packet[None]),p.tensor(ref[j:j+1]),debug[-2].cuda(),cpu.params(17).cuda())
                values.append((k!=ids[j],abs(offsets-chosen[j]).max(),
                    float(abs(cpu_trajectory-copy.cpu()).max()),float(abs(debug[2][0,k]-b[j,risk.OPTIONS.index(name),7]))))
            vals=np.array(values)
            row=dict(tag=tag,lag=lag,cases=len(v["cmd"]),mass_max=mass_err,state_scaled_max=stat_err,
                     signal_max=float(abs(ctx-x).max()),signal_mismatch_count=int((ctx!=x).sum()),
                     cpu_gpu_id_mismatch=int(vals[:,0].sum()),max_plan=float(vals[:,1].max()),
                     max_common_trajectory=float(vals[:,2].max()),max_risk=float(vals[:,3].max()))
            print(row,flush=True)
            result.append(row)
    write(X/"monitor/interface.json",dict(version=version(),checks=result,code=sha(__file__)))


if __name__=="__main__":
    check()
