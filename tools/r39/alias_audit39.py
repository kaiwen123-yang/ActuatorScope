"""Exact two-law likelihood and the action regret floor on the indistinguishable subset."""
from base39 import *
import alias_data39 as d
import alias_labels39 as lab
from alias_data39 import K,F,PHASE,CUTS,TRAIN,VALID,PILOT,TEST


def mean(x,flag):
    return float(np.mean(x[flag]))if np.any(flag)else ""


def post(v,h):
    n=len(h["load"])
    # Shape [n, branch, motion, source frame, channel]. Evaluate the same packet under both laws.
    measured=v["packet"][:,:,156:].reshape(n,2,2,12,3)
    mu=h["tape"][:,:,156:,:3].reshape(n,2,2,12,3)
    posterior=d.probe.conditional(measured,mu)
    assert (posterior[h["load"]==0]==.5).all()
    return posterior


def evidence(tag):
    v,h=d.get(tag),d.get(tag,True)
    y=lab.get(tag)
    n=len(h["load"])
    pos=h["load"]>0.
    assert pos.sum()==7*n//8
    p=post(v,h)
    records=[]
    ticks=[]
    for arm in (0,1):
        for t in range(156,169):
            obs=p[:,:,arm,t-156]
            ok=(v["packet"][::2,arm,:t]==v["packet"][1::2,arm,:t]).all((1,2))
            mu=(h["tape"][::2,arm,:t,:3]==h["tape"][1::2,arm,:t,:3]).all((1,2))
            if t==156:
                cert=np.ones(n,bool)
            else:
                cert=(h["minw"][::2,arm,156:t].min(1)>=(.04 if K[tag]in d.u.KINDS[:2]else .08))
            assert (mu|~cert).all()and (ok|~mu).all()and(obs[mu]==.5).all()
            ticks.append(dict(group=tag,motion=("forward","reverse")[arm],cut=t,
               positive=int(pos.sum()),certified=int((pos&cert).sum()),identical_means=int((mu&pos).sum()),
               identical_packets=int((ok&pos).sum()),oracle_error=mean(np.minimum(obs,1.-obs).mean(1),pos)))
    for j,(arm,t) in enumerate(CUTS):
        same=y["identical"][j]
        assert (same[~pos]).all()
        sequence=y["sequence"][j]
        err=sequence[::2,:,:,4:6].astype("d")-sequence[1::2,:,:,4:6]
        effect=err[:,1:]-err[:,:1]
        def rms(r):
            return np.sqrt(np.mean(r*r,axis=(1,2)))
        for mode,mask in [("positive",pos),("same_packets",pos&same),("different_packets",pos&~same),("null",~pos)]:
            rows=int(mask.sum())
            shift=y["decision_gap"][j]
            record=dict(group=tag,cut=PHASE[j],subset=mode,parents=rows,program=K[tag],identical=int((mask&same).sum()),
              solo_mrad=mean(y["individual"][j],mask),same_plan_mrad=mean(y["common"][j],mask),
              difference_mrad=mean(shift,mask),different_optima=int(((shift>1.e-10)&mask).sum()),
              mean_load_Nm=mean(h["load"],mask),oracle_error=mean(np.minimum(p[:,:,arm,t-156],1.-p[:,:,arm,t-156]).mean(1),mask),
              paired_mae_floor_Nm=mean(.5*h["load"],mask)if not (mask&~same).any()else "",
              q_floor_mrad=mean(500.*rms(err[...,0]),mask)if not (mask&~same).any()else "",
              shaft_floor_Nm=mean(.5*rms(err[...,1]),mask)if not (mask&~same).any()else "",
              effect_q_floor_mrad=mean(500.*rms(effect[...,0]),mask)if not (mask&~same).any()else "",
              effect_shaft_floor_Nm=mean(.5*rms(effect[...,1]),mask)if not (mask&~same).any()else "")
            records.append(record)
    if tag==PILOT:
        fine=[]
        for j,(arm,t) in enumerate(CUTS):
            ref=v["ref"].astype("d")
            history=h["tape"][:,arm,:t,:6]
            seq=lab.run(K[tag],h["z"],t,h["x"][:,arm,t-160],v["cmd"][:,arm,t-1],
                 v["packet"][:,arm,t-1],ref,h["noise"],lab.menu(),sub=8)
            alt=d.sim.effects(d.sim.costs(seq,ref,history))
            old=d.sim.effects(y["cost"][j])
            best=lambda x:np.where((x[:,:,1:]>d.sim.EPS).any(-1),0.,x[:,:,0]).argmax(1)
            fine.append(dict(cut=PHASE[j],histories=len(ref),differences=int((best(alt)!=best(old)).sum()),
                 max_gain_change_mrad=float(abs(alt[...,0]-old[...,0]).max())))
        write(F/"report/pilot_stability.json",fine)
    return records,ticks


def run(held):
    stages=TEST if held else (PILOT,*TRAIN,*VALID)
    result=[evidence(k)for k in stages]
    title="test"if held else "design"
    for j,name in enumerate(("decision","clock")):
        rows=[x for values in result for x in values[j]]
        export(F/"report"/f"alias_{title}_{name}.csv",rows)
        print(title,name,len(rows))
    print(stages[0],result[0][0][0])


if __name__=="__main__":
    run("--test"in sys.argv)
