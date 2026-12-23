"""Non-deployable A/C bound on four fixed probes and four terminal actions.
The two worlds share the entire past; only the terminal action may depend on revealed load.
"""
import numpy as np
from pathlib import Path
from p1r_score import C,co,D,read
import p1r_opportunity as opportunity

def outcome(tag):
    data=opportunity.read(tag);n=opportunity.N
    y=data['truth'].astype(float).reshape(n,2,5,4,26,6)
    assert np.array_equal(y[:,:,:,0,:16],y[:,:,:,1,:16])
    z=y[...,3].copy()
    z[...,16:]-=data['goal'][:,None,None,None,None]
    cost=np.sqrt((z*z).mean(-1))*1000.
    # Grant even the waiting comparator the exact conditional law, but no future packet.
    wait_idx=cost[:,:,0].mean(1).argmin(-1)
    ix=np.arange(n)
    wait=cost[:,:,0].mean(1)[ix,wait_idx]
    pair_id=np.arange(2)
    unobserved=cost.mean(1).min(-1)
    perfect=cost.min(-1).mean(1)
    assert np.all(perfect<=unobserved+1.e-9)
    best_p=1+perfect[:,1:].argmin(1)
    floor=perfect[ix,best_p]
    gain=wait-floor
    # A second version applies the 8 burden tests in each true twin vs the waiting comparator.
    burden=C.burden(y)
    reference=burden[ix[:,None],pair_id[None,:],0,wait_idx[:,None]]
    allowed=(burden<=reference[:,:,None,None]+1.e-7).all(-1)
    feasible=np.where(allowed,cost,np.inf).min(-1).mean(1)
    safe_probe=feasible[:,1:].min(-1)
    safe=np.isfinite(safe_probe)
    upper=np.maximum(0.,wait-safe_probe)
    assert np.all(upper<=np.maximum(gain,0.)+1.e-7)
    # Actual chosen probe is frozen before the load is revealed; re-evaluate even with perfect terminal action.
    with np.load(D/'pred'/('opportunity_'+tag+'.npz'))as f:
        for_model=[]
        for seed in (4811,4812,4813):
            p=f['joint_'+str(seed)+'_guard_active_pulse'].reshape(n,2)
            assert np.array_equal(p[:,0],p[:,1])
            for_model.append(p[:,0])
    pulses=np.stack(for_model)
    fired=pulses!=0
    masked=unobserved[ix[None],pulses]
    revealed=perfect[ix[None],pulses]
    movement=masked-wait[None]
    info=masked-revealed
    np.testing.assert_allclose(info-movement,wait[None]-revealed)
    record=dict(parents=n,known_law_blind_wait=float(wait.mean()),waiting_full_information=float(perfect[:,0].mean()),
       best_nonzero_perfect=float(floor.mean()),worth_perfect=int((gain>1e-7).sum()),
       cannot_improve=int((gain<=1e-7).sum()),best_nonzero_or_wait_gain=float(np.maximum(gain,0.).mean()),
       feasible_for_both=int(safe.sum()),worth_perfect_effort=int((upper>1.e-7).sum()),
       constrained_best_or_wait_gain=float(upper.mean()),chosen_firings=int(fired.sum()),
       chosen_physical_penalty=float(movement.mean()),chosen_information_value=float(info.mean()),
       chosen_perfect_gain=float((wait[None]-revealed).mean()),
       chosen_can_improve=int(((wait[None]-revealed>1.e-7)&fired).sum()))
    co.save(D/'tmp'/('bound_'+tag+'.npz'),cost=cost,gain=gain,safe_upper=upper,pulses=pulses)
    return record
if __name__=='__main__':
    co.verify()
    results={k:outcome(k)for k in opportunity.ROOTS}
    co.write(D/'reports'/'opportunity_bound.json',dict(source=co.sha(__file__),scope='post hoc conditional oracle, synthetic only',
       reference=co.sha(D/'reports'/'value.json'),results=results))
    print(results)
