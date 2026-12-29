"""Diagnostic response directions in a known simulated plant with future observations kept hidden.
All design and scoring noise streams are disjoint after the edit time.
"""
from mx_dxdirectional import *
MN_FILES=tuple(dict.fromkeys(FD_FILES+("mx_dxdirectional.py","dx_multinoise.py",
                    DIR/"dxdirectional/summary/done.json")))
MN_SEED=4019681
MN_N=36
MN_NAMES=("nominal","nominal_screen","mean","mean_screen","stacked","stacked_screen")
MN_STYLES=("nominal","mean","stacked")

def worlds_mn(seed,i,testing):
    src=sw_sample(seed,i)
    t=src[0]
    rng=np.random.default_rng([seed,i,7301 if testing else 7300])
    eps=rng.normal(size=t["noise"][25:].shape)*NOISE
    if testing:options=(t["noise"][25:].copy(),eps)
    else:options=(np.zeros_like(eps),eps,-eps)
    worlds=[]
    for u in options:
        obs=t["noise"].copy()
        obs[25:]=u
        worlds.append((dict(t,noise=obs),*src[1:]))
    return worlds

def run_mn(sample,bundle,shift,delta,sub=2):
    y,path,obs,read=simulate_rc(sample,bundle[0],bundle[2],"positive",shift,delta,sub)
    return y,path[:25],read

def cone_mn(grad,col):
    weights=grad*col[None]
    length=np.linalg.norm(weights,axis=1)
    mask=length>1.e-10
    assert mask[:4].all()
    return weights[mask]/length[mask,None]

def stack_mn(gradients,col):
    a=np.concatenate([cone_mn(g,col)for g in gradients])
    # The nominal first two rows supply the same objective orientation as the single-world solver.
    z=active_h(a,np.zeros((0,48)),np.empty(0),.75)
    if abs(z).max()<1.e-12 or (a@z).max()>=0.:return np.zeros(48)
    return z*col

def design_mn(seed,i,models,fn,slope):
    shift=JOINT_FACTORS[i//12%3]
    scenes=worlds_mn(seed,i,False)
    empty=np.zeros((44,6));base=[];differentials=[];times=0
    b=reserved_basis(5)
    for j,world in enumerate(scenes):
        item=run_mn(world,models,shift,empty)
        if not j:
            _,prefix,sensed=item
            m,offset,adj,common=control_origin(world,models[0],"positive")
            np.testing.assert_array_equal(prefix[:20],common)
            estimate=adapted_shift(m,offset,adj,fn,JOINT_FACTORS[sensed],slope)
            col=motion_scales(replay_horizon(estimate,tangent=True))
        np.testing.assert_array_equal(item[1],prefix);base.append(item[0]);times+=1
        J=np.zeros((30,48))
        for k,e in enumerate(np.eye(48)):
            delta=FD_EPS*(b@e.reshape(8,6))
            plus,p0,_=run_mn(world,models,shift,delta)
            minus,p1,_=run_mn(world,models,shift,-delta)
            np.testing.assert_array_equal(p0,prefix);np.testing.assert_array_equal(p1,prefix)
            J[:,k]=(plus[FD_IDX]-minus[FD_IDX])/(2.*FD_EPS)
            times+=2
        differentials.append(J)
    matrices=np.stack(differentials)
    moves=(make_direction(matrices[0],col),make_direction(matrices.mean(0),col),stack_mn(matrices,col))
    baseline=np.array(base)
    policy=[];scales=[];pred=[];nonzero=[];all_negative=[]
    for step in moves:
        direction=b@step.reshape(8,6)
        enabled=abs(step).max()>1.e-12
        nonzero.append(enabled)
        all_negative.append(enabled and bool(max((cone_mn(g,col)@(step/col)).max()for g in matrices)<0.))
        scores=[]
        for ratio in FD_RATIOS:
            cases=[]
            for j,world in enumerate(scenes):
                if not enabled:y=baseline[j]
                else:
                    y,p,_=run_mn(world,models,shift,ratio*direction)
                    np.testing.assert_array_equal(p,prefix)
                    times+=1
                cases.append(y)
            scores.append(cases)
        scores=np.asarray(scores)
        marks=joint_contact(scores,baseline[None])["joint"]
        for number in (1,3):
            gain=(baseline[:number,1]-scores[:,:number,1]).min(1)
            valid=marks[:,:number].all(1)
            pos=int(np.argmax(np.where(valid,gain,-np.inf)))
            chosen=FD_RATIOS[pos]if valid[pos]else 0.
            policy.append(chosen*direction);scales.append(chosen)
            pred.append(gain[pos]if chosen else 0.)
    assert not np.any(np.array(policy)[:,:5])
    plant.robot.cache_clear()
    return dict(edit=np.stack(policy),ratio=np.asarray(scales),predicted=np.asarray(pred),
           direction=np.asarray(nonzero),negative=np.asarray(all_negative),runs=times)
