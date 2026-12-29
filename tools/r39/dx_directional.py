"""Diagnostic ceiling for a shared, precommitted 48-variable action basis.
The finite-difference direction is privileged and cannot be proposed on a real control cycle.
"""
from mx_dxreplan import *
FD_FILES=tuple(dict.fromkeys(RC_FILES+("mx_dxreplan.py","dx_directional.py",
           DIR/"dxreplan/calibrate/done.json",DIR/"dxreplan/summary/done.json")))
FD_SEED=4019671
FD_N=72
FD_STEP=2
FD_EPS=1.e-7
FD_RATIOS=tuple(2.**(-i)for i in range(8))
FD_METHOD=("inferred","gain_given","observed_trajectory")
FD_IDX=np.r_[0:6,16:40]
FD_METRICS=("force_full","force_slide","position_full","position_slide","force_peak","release",
      *(f"current_rms_{j}"for j in range(1,7)),*(f"shaft_rms_{j}"for j in range(1,7)),
      *(f"current_peak_{j}"for j in range(1,7)),*(f"shaft_peak_{j}"for j in range(1,7)))

def direction_programs():
    models=bank_models()
    table=np.load(verify(DIR/"dxreplan/calibrate")/"models.npz")
    return models,new_kernel(tuple(table["weights"][1])),float(table["gain"])

def make_direction(J,col):
    matrix=J*col[None,:]
    sizes=np.linalg.norm(matrix,axis=1)
    keep=sizes>1.e-10
    assert keep[:4].all()
    D=matrix[keep]/sizes[keep,None]
    norm=active_h(D,np.zeros((0,48)),np.empty(0),.75)
    # Independently check any claimed direction. The QP may also decline to move.
    if abs(norm).max()<1.e-12 or (D@norm).max()>=0.:return np.zeros(48)
    return norm*col

def compare_jacobian(data,ref,col):
    a=data*col;b=ref*col
    n=np.linalg.norm(a,axis=1)
    m=np.linalg.norm(b,axis=1)
    valid=(n>1.e-10)&(m>1.e-10)
    cosine=np.sum(a*b,axis=1)/np.maximum(n*m,1.e-25)
    return np.stack([valid,np.where(valid,cosine,0.),n,m],1)

def fd_parent(seed,i,setup0):
    models,kernel,gain=setup0
    idx=i//12%3
    shift=JOINT_FACTORS[idx]
    sample=sw_sample(seed,i)
    tr,z,j,sign=sample
    rng=np.random.default_rng([seed,i,731])
    noise=tr["noise"].copy()
    noise[25:]=rng.normal(size=noise[25:].shape)*NOISE
    other=(dict(tr,noise=noise),z,j,sign)
    m,off,adjust,common=control_origin(sample,models[0],"positive")
    base=reserved_basis(JOINT_LAG)
    empty=np.zeros((44,6))
    count=0;match=0
    def execute(scene,density,edit):
        nonlocal count
        a,path,feat,chosen=simulate_rc(scene,models[0],models[2],"positive",shift,edit,density)
        count+=1
        return a,path,chosen
    # Read the chosen hypothesis on the unedited, legal prefix. No ground-truth outcome enters this choice.
    nominal,wire,hypothesis=execute(sample,2,empty)
    np.testing.assert_array_equal(wire[:20],common)
    def check_command(scene,density,motion,ref):
        nonlocal match
        a,path,picked=execute(scene,density,motion)
        np.testing.assert_array_equal(path[:25],ref[:25])
        match+=1
        if density==2:assert picked==hypothesis
        return a
    def local_derivative(v,eps):
        d=base@v.reshape(8,6)
        pos=check_command(sample,2,eps*d,wire)
        neg=check_command(sample,2,-eps*d,wire)
        return (pos[FD_IDX]-neg[FD_IDX])/(2.*eps)
    estimates=[]
    for index in (hypothesis,idx):
        candidate=adapted_shift(m,off,adjust,kernel,JOINT_FACTORS[index],gain)
        estimates.append(replay_horizon(candidate,tangent=True))
    col=motion_scales(estimates[0])
    # Same positive column scales, interpolation, normalization and envelope for all sources.
    truth=np.column_stack([local_derivative(e,FD_EPS)for e in np.eye(48)])
    vector=rng.uniform(-1.,1.,48)
    probe=local_derivative(vector,2.*FD_EPS)
    projected=truth@vector
    err=[np.linalg.norm((projected-probe)[h])/max(1.e-10,np.linalg.norm(probe[h]))
           for h in (slice(None,4),slice(4,None))]
    gradients=[t["g"]for t in estimates]+[truth]
    comparison=np.array([compare_jacobian(a,truth,col)for a in gradients[:2]])
    action=np.stack([make_direction(g,col)for g in gradients])
    profiles=np.stack([base@w.reshape(8,6)for w in action])
    assert not np.any(profiles[:,:5])
    accepted=np.any(action!=0.,1)
    rate=np.zeros((3,4))
    for a,v in enumerate(action):
        if not accepted[a]:continue
        d=truth@v
        ok=(d[:2]<0.).all()
        rate[a]=[1.,ok,ok and max(d[2:4])<=1.e-9,ok and max(d[2:])<=1.e-9]
    values=[]
    for scene in (sample,other):
        batch=[]
        for sub in (2,4):
            if scene is sample and sub==2:y,path=nominal,wire
            else:y,path,_=execute(scene,sub,empty)
            if sub==2:np.testing.assert_array_equal(path[:25],wire[:25])
            records=[y]
            memo={}
            for a,d in enumerate(profiles):
                for alpha in FD_RATIOS:
                    edit=alpha*d
                    sig=edit.tobytes()
                    if sig not in memo:
                        memo[sig]=check_command(scene,sub,edit,path)if accepted[a]else y
                    records.append(memo[sig])
            batch.append(records)
        values.append(batch)
    plant.robot.cache_clear()
    return dict(scores=np.array(values),comp=comparison,diagnostic=np.array(err),rate=rate,
                correct=int(hypothesis==idx),runs=count,prefix=match)
