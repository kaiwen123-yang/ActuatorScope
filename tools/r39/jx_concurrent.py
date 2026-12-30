"""Parallelize the nine virtual rollouts and independent line-search steps.
Preserve gain order, scenario order, and the serial tie break. The live solver receives no reference plan.
"""
from jx_tangent import *
from jx_control import candidates,linearise,motion_scales,FD_RATIOS,replay_horizon,qualifies,stack_mn
from jx_episode import init_law,init_world
F_WORKERS=9
FC_FILES=Z_FILES+("jx_concurrent.py","mx_jxpace.py",DIR/"jxpace/summary/done.json")
def parallel(packet,kernel,rate,weights,pool):
    origin,ctx=packet
    start=time.perf_counter()
    worlds=[m for gain in HYPOTHESES for m in candidates(origin,kernel,rate,gain)]
    assert len(worlds)==9
    all_models=list(pool.map(linearise,worlds))
    def direction(h):
        info=all_models[h*3:h*3+3]
        col=motion_scales(dict(y=info[0]["output"]))
        data=dict(slope=np.stack([z["G"]*col[None]for z in info]),
            level=np.stack([r["output"][:30]for r in info]),column=col,
            context=np.r_[ctx,HYPOTHESES[h],origin[0]["inputs"][1][:4]])
        name,a,dual=Z_EDITS[Z_MAIN];assert not dual
        delta=projected(data,name,a,weights)
        v=stack_mn([z["G"]+e for z,e in zip(info,delta)],col)
        change=info[0]["estimate"]["basis"]@v.reshape(8,6)
        return info,v,delta,change
    choices=list(pool.map(direction,range(3)))
    def step(t):
        h,alpha=t;info,v,delta,change=choices[h]
        if abs(change).max()<=1.e-10:return 0.
        lower=np.inf
        for z,e in zip(info,delta):
            y=replay_horizon(z["estimate"],alpha*change)["y"]
            y[:30]+=alpha*(e@v)
            if not qualifies(y,z["output"]):return 0.
            lower=min(lower,float(z["output"][1]-y[1]))
        return lower
    # Submit large steps for each hypothesis first. map preserves order.
    ok=np.array(list(pool.map(step,[(h,s)for s in FD_RATIOS for h in range(3)]))).reshape(-1,3)
    moves=[];stats=[]
    for h in range(3):
        j=np.argmax(ok[:,h]);alpha=FD_RATIOS[j]if ok[j,h]>0. else 0.
        change=choices[h][3];moves.append(alpha*change)
        stats.append([abs(change).max(),ok[j,h],alpha])
    moves=np.stack(moves)[:,None]
    assert not moves[:,:,:5].any()and np.isfinite(moves).all()
    end=time.perf_counter()
    return moves,np.array(stats)[:,None],end,1000.*(end-start)
@contextmanager
def concurrent_worker():
    weights={"memory":read_angle("memory")}
    def solve(packet,kernel,rate,styles,pool=None):
        assert styles==(Z_MAIN,)and pool is not None
        return parallel(packet,kernel,rate,weights,pool)
    before=jx_episode.CausalArm,jx_episode.compute_bank
    assert before[0] is CausalArm
    jx_episode.CausalArm,jx_episode.compute_bank=Oriented,solve
    try:yield
    finally:jx_episode.CausalArm,jx_episode.compute_bank=before
