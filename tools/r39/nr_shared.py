"""Compact real-time planner: two candidate references shared by all nine scenarios.
The chosen hypothesis selects a virtual signature at k=24, never the hidden mechanism.
"""
from nr_fast import *
from nr_direction import ARM_FILES
SHARED_FILES=tuple(dict.fromkeys(FAST_FILES+ARM_FILES+("mx_nrfast.py","nr_shared.py","mx_nrconfirm.py",
        DIR/"nrconfirm/summary/done.json")))
COMPACT_ROOT=4050031
def shared(packet,kernel,rate,pool=None):
    cut,prefix,early=packet
    w=[v for g in HYPOTHESES for v in candidates(cut,kernel,rate,g)]
    if pool is None:
        info=derivatives(w)
        moves=[np.zeros((44,6))];gains=[0.]
        for k in ("smooth","free"):
            a,v=evaluate_ray(info,prefix,solve_grid(info,prefix,k));moves.append(a);gains.append(v)
        v=pack([synthesize(packet,info,h,early,np.stack(moves),np.array(gains))for h in range(3)])
        return v["moves"],{k:v[k]for k in ("gain","trace","features","values","moves")},prefix,early,None,time.perf_counter()
    submit=pool.submit
    eye=np.eye(44)[:,4:]
    futures=[submit(linearise,dict(v,basis=np.ascontiguousarray(eye[:,j:j+8])))for v in w for j in range(0,40,8)]
    zero=[submit(replay_horizon,v,None,False,True)for v in w]
    info=[]
    for k in range(9):
        block=[q.result()for q in futures[k*5:k*5+5]]
        info.append(dict(block[0],G=np.concatenate([z["G"]for z in block],-1)))
    tasks=[submit(solve_grid,info,prefix,mode)for mode in ("smooth","free")]
    reference=[extend(q["output"],prefix)for q in info]
    def test(v,a,k):
        data=replay_horizon(w[k],v*a,trace=True)
        y=extend(data["y"],prefix)
        return (reference[k][1]-y[1],data["history"],y)if qualifies(y,reference[k])else (0.,None,None)
    rays=[q.result()for q in tasks]
    # All dose-world products are independent. No serial nine-world critical path.
    pending=[[[submit(test,v,a,k)for k in range(9)]for v in rays]for a in FD_RATIOS]
    hist=[q.result()["history"]for q in zero]
    tr=np.empty((3,3,44,49));features=np.empty((3,3,3,12,76))
    moves=np.zeros((3,3,44,6));gain=np.zeros((3,3));level=np.zeros((3,3,31))
    def compute(k,j,v):
        features[k//3,j,k%3]=native(hist[k],v,prefix[1][1:])
        if k%3==0:tr[k//3,j]=moment(v,w[k]["inputs"][4])
    complete=[submit(compute,k,0,hist[k])for k in range(9)]
    level[:,0]=np.stack(reference[::3])
    results=[[[f.result()for f in group]for group in batch]for batch in pending]
    for j,v in enumerate(rays,1):
        good=[min(z[0]for z in step[j-1])for step in results]
        best=int(np.argmax(good))
        if good[best]>0. and abs(v).max()>1.e-10:
            moves[:,j]=FD_RATIOS[best]*v;gain[:,j]=good[best]
            for k,(_,trace0,y)in enumerate(results[best][j-1]):
                complete.append(submit(compute,k,j,trace0))
                if k%3==0:level[k//3,j]=y
    for q in complete:q.result()
    for j in (1,2):
        if not gain[0,j]:
            tr[:,j]=tr[:,0];features[:,j]=features[:,0];level[:,j]=level[:,0]
    data=dict(trace=tr,features=features,gain=gain,values=level,moves=moves)
    return moves,data,prefix,early,None,time.perf_counter()
def choose_shared(plan,h,at,w,method):
    x={k:v[h:h+1]for k,v in plan[1].items()}
    x.update(obs=at[0][None],hidden=at[1][None],hyp=np.array([h]),prior=plan[2][0][None],past=plan[2][1][None])
    valid=x["gain"]>0.
    if valid.sum()<=1:return int(np.argmax(valid[0]))
    data=inputs(x,"parts")
    u=assess_weight(x,w[3],"parts",data)[0]
    v=assess_weight(x,w[3],"cause",data)[0]
    return int(pick((u+v)*.5,valid)[0])
@contextmanager
def shared_runtime():
    before=clock.bank,clock.select
    terms_fn();clock.bank,clock.select=shared,choose_shared
    try:yield
    finally:clock.bank,clock.select=before
