"""Two control threads plus a finite worker pool. Three gain hypotheses, eight sizes.
Use the same delayed KV feedback and a fixed three-direction subset for the timing branch.
"""
from lh_space import *
from lh_select import decisions,read_models,CHOICE_FILES
import kv_live as controller_clock
from contextlib import contextmanager
TIME_FILES=tuple(dict.fromkeys(SPACE_FILES+CHOICE_FILES+("lh_clock.py",DIR/"lhjudge/summary/done.json")))
SUBSET=(0,6,7,5)
CLOCK_ROOT=4040041
WORKERS=18

def solve(packet,kernel,rate,pool=None):
    # Serial path calls the original independent generator and gathers the three slots.
    cut,prefix,early=packet
    if pool is None:
        m=None,{"fuse":kernel},None,rate
        menus=[bank_h(packet,m,h)for h in range(3)]
        data={k:np.stack([b[k][list(SUBSET)]for b in menus])for k in menus[0]}
        return data["moves"],data,prefix,early,None,perf_counter()
    worlds=[z for g in HYPOTHESES for z in candidates(cut,kernel,rate,g)]
    grids=[dict(w,basis=b)for h in range(3)for b in basis_set()for w in worlds[3*h:3*h+3]]
    tables=[pool.submit(linearise,z)for z in grids]
    def zero(i):return virtual(worlds[3*i],np.zeros((44,6)))
    empty=[pool.submit(zero,h)for h in range(3)]
    def evaluate(h,ray,alpha,base):
        if abs(ray).max()<=1.e-10:return 0.,None,None
        low=np.inf;move=alpha*ray
        for t in range(3):
            w=worlds[h*3+t]
            z=replay_horizon(w,move,trace=(t==0))
            v=extend(z["y"],prefix)
            if not qualifies(v,base[t]):return 0.,None,None
            low=min(low,base[t][1]-v[1])
            if not t:hist=z["history"];values=v
        return low,hist,values
    batches=[]
    for h in range(3):
        blocks=[[tables[9*h+3*j+l].result()for l in range(3)]for j in range(3)]
        col=motion_scales(dict(y=blocks[0][0]["output"]))
        rays=expanded(blocks,col,prefix)
        values=[extend(v["output"],prefix)for v in blocks[0]]
        groups=[]
        for j in (5,6,4):
            ray=rays[j]
            groups.append((ray,[pool.submit(evaluate,h,ray,alpha,values)for alpha in FD_RATIOS]))
        batches.append(groups)
    moves=np.zeros((3,4,44,6));gain=np.zeros((3,4));trace=np.empty((3,4,44,49));level=np.empty((3,4,31))
    for h,batch in enumerate(batches):
        tr,v=empty[h].result()
        trace[h,0]=intervals(tr);level[h,0]=extend(v,prefix)
        goal=worlds[h*3]["inputs"][4]
        for j,(ray,fs)in enumerate(batch,1):
            results=[f.result()for f in fs]
            best=int(np.argmax([a[0]for a in results]))
            score,hist,values=results[best]
            if score>0.:
                gain[h,j]=score;moves[h,j]=FD_RATIOS[best]*ray
                z=np.column_stack((hist[:,0]-goal[:,3],1000.*(hist[:,3:5]-goal[:,:2]),hist[:,12:24]))
                p=np.column_stack((hist[:,0],abs(hist[:,12:24])))
                trace[h,j]=intervals(combine(z,p,hist[:,6:12]));level[h,j]=values
            else:trace[h,j]=trace[h,0];level[h,j]=level[h,0]
    return moves,dict(moves=moves,gain=gain,trace=trace,values=level),prefix,early,None,perf_counter()

def route(plan,h,at,w,method):
    assert method in ("lh","margin")
    if method=="margin":return 2 if plan[1]["gain"][h,2]>0. else 0
    info={k:v[h:h+1]for k,v in plan[1].items()}
    d=dict(**info,obs=at[0][None],hidden=at[1][None],hyp=np.array([h]),prior=plan[2][0][None],past=plan[2][1][None])
    return int(decisions(d,w[3],True)[0])

@contextmanager
def linked():
    before=controller_clock.bank,controller_clock.select
    controller_clock.bank,controller_clock.select=solve,route
    try:yield
    finally:controller_clock.bank,controller_clock.select=before

def settings():
    return (*bundles(),read_models(0))
