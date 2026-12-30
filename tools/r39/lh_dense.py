"""One-shot scheduler for the four-direction confirmation menu. Every step is screened in all three worlds."""
from lh_clock import *
from lh_freedom import solve_grid
from mx_lhconfirm import sufficient,FROZEN,SIGNATURE
from kv_feedback import combine
DENSE_FILES=tuple(dict.fromkeys(TIME_FILES+SIGNATURE+("mx_lhclock.py","lh_dense.py","mx_lhconfirm.py",
         DIR/"lhconfirm/summary/done.json")))
DENSE_ROOT=4040051
def solve_dense(packet,kernel,rate,pool=None):
    cut,prefix,early=packet
    worlds=[z for g in HYPOTHESES for z in candidates(cut,kernel,rate,g)]
    all_steps=np.ascontiguousarray(np.eye(44)[:,4:])
    blocks=[dict(w,basis=np.ascontiguousarray(all_steps[:,j:j+8]))for w in worlds for j in range(0,40,8)]
    class Immediate:
        def __init__(self,f,*args):self.data=f(*args)
        def result(self):return self.data
    submit=pool.submit if pool is not None else Immediate
    tables=[submit(linearise,z)for z in blocks]
    def zero(i):return virtual(worlds[3*i],np.zeros((44,6)))
    empty=[submit(zero,h)for h in range(3)]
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
        info=[]
        for j in range(3):
            start=h*15+j*5
            q=[f.result()for f in tables[start:start+5]]
            info.append(dict(q[0],G=np.concatenate([z["G"]for z in q],-1)))
        refs=[extend(v["output"],prefix)for v in info]
        groups=[]
        for mode,bias in (("old",0.),("old",.75),("free",0.),("smooth",0.)):
            ray=solve_grid(info,prefix,mode,bias)
            groups.append((ray,[submit(evaluate,h,ray,s,refs)for s in FD_RATIOS]))
        batches.append(groups)
    moves=np.zeros((3,5,44,6));gain=np.zeros((3,5));trace=np.empty((3,5,44,49));level=np.empty((3,5,31))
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


@contextmanager
def dense_link():
    before=controller_clock.bank,controller_clock.select
    controller_clock.bank,controller_clock.select=solve_dense,route
    try:yield
    finally:controller_clock.bank,controller_clock.select=before
