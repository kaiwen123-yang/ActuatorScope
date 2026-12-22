"""Matched two-world opportunity and support bounds at known onset amplitudes.
For post-onset diagnostics the unquantized Gaussian experiment is more informative than its sensor bins."""
from common import *
import b5_plant as e,b2_plant as b,b2_valuebase as v
from scipy.special import ndtr
from concurrent.futures import ProcessPoolExecutor
import sys
def opportunities(y):
    # y[N,2,A,9] for true and sign-inverted mechanisms. Index 0 is the common unmodified plan.
    q=y-y[:,:,:1]
    ok=(q[...,1:]<=1.e-10).all(-1)
    check((ok[:,:,0]).all(),"anchor")
    def loss(flag):
        feasible=ok if flag else np.ones_like(ok)
        actual=np.where(feasible,q[...,0],np.inf)
        separate=actual.min(2)
        joint=actual.mean(1)
        best=joint.min(1)
        gap=best-separate.mean(1)
        check((gap>=-1.e-8).all(),"information ordering")
        different=(actual.argmin(2)[:,0]!=actual.argmin(2)[:,1])
        return np.stack([-separate.mean(1),-best,gap.clip(min=0),different.astype(float)],1)
    return np.stack([loss(False),loss(True)],1)
def block(job):
    tag,i=job
    with np.load(e.path(tag,i))as z:
        np.testing.assert_array_equal(z["sig"],e.sig(tag,i))
        t=z["world"];p=z["packets"];sd=z["sd"];m=z["metrics"][...,v.IDX]
        ref=z["reference"];d=z["nominal"]
    trajectories=[]
    for j in range(3):
        u=t.copy()
        if j==1:u[:,11]*=-1.
        if j==2:u[:,12:15]*=-1.
        h,_,_,future=e.run(d,u,ref,np.zeros((len(d),1,24)),feedback=True)
        trajectories.append(np.concatenate([h,future[:,0]],1))
    result=[]
    for j in (1,2):
        active=t[:,10+j]!=0
        delta=((trajectories[0]-trajectories[j])/sd[:,None])**2
        D=delta.sum(-1).cumsum(1)
        count=(p[:,0]!=p[:,j]).any(-1).cumsum(1)
        when=t[:,15+j]
        compare=m[:,[0,j]]
        trials=[]
        for cut in range(12):
            h=36+2*cut;future=when>=10*h
            same=count[:,h-1]==0
            prob=ndtr(-.5*np.sqrt(D[:,h-1]))
            check((same[future]).all() and (prob[future]==.5).all(),"identical prefix")
            q=np.concatenate([compare[:,:,:1],compare[:,:,1+4*cut:5+4*cut]],2)
            trial=opportunities(q)
            trials.append(np.column_stack([when,future,same,prob,trial.reshape(len(q),8)]))
        panels=np.stack(trials,1)
        full=opportunities(compare[:,:,49:])
        check((full[~active,:,2]<1.e-10).all(),"inactive sign")
        result.append((panels[active],full[active],np.where((count>0).any(1),(count>0).argmax(1)*10+10,610)[active]-when[active]))
    return result
def record(t,select):
    n=int(select.sum())
    if n==0:return dict(n=0)
    a=t[select]
    return dict(n=n,physically_future=int(a[:,1].sum()),same_packet=int(a[:,2].sum()),
          unquantized_error=float(a[:,3].mean()),best_free=float(a[:,4].mean()),shared_free=float(a[:,5].mean()),
          free_gap=float(a[:,6].mean()),free_positive=int((a[:,6]>1.e-7).sum()),
          overlap_bound=float((2*a[:,3]*a[:,6]).mean()),best_hard=float(a[:,8].mean()),
          shared_hard=float(a[:,9].mean()),hard_gap=float(a[:,10].mean()),hard_positive=int((a[:,10]>1.e-7).sum()),
          hard_gt_01=int((a[:,10]>.1).sum()),hard_gt_1=int((a[:,10]>1.).sum()))
def describe(rows):
    tape,opening,lag=[np.concatenate(items)for items in zip(*rows)]
    full=np.column_stack([tape[:,0,:4],opening.reshape(len(tape),8)])
    n=len(tape)
    def slices(a):
        return dict(all=record(a,np.ones(n,bool)),future=record(a,a[:,1]==1),past=record(a,a[:,1]==0))
    events={"two":slices(full),"by_step":[slices(tape[:,k])for k in range(12)]}
    a=tape.reshape(-1,12)
    since=np.tile(360+np.arange(12)*20,n)-a[:,0]
    events["delay"]={str(k):record(a,(since>k)&(since<=k+20)) for k in range(0,341,20)}
    events["delay_bounds_ms"]=np.percentile(lag,[0,25,50,75,100]).tolist()
    events["same_at_580"]=int(tape[:,-1,2].sum())
    return events
def run(tag):
    n=e.SETS[tag][1]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14)))as pool:
        a=list(pool.map(block,[(tag,i)for i in range(0,n,32)]))
    out={}
    for j,k in enumerate(("load","drift")):
        q=describe([x[j]for x in a]);out[k]=q
        for label,r in (("two",q["two"]),("first",q["by_step"][0])):
            y=r["future"]
            print(tag,k,label,y["n"],np.round([y[a]for a in ("free_gap","hard_gap","best_hard","shared_hard")],6),
                  y["hard_positive"],y["hard_gt_01"],y["hard_gt_1"],flush=True)
    report("b5_pairs_"+tag,root=e.SETS[tag][0],parents=n,measures=out,code=[*e.src(),sha(Path(__file__))])
if __name__=="__main__":
    verify();e.kernel()
    for tag in sys.argv[1:]:
        check(tag in ("pilot","dev","cal"),"seen")
        run(tag)
