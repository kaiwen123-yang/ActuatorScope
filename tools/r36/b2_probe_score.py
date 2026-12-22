"""ABC2: attainable benefit and cost of a pre-task information action at unchanged controller."""
from common import *
import b2_plant as b,b2_data as data,b2_probe as am,b2_pointscore as pc
from concurrent.futures import ProcessPoolExecutor
import sys
def load(job):
    tag,i=job;f=am.path(tag,i)
    with np.load(f) as d:
        check(np.array_equal(d["sig"],np.array([*am.sig(),sha(data.data_path(tag,i))])),"source")
        check((d["x"][:,25:37]==0).all(),"idle intervention slots")
        pred=d["pred"].astype(float)
        k=pc.select(pred)
        x=d["truth"]
        y=x[np.arange(len(x))[:,None],np.arange(data.N),k]
        # Upper bound with the full local menu, holding the passive incumbent as the reference.
        good=(x[...,pc.BURDEN]<=y[:,0][:,None,None,pc.BURDEN]+1.e-10).all(3)
        best=np.where(good,x[...,0],np.inf).min(2)
        ceiling=np.maximum(y[:,0,0:1]-best,0)
        return y,k,ceiling,x[:,0,0]
def summarize(y,k,upper,anchor):
    results={}
    base=y[:,0]
    changes=y-base[:,None]
    possible=(changes[:,:,pc.BURDEN]<=1.e-10).all(2)
    attainable=np.where(possible,-changes[:,:,0],0).max(1)
    crossed=np.maximum(0.,upper.max(1)-upper[:,0])
    impacts=np.max(abs(changes[:,:,0]),1)
    for j,key in enumerate(data.OPTIONS):
        f=y[:,j]
        rows=pc.stats(f,base)
        rows["change_mean"]=(f-base).mean(0).tolist()
        rows["action_changed"]=int((k[:,j]!=k[:,0]).sum())
        rows["useful"]=int((possible[:,j]&(changes[:,j,0]<-1e-7)).sum())
        rows["pure_control_upper"]=float(upper[:,j].mean())
        rows["more_than_raw"]=int(((f[:,pc.BURDEN]-anchor[:,pc.BURDEN])>1e-10).any(1).sum())
        results[key]=rows
    return dict(count=len(y),results=results,ideal_probe_gain=float(attainable.mean()),
        any_probe_improvement=int((attainable>1.e-7).sum()),oracle_added_after_selection=float(crossed.mean()),
        changed_response=int((impacts>1.e-7).sum()))
def run(tag):
    check(tag in ("fit","dev","cal"),"development")
    with ProcessPoolExecutor(12) as pool:
        h=list(pool.map(load,[(tag,i) for i in range(0,b.SPLITS[tag][1],32)]))
    y,k,ceiling,anchor=[np.concatenate(v) for v in zip(*h)]
    cases={"all":summarize(y,k,ceiling,anchor)}
    if tag!="fit":
        for j,key in enumerate(b.FAMILY):
            cases[key]=summarize(y[j::6],k[j::6],ceiling[j::6],anchor[j::6])
    report("b2_probe_"+tag,signature=am.sig(),score=sha(Path(__file__)),fields=b.FIELDS,
           root=b.SPLITS[tag][0],parents=b.SPLITS[tag][1],cases=cases)
if __name__=="__main__":
    verify()
    for tag in sys.argv[1:]:run(tag)
