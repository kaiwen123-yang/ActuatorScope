"""Executable first-accepted single intervention; whole-episode evaluation with a common subsequent controller."""
from common import *
import b2_fork as f,b2_plant as b,b2_virtual as virt,b2_direction as der,b2_data as data
import abc_score as bootstrap
from concurrent.futures import ThreadPoolExecutor
import sys
IDX=[0,1,2,3,4,6,7,8,9]
UNIT=np.array([4.,.12,.035,.09,.025,.12,.025,.09,.018])
def anchor(x,a):
    return x[np.arange(len(a))[:,None],np.arange(12),a]
def centered(x,a):
    return x-anchor(x,a)[:,:,None]
def policy(cost,mask=None,tol=1.e-8,adv=.000001,start=0,end=12):
    ok=(cost[:,:,:,0]<-adv)&(cost[:,:,:,1:9]<=tol).all(3)
    if mask is not None:ok&=mask
    ok[:,:start]=False;ok[:,end:]=False
    by_tick=ok.any(-1)
    turn=np.argmax(by_tick,axis=1)
    # Only the first positive decision is used. No cross-time oracle selection.
    ix=np.arange(len(cost))
    action=np.argmin(np.where(ok,cost[:,:,:,0],np.inf)[ix,turn],axis=1)
    return np.where(by_tick.any(1),turn*5+action,-1)
def realized(y,chosen):
    i=np.arange(len(y))
    return np.where((chosen>=0)[:,None],y[i,chosen//5,chosen%5],0.)
def audit(delta,choice):
    q=realized(delta,choice)
    by=q.reshape(-1,6,9)
    harm=(q[:,1:]>1.e-10).any(1);win=q[:,0]<-1e-7
    return dict(mean=q.mean(0).tolist(),switch=int((choice>=0).sum()),
           up=int(harm.sum()),better=int(win.sum()),worse=int((q[:,0]>1.e-7).sum()),
           win_without_increase=int((win&~harm).sum()),groups=by.mean(0).tolist(),
           worst_id=int(q[:,0].argmax()),worst=float(q[:,0].max()),best=float(q[:,0].min()),
           accepted_by_time=np.bincount(choice[choice>=0]//5,minlength=12).tolist())
def fileinfo(tag,i):
    v=virt.dest(tag,i,9)
    with np.load(f.path(tag,i)) as q,np.load(v) as a:
        np.testing.assert_array_equal(a["sig"],[*virt.signature(),"9",sha(f.path(tag,i))])
        u=q["default"].astype(int)
        if tag!="pair":np.testing.assert_array_equal(u,q["actions"])
        states=a["y"][...,:9].astype(float)
        non=a["available"]
        return q["actual"][:,IDX],q["response"][...,IDX],u,q["open"][...,IDX].astype(float),states,non
def gather(tag):
    jobs=range(0,b.SPLITS["fit" if tag=="pair" else tag][1],32)
    with ThreadPoolExecutor(5) as pool:
        return [np.concatenate(v)for v in zip(*pool.map(lambda i:fileinfo(tag,i),jobs))]
def candidates(virtual,u):
    x=virtual[:,:,1:]
    k=np.arange(len(u))[:,None,None]
    delta=x-x[k,np.arange(12)[None,:,None],np.arange(8)[None,None],u[:,:,None]][:,:,:,None]
    return dict(point=centered(virtual[:,:,0],u),uniform=delta.mean(2),low=delta[:,:,0],
                high=delta[:,:,-1],robust=delta.max(2),median=np.median(delta,axis=2),
                upper_quartile=np.quantile(delta,.75,axis=2))
def summary(tag):
    check(tag in ("dev","cal"),"development")
    base,y,u,static,worlds,flag=gather(tag)
    actual=centered(y,u)
    np.testing.assert_allclose(anchor(y,u),np.broadcast_to(base[:,None],(len(y),12,9)),rtol=1.e-8,atol=1.e-7)
    outputs={}
    values=candidates(worlds,u)
    values.update(open=centered(static,u),oracle=actual)
    sel={}
    for mode,x in values.items():
        c=policy(x)
        sel[mode]=c
        row=audit(actual,c)
        row.update(delta_mae=np.abs(x-actual).mean((0,1,2)).tolist())
        outputs[mode]=row
    save(b.HOME/f"{tag}_single_actions.npz",**sel)
    report("b2_rollvalue_"+tag,root=b.SPLITS[tag][0],n=len(y)//6,averages=base.mean(0).tolist(),admissible=flag.mean(0).tolist(),
           results=outputs,source=sha(Path(__file__)),virtual=virt.signature())
    print(tag,[(k,round(v["mean"][0],5),v['switch'],v['up'])for k,v in outputs.items()])
if __name__=="__main__":
    verify()
    for tag in sys.argv[1:]:summary(tag)
