"""Substitute once, then actually use the common observation-driven continuation. Full-parent audit."""
from common import *
import b2_fork as fork,b2_singlechange as fixed,b2_plant as b,b2_recede as r
import sys
B=[1,2,3,4,6,7,8,9]
def reg(group):
    check(group=="dev","observed comparison only")
    n=b.SPLITS[group][1];outputs=[]
    for i in range(0,n,32):
        with np.load(fork.path(group,i)) as f,np.load(fixed.path(group,i)) as prev,np.load(r.path(group,i,"base",4101,64)) as old:
            np.testing.assert_array_equal(f["sig"],fork.stamp(group,i))
            np.testing.assert_array_equal(f["actions"],old["refit_actions"])
            np.testing.assert_allclose(f["actual"],old["refit_score"],atol=1.e-8)
            y=f["response"]-f["actual"][:,None,None,:]
            # Same action at k implies same further updates and full costs.
            u=f['default'].astype(int)
            ret=f['open']
            diff=ret-np.take_along_axis(ret,u[:,:,None,None],2)
            np.testing.assert_allclose(np.take_along_axis(y,u[:,:,None,None],2),0.,atol=1.e-7)
            outputs.append((prev['delta'],y,diff,f["suffix"],f["actions"]))
    old,y,pred,branches,actions=[np.concatenate(q) for q in zip(*outputs)]
    time=np.arange(12)
    mask=time[None,None,None,:]>time[None,:,None,None]
    changed=((branches!=actions[:,None,None])&mask).any(3)
    nonbase=actions[:,:,None]!=np.arange(5)
    check(not (changed&~nonbase).any(),"suffix")
    def table(v):
        good=(v[...,B]<=1e-10).all(3)
        gain=np.where(good,-v[...,0],0.).max(2)
        arm=np.where(good,v[...,0],np.inf).argmin(2)
        upper=gain.max(1)
        return dict(any=int((upper>1e-7).sum()),above_point1=int((upper>.1).sum()),above1=int((upper>1.).sum()),
          mean=float(upper.mean()),best=float(upper.max()),free=float(-v[:,:,:,0].min((1,2)).mean()),
          mean_by_tick=gain.mean(0).tolist(),group=[float(upper[i::6].mean()) for i in range(6)]),gain,arm
    frozen,go,ao=table(old);real,gr,ar=table(y)
    def transfer(v,chosen,gain):
        a=np.take_along_axis(v,chosen[:,:,None,None],2)[:,:,0]
        w=(gain>1e-7)
        b=(a[:,:,B]>1.e-10).any(2)
        return dict(positive=int(w.sum()),harmful=int((w&b).sum()),tracking_worse=int((w&(a[:,:,0]>1e-7)).sum()),
                success=int((w&~b&(a[:,:,0]<-1e-7)).sum()),realized=float(-a[:,:,0][w].mean()))
    sign=(old[:,:,:,0]*y[:,:,:,0]<0)&(abs(old[:,:,:,0])>1e-7)&(abs(y[:,:,:,0])>1e-7)
    report("b2_suffix",n=n,conditions=len(y),branches=int(nonbase.sum()),future_changed=int(changed.sum()),
      opposite=int(sign.sum()),frozen=frozen,refit=real,old_on_new=transfer(y,ao,go),new_on_old=transfer(old,ar,gr),
      code=fork.src(),source=sha(Path(__file__)))
    print("closed",real,"old->new",transfer(y,ao,go),flush=True)
if __name__=="__main__":verify();reg("dev")
