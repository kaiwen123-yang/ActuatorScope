"""Stable scoring for conditional beliefs. Difference inside the integral; action-relative comparisons."""
from common import *
import b2_conditional as c,b2_data as d,b2_plant as b,b2_decisions as old
import b2_points as points,b2_refresh as refresh,b2_pointscore as ps,b2_read as net
from concurrent.futures import ThreadPoolExecutor
import sys
DIR=b.HOME/"rules"
DIR.mkdir(exist_ok=True)
S=np.array(net.SCALE,dtype=float)
def branch(f,args):
    n=len(args)
    return f[np.arange(n),args]
def mix_via_delta(y,w):
    n=len(y)
    delta=(y-y[:,:,:1,:])/S
    pre=delta.mean(1)
    aux=delta.reshape(n,12,5,5,9).transpose(0,2,1,3,4)
    post=np.einsum("nfw,nfwdm->nfdm",w,aux).reshape(n,25,9)
    check((pre[:,0]==0).all() and (post[:,0]==0).all(),"exact tie")
    return pre,post,abs(delta).max(1)
def read(job):
    tag,i=job
    with np.load(c.path(tag,i)) as u,np.load(c.lim.aligned.path(tag,i)) as g,np.load(refresh.path(tag,i)) as r:
        np.testing.assert_array_equal(u["sig"][:len(c.sig())],c.sig())
        check(u["sig"][-1]==sha(refresh.path(tag,i)) and u["sig"][-3]==sha(c.lim.aligned.path(tag,i)),"input hashes")
        y=u["values"][:,:,:,:9].astype(float)
        w=u["weight"].astype(float)
        w/=w.sum(2,keepdims=True)
        pre,post,span=mix_via_delta(y,w)
        # Caches for the earlier single-precision, subtract-after-reduction diagnostics.
        legacy=(u["update"][:,:,:,:9].astype(float)-u["ref"][:,:,None,:9])/S
        point=g["forecast"][:,:,c.lim.CHANNELS[:9]]
        point=(point-point[:,:1])/S
        new=r['pred'][:,:,:,c.lim.CHANNELS[:9]]
        fit=((new[:,:,1:]-new[:,:,:1])/S).reshape(-1,25,9)
    x=d.readpath(d.data_path(tag,i))
    truth=x["y"][:,::d.N].reshape(-1,25,14)[:,:,c.lim.CHANNELS[:9]]
    return truth,point,pre,post,span,fit,legacy.reshape(-1,25,9)
def inputs(tag):
    with ThreadPoolExecutor(4) as pool:
        return [np.concatenate(q) for q in zip(*pool.map(read,[(tag,i)for i in range(0,b.SPLITS[tag][1],32)]))]
def improve(q,a,required=0.,accept=1.e-8):
    dv=q-branch(q,a)[:,None]
    ok=(dv[:,:,1:]<=accept).all(2)&(dv[:,:,0]<-(required+1e-7))
    labels=np.where(ok,dv[:,:,0],np.inf).argmin(1)
    return np.where(ok.any(1),labels,a)
def revise(post,a,rule):
    f=a//5
    z=post.reshape(-1,5,5,9)[np.arange(len(a)),f].copy()
    z[f==0,0]=0
    if rule=="restart":q=old.eligible(z,a%5)
    elif rule=="keep":q=a%5
    elif rule=="dominance":q=improve(z,a%5)
    else:raise ValueError(rule)
    return f*5+q
def main(tag):
    verify();check(tag in ("pilot","dev","cal"),"development")
    truth,point,pre,post,span,refit,legacy=inputs(tag)
    n=len(truth)
    inc=improve(point,np.zeros(n,int))
    init=improve(pre,np.zeros(n,int))
    opts=dict(point=inc,integrated=init)
    for name,p in [("refit",refit),("new",post),("old",legacy)]:
        a=inc if name=="refit" else init
        opts[name+"_all"]=revise(p,a,"restart")
        opts[name+"_local"]=revise(p,a,"dominance")
    a=improve(pre,inc)
    opts["cascade_pre"]=a;opts["cascade"]=revise(post,a,"dominance")
    out={};base=branch(truth,inc)
    for name,j in opts.items():
        x=branch(truth,j)
        e=x-base
        raw=x-truth[:,0]
        out[name]=dict(mean=x.mean(0).tolist(),difference=e.mean(0).tolist(),
             changed=int((j!=inc).sum()),delta_by_case=e.reshape(-1,6,9).mean(0).tolist(),
             higher_raw=int((raw[:,1:]>1.e-10).any(1).sum()),higher_point=int((e[:,1:]>1.e-10).any(1).sum()))
    outliers={}
    for f in ("all","local"):
        a,b0=opts["old_"+f],opts["new_"+f]
        v=branch(truth,a)-branch(truth,b0)
        outliers[f]=dict(changed=int((a!=b0).sum()),gain=v.mean(0).tolist(),maximum=float(abs(v[:,0]).max()))
    save(DIR/(tag+"_stable.npz"),**opts)
    report("b2_stable_"+tag,parents=n//6,root=b.SPLITS[tag][0],source=sha(Path(__file__)),rows=out,roundoff=outliers)
    print(tag,[(k,round(p['mean'][0],6),p['higher_raw'])for k,p in out.items()],outliers)
if __name__=="__main__":
    for tag in sys.argv[1:]:main(tag)
