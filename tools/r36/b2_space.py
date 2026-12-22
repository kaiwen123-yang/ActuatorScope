"""Read every paired outcome and measure admissible control opportunity. No model trained."""
from common import *
import b2_plant as b
from concurrent.futures import ProcessPoolExecutor

BURDEN=[1,2,3,4,6,7,8,9]
def assemble(tag):
    seed,n=b.SPLITS[tag]
    rows=[]
    for i in range(0,n,32):
        with np.load(b.HOME/tag/f"{i:05d}.npz") as a:
            np.testing.assert_array_equal(a["sig"],b.signature())
            check(a["root"]==seed,"fold")
            rows.append(a["metrics"])
    x=np.concatenate(rows)
    check(x.shape==(n,6,4,25,len(b.FIELDS)),"array")
    return x
def best(x,ok):
    idx=np.where(ok,x[...,0],np.inf).argmin(1)
    return x[np.arange(len(x)),idx]
def by_group(x):
    base=x[:,0,0]
    result={}
    for tag,y in [('passive',x[:,0]),('all',x.reshape(len(x),-1,len(b.FIELDS)))]:
        inc=y[...,BURDEN]-base[:,None,BURDEN]
        ok=(inc<=1e-10).all(-1)
        free=best(y,np.ones_like(ok))
        restricted=best(y,ok)
        gain=base[:,0]-restricted[:,0]
        check(gain.min()>=-1.e-8,"fall back")
        result[tag]=dict(raw=base.mean(0).tolist(),unrestricted=free.mean(0).tolist(),
            oracle=restricted.mean(0).tolist(),more_rows=int((gain>1e-7).sum()),above_point1=int((gain>.1).sum()),
            median_gain=float(np.median(gain)),mean_gain=float(gain.mean()),feasible=float(ok.mean()),
            free_raises=int(((free[:,BURDEN]-base[:,BURDEN])>1e-10).any(1).sum()))
    for i in range(1,4):
        y=x[:,i]
        budget=(y[...,BURDEN]<=base[:,None,BURDEN]+1.e-10).all(-1)
        ok=budget&(y[...,0]<base[:,None,0]-1.e-7)
        result[b.PROBES[i]]=dict(fixed=y[:,0].mean(0).tolist(),any_valid=int(budget.any(1).sum()),
          useful=int(ok.any(1).sum()),peak_over=int((y[:,0,6]>base[:,6]+1.e-10).sum()))
    return result

def independent(z):
    raw,fam,pr,ix,plan=z
    d,u,c=b.apply_case(raw,fam,pr)
    # Independent Python RK4, output units and decision timestamps checked.
    par=d[ix];q=u[ix];cmd=c[ix];offset=b.actions(raw["step"])[ix,plan]
    ja,jl0,k0,c0,kt,kp0,kd,alpha,filt,im0,fc,lag,stream=par
    v=np.zeros(7)
    k=k0*(1+.20*q[3])
    h=[];out=[]
    for t in range(600):
        if t==240 and not stream:v=np.array([.009*q[6],.56*q[8],.009*q[6]-.003*q[7],.42*q[9],0.,0.,.92*q[10]])
        r=max(0.,(t-239.5)/360);kp=kp0*(1+.28*q[1])*(1+.28*r*q[12])
        lim=im0*(1+.5*q[2])*(1+.32*r*q[13])
        jl=jl0*(1+.37*q[0])*(1+.43*q[11]*(t>=240))
        damp=c0*(1+.4*q[4])*(1+.45*r*q[14])
        idx=(t-int(lag))//10
        goal=(cmd[idx] if idx>=0 else 0)+(offset[idx-36] if idx>=36 else 0)
        def rhs(y):
            a,sp,x,w,i,g,m=y
            ts=k*(a-x)+damp*(sp-w)
            target=min(lim,max(-lim,(kp*(g-a)-kd*sp)/kt))
            return np.array([sp,(kt*i-ts-fc*(1+.50*q[5])*m-.016*sp)/ja,w,
                    (ts-.028*w+.05*q[15])/jl,alpha*(target-i)-35*sp,filt*(goal-g),
                    (sp-np.hypot(sp,.02)*m)/.025])
        dt=.001/8
        for _ in range(8):
            g1=rhs(v);g2=rhs(v+g1*dt/2);g3=rhs(v+g2*dt/2);g4=rhs(v+g3*dt)
            v+=dt*(g1+2*g2+2*g3+g4)/6
        a,sp,x,w,i,g,m=v
        if t%10==9 and t<360:h.append([a,i])
        out.append([x,i,k*(a-x)+damp*(sp-w),abs(kp*(g-a)-kd*sp)>=kt*lim,w])
    def burden(a):
        return [abs(a[:,1]).max(),np.mean(a[:,1]**2)**.5,abs(a[:,2]).max(),np.mean(a[:,2]**2)**.5,a[:,3].mean()]
    y=np.array(out);job=y[360:]
    error=(job[:,0]-np.repeat(cmd[36:],10))*1000
    ref=np.r_[np.mean(error**2)**.5,burden(job),burden(y),abs(error).max(),job[-1,0]*1000,job[-1,4]]
    r=b.run(d[ix:ix+1],u[ix:ix+1],c[ix:ix+1],offset[None,None],sub=4)
    return np.r_[abs(np.array(h)-r[0][0]).max(0),abs(ref-r[2][0,0])]
def refine(i):
    raw=b.draws(380001,i,32);g=b.actions(raw["step"])
    rows=[]
    for fam in range(6):
        args=b.apply_case(raw,fam,0)
        y=b.run(*args,g,4)[2]
        t=b.run(*args,g,8)[2]
        def pick(q):
            ok=(q[...,BURDEN]<=q[:,0:1,BURDEN]+1.e-10).all(-1)
            return np.where(ok,q[:,:,0],np.inf).argmin(1)
        rows.append(np.r_[abs(y-t).max((0,1)),(pick(y)!=pick(t)).sum()])
    return np.stack(rows)
def main():
    verify();b.function()
    raw=b.draws(380001,0,32)
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",18))) as pool:
        r=np.stack(list(pool.map(independent,[(raw,j%6,(j//6)%4,j,(7*j)%25) for j in range(24)])))
        z=np.stack(list(pool.map(refine,range(0,256,32))))
    check(np.isfinite(r).all() and r[:,2].max()<.25,"integration")
    summaries={}
    for tag in ('pilot','space'):
        x=assemble(tag)
        summaries[tag]={k:by_group(x[:,i]) for i,k in enumerate(b.FAMILY)}
    report("b2_space",source=b.signature(),fields=b.FIELDS,independent=r.max(0).tolist(),
        refinement=z[:,:,:-1].max((0,1)).tolist(),changes=z[:,:,-1].sum(0).tolist(),results=summaries)
if __name__=="__main__":main()
