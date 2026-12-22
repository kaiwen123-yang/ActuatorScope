"""Independent RK4 cross-check, integration refinement, and split signatures."""
from common import *
from concurrent.futures import ProcessPoolExecutor
import abc_plant as p, abc_info as I
import math
def reference(params,r,u,b,l):
    ja,jl,k,c,kt,kp,kd,alpha,filter_hz,limit,fc,load,lag,strain,m,v=params
    x=np.array([0.,v,-strain,0.,0.,0.,m])
    def rhs(y):
        a,v,q,w,i,h,z=y
        ts=k*(a-q)+c*(v-w)
        demand=max(-limit,min(limit,(kp*(h-a)-kd*v)/kt))
        return np.array([v,(kt*i-.016*v-ts-fc*z)/ja,w,(ts+ext+load-.028*w)/jl,
            alpha*(demand-i)-35*v,filter_hz*(ref-h),(v-z*math.hypot(v,.02))/.025])
    target=np.repeat(r[:44],10)
    command=target.copy()
    command[240:260]+=(u-1)*r[44];command[280:300]+=(b-1)*r[44]
    hist=[];trace=[];h=.001/8
    for tick in range(440):
        ext=(2*l-1)*r[45] if 305<=tick<369 else 0.
        ref=command[tick-int(lag)] if tick>=lag else 0.
        for _ in range(8):
            k1=rhs(x);k2=rhs(x+h*k1/2);k3=rhs(x+h*k2/2);k4=rhs(x+h*k3)
            x=x+h*(k1+2*k2+2*k3+k4)/6
        if tick<240 and tick%10==9:hist.append(x[[0,4]])
        if tick>=240:trace.append(x.copy())
    a,v,q,w,i,h,z=np.array(trace).T
    return np.array(hist),np.array([1000*np.mean((q-target[240:])**2)**.5,abs(i).max(),
        abs(k*(a-q)+c*(v-w)).max(),(abs(kp*(h-a)-kd*v)>=kt*limit).mean(),1000*q[-1]])
def rk(idx):
    v=I.read("pilot",0);j=(7*idx)%32
    u,b,l=idx%3,(idx//3)%3,idx%2
    h,y=reference(v["p"][idx,j],v["command"][idx],u,b,l)
    return np.r_[abs(v['refh'][idx,j]-h).max(0),abs(v['refy'][idx,j,3*u+b,l]-y)]
def accuracy(ix):
    v=I.read("info",ix)
    params,cmd=v["p"][:16],v["command"][:16]
    fine=p.simulate(params,cmd,8)[-1]
    orig=v["refy"][:16]
    y0=I.price(orig).mean(2);y1=I.price(fine).mean(2)
    ix=np.argmin(y0,2)
    gap=np.take_along_axis(y1,ix[...,None],2)[...,0]-y1.min(2)
    return abs(fine-orig).max((0,1,2,3)),(gap>1.e-7).sum(),gap.max()
def main():
    verify();p.build()
    with ProcessPoolExecutor(18) as pool:
        x=np.array(list(pool.map(rk,range(18))))
        r=list(pool.map(accuracy,range(32)))
    check(np.isfinite(x).all(),"RK4")
    check((x.max(0)<np.array([.001,.05,.4,.05,.05,.08,.4])).all(),"independent mismatch")
    err=np.max([r0[0] for r0 in r],0)
    check((err<np.array([.4,.05,.05,.08,.4])).all(),"refine")
    report("abc_accuracy",independent_max=x.max(0).tolist(),n_independent=len(x),refinement=err.tolist(),
           n_parents=512,worlds=32,winner_changes=int(sum(z[1] for z in r)),
           max_gap=float(max(z[2] for z in r)),source=p.identity())
if __name__=="__main__":main()
