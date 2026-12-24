"""Independent NumPy quadrature, common action, and sampled-plan regression checks."""
import numpy as np
import torch as t

from base37 import D,write,sign,rms
import interval37 as env
import task37 as task
from mpc37 import Observer,loadnet,plan
from bank37 import tensor


def independent(initial,model,delay,commands,error,sub):
    j,k,b,c,f,l,eta,bias,hard,coupling,pole,limit,drag,lag=np.moveaxis(model.astype(float),-1,0)
    n,width,h,g=commands.shape
    assert g==8
    def torque(x):
        a,v,q,w=x[...,:4].transpose(3,0,1,2)
        raw=a-q
        d=raw-np.clip(raw,-b[:,None]*(1.-bias[:,None]),b[:,None]*(1.+bias[:,None]))
        return k[:,None]*d*(1.+hard[:,None]*np.minimum(4.,1e4*d*d))+c[:,None]*np.minimum(1.,abs(d)/.0006)*(v-w)
    def rhs(x,u):
        a,v,q,w,i,r,z,hs=np.moveaxis(x,-1,0)
        tau=torque(x)
        dry=f[:,None]*(z+eta[:,None]*(hs-z))*(1.+coupling[:,None]*np.minimum(2.,abs(tau)))
        request=(22*(r-a)-.17*v)/.6
        rel=l[:,None]/(1.+100*w*w)
        return np.stack([v,(.6*i-tau-.025*v)/.00145,w,(tau-.055*w-dry-drag[:,None]*abs(w)*w)/j[:,None],
              800*(np.clip(request,-limit[:,None],limit[:,None])-i)-12*v,pole[:,None]*(u-r),
              (w-abs(w)*z)/.014-rel*z,(w-abs(w)*hs)/.045-.13*rel*hs],-1)
    dt=.001/sub
    x=np.broadcast_to(initial[:,None],(n,width,g,8)).astype(float)
    all_inputs=np.concatenate([np.broadcast_to(delay[:,None],(n,width,2,g)),commands],2)
    trajectory=[np.stack([torque(x),x[...,4]],-1)]
    for tick in range(h*20+6):
        use=np.minimum(h+1,2+(tick-lag.astype(int))//20)
        u=np.take_along_axis(all_inputs,use[:,None,None,:],axis=2)[:,:,0]
        for _ in range(sub):
            x=x+dt*rhs(x+.5*dt*rhs(x,u),u)
            trajectory.append(np.stack([torque(x),x[...,4]],-1))
    raw=np.stack(trajectory,-2)
    t0=np.arange(20*h*sub+1)/(20*sub)
    at=np.minimum(t0.astype(int),h-1)
    increments=np.pad(error.astype('d'),((0,0),(0,0),(1,0),(0,0),(0,0))).transpose(0,1,3,2,4)
    drift=increments[:,:,:,at]+(increments[:,:,:,at+1]-increments[:,:,:,at])*(t0-at)[:,None]
    vals=[]
    for ph in range(7):
        start=np.clip(ph,np.maximum(0,lag-18),np.minimum(6,lag-1)).astype(int)*sub
        ticks=start[:,None,:,None]+np.arange(len(t0))
        trace=np.take_along_axis(raw,ticks[...,None],axis=3)+drift
        tau=trace[...,0]
        amps=trace[...,1]
        def norm(q):
            v=q*q
            return np.sqrt(((v[...,1:]+v[...,:-1])*.5).mean(-1))
        vals.append(np.stack([abs(amps).max(-1),norm(amps),abs(tau).max(-1),norm(tau)],-1))
    return np.stack(vals,3)


@t.inference_mode()
def main():
    rng=np.random.default_rng(3700007)
    a=task.public('pilot')
    n=16
    q=tuple(a[k][:n]for k in ('xs','ms','delay'))
    u=rng.uniform(-.075,.075,(n,4,10,8)).astype('f')
    inc=rng.normal(size=(*u.shape,2)).astype('f')*.04
    pred=env.quadrature(*map(tensor,(*q,u,inc)),7,4).cpu().numpy()
    score=independent(*q,u,inc,4)
    error=abs(pred-score).max((0,1,2,3))
    np.testing.assert_allclose(pred,score,rtol=5e-4,atol=.00015)
    model_check={}
    for name,seed in [('cloud',0),('equal',5011),('gru37',6101)]:
        model=loadnet(name,seed)
        b=Observer(name,model,a,slice(0,16))
        ref=tensor(a['ref'][:16,:10])
        old=plan(b,ref)
        new=env.choose(b,ref,'sample')
        t.testing.assert_close(old[:,:4],new[:,:4],atol=1.e-6,rtol=1.e-6)
        proxy=env.choose(b,ref,'both')
        assert t.isfinite(proxy).all()
        assert (proxy[:,7].abs()<1.e-6).all()
        model_check[name]=dict(n=n,shape_gap=float(abs(old[:,:4]-new[:,:4]).max()),
                             dense_different=int((abs(proxy[:,0]-old[:,0])>1.e-7).sum()))
    result=dict(rows=pred.size,max_by_field=error.tolist(),examples=model_check,
                source=sign(__file__,env.__file__))
    print(result,flush=True)
    write(D/'interval'/'test.json',result)


if __name__=='__main__':
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    main()
