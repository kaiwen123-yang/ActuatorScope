"""Fit a preparation policy using only out-of-fold continuation choices and the common three-packet history."""
from mx_tabfit import VARIANTS,FOLDS,SEEDS,STEPS,train,torch,restore,evaluate,labels,value,folds,net
import numpy as np
DECISIONS=("joint","active_mask","neutral","neutral_mask","natural","natural_mask",
       "positive","positive_mask","negative","negative_mask","uncross","history","prices")
def firstfit(x,oof,y):
    # No observation made after preparation reaches this design matrix.
    z=np.asarray(x,float);out={}
    mu=z.mean(0);std=z.std(0).clip(1.e-6)
    a=((z-mu)/std).clip(-5.,5.)
    center=a.mean(0);a-=center
    observed=value(labels(y))
    for k in VARIANTS:
        j=oof[k].argmax(-1)
        f=np.take_along_axis(observed,j[...,None],-1)[...,0]
        outcome=f.mean(1)
        target=(outcome[:,1:]-outcome[:,:1]).reshape(len(z),4)
        b=target.mean(0)
        B=np.linalg.solve(a.T@a+len(x)*.15*np.eye(a.shape[1]),a.T@(target-b))
        out["weights_"+k]=B;out["offset_"+k]=b
    out.update(mu=mu,std=std,center=center)
    return out
def initial(features,params,k):
    f=np.asarray(features,float)
    a=((f-params["mu"])/params["std"]).clip(-5.,5.)-params["center"]
    q=a@params["weights_"+k]+params["offset_"+k]
    v=q.reshape(*f.shape[:-1],2,2)
    return np.concatenate((np.zeros_like(v[...,:1,:]),v),-2)
def prepare(pre,params):
    a={k:initial(pre,params,k).argmax(-2)for k in VARIANTS}
    pulse=a["joint"][...,1];none=np.zeros_like(pulse)
    return dict(joint=pulse,active_mask=pulse,neutral=a["joint"][...,0],neutral_mask=a["joint"][...,0],
           natural=none,natural_mask=none,positive=none+1,positive_mask=none+1,negative=none+2,negative_mask=none+2,
           **{k:a[k][...,1]for k in VARIANTS if k!="joint"})
def current(models0,contexts,features,pulses):
    # Every row comes from its own branch. Rank across actions within that branch only.
    score=evaluate(models0,contexts,features)
    score[...,0]=np.where(pulses==0,0.,score[...,0])
    return score.argmax(-1),score
def select(pre,context,features,prior,models0,inspect=False):
    choices=prepare(pre,prior)
    I=np.arange(len(pre));items=[];rates=[];gap=0.
    for method in DECISIONS:
        gain=choices[method]
        t=int(not method.endswith("_mask"))
        k=method if method in VARIANTS else "joint"
        x=context[I,gain,t];v=features[I,gain,t]
        u,s=current(models0[k],x,v,gain)
        items.append(np.stack([gain,np.full_like(gain,t),u],1));rates.append(s)
        if inspect:
            # Each alternative prescription can be re-run as a single isolated sample.
            for j in range(min(2,len(I))):
                one,small=current(models0[k],x[j:j+1],v[j:j+1],gain[j:j+1])
                gap=max(gap,float(abs(small[0]-s[j]).max()))
                assert one[0]==u[j] or abs(s[j,u[j]]-s[j,one[0]])<2.e-5
    return np.stack(items,1),np.stack(rates,1),gap
def calibration(data,cross,prior,models0):
    n=len(data["pre"]);p=np.repeat(data["pre"],2,0)
    a,b,g=select(p,data["context"].reshape(n*2,3,2,-1),data["features"].reshape(n*2,3,2,5,-1),prior,models0,True)
    labels0=labels(data["labels"]).reshape(n*2,3,2,5,-1)
    rows=[];values={}
    for j,k in enumerate(DECISIONS):
        x,t,u=a[:,j].T
        assert np.array_equal(x[::2],x[1::2])
        z=labels0[np.arange(len(p)),x,t,u].reshape(n,2,-1)
        q=value(z).mean(1);values[k]=q
        rows.append(dict(version=k,parents=n,positive=int((x[::2]==1).sum()),negative=int((x[::2]==2).sum()),
              stay=int((u==0).sum()),different=int((u[::2]!=u[1::2]).sum()),
              task=int(z[:,:,1].all(1).sum()),full=int(z[:,:,0].all(1).sum()),high=int(z[:,:,2].any(1).sum()),utility=q.mean()))
    return rows,g
