"""Secondary continuous intervention. One calibration, online choice of a compatible inertial state.
All systems read exactly the same observation tape. Transition time is used only in scoring.
"""
from pathlib import Path
import os,sys,time,fcntl,json
import numpy as np
import torch as t
import p1n as n
import p1p_data as d
import p1p_queue as q
import p1p_fit as fit
from p1p_data import D,co
from p1k_data import SCALES,past
from p1p_score import movement,norms
CUTS=tuple(range(48,289,8))
J=np.array([.0038,.005,.0065,.008,.010,.012,.014,.016,.018,.0195])
def code():return [co.sha(__file__),co.sha(n.__file__),*fit.sig('base'),*fit.sig('bend'),co.sha(d.label('stream'))]
def keep(view,s):return {k:v[:,s]for k,v in view.items()}
def columns(values,index):return values[np.arange(len(index)),index]
class LoadState:
    """Always keep the original trajectory as hypothesis zero. Never mix learner predictions."""
    def __init__(self,view,v,libs,family,par,c,early):
        self.c=c.copy()
        count=len(par)
        self.n=count
        self.k=1+len(J)
        self.early=n.Reference(*early,libs)
        self.early.run(view['commands'][:,None],True)
        self.main=n.Reference(np.repeat(family,self.k),np.repeat(par,self.k,0),libs)
        self.j=np.column_stack([par[:,0,0],np.broadcast_to(J,(count,len(J)))])
        a=self.main.run(np.repeat(view['commands'],self.k,0)[:,None],True)
        self.replay=a[:,0,:,:3].reshape(count,self.k,48,3)
        for fn,rows,z,state in self.main.rows:
            z[:,:,0]=self.j.reshape(-1)[rows,None]
        self.cost=np.zeros((count,self.k))
        self.visible=past(view)
        self.extrap=v.copy()
        self.initial=np.zeros(count,dtype=int)
        self.choice=self.initial.copy()
    def update(self,single):
        u=single['commands']
        z=self.main.run(np.repeat(u,self.k,0)[:,None],True)[:,0,0,:3].reshape(self.n,self.k,3)
        held=self.early.run(u[:,None],True)[:,0,0,:3]
        # All predictions above precede consumption of the measurement.
        event=past(single)
        innovation=(z-single['rx'][:,0,None,:])*single['valid'][:,0,None,:]/np.array([.002,.06,.05])
        self.cost=.84*self.cost+np.log1p(.25*innovation**2).mean(-1)
        # Small cost of abandoning the initial inertia, fixed independently of outcomes.
        self.choice=(self.cost+.2*(np.arange(self.k)>0)).argmin(1)
        self.visible=np.concatenate([self.visible[:,1:],event],1)
        self.extrap=np.concatenate([self.extrap[:,1:],held[:,None]],1)
        self.replay=np.concatenate([self.replay[:,:,1:],z[:,:,None]],2)
    def inputs(self,plans,adaptive):
        idx=self.choice if adaptive else self.initial
        context=self.c.copy()
        if adaptive:context[:,0]=2*(columns(self.j,idx)-.003)/.017-1
        pred=self.main.run(np.repeat(plans,self.k,0)).reshape(self.n,self.k,4,10,6)
        nominal=columns(pred,idx)
        rx=self.visible[:,:,1:4]*SCALES[:3];mask=self.visible[:,:,4:]
        def residual(v):return np.arcsinh((rx-v)*mask/np.array([.002,.06,.05],'f'))*.25
        held=np.zeros_like(self.visible[:,:,:1]);held[:,fit.K:]=1
        x=np.concatenate([self.visible,residual(columns(self.replay,idx)),residual(self.extrap)*held,held],-1)
        return x,context,np.concatenate([plans[...,None]/.08,nominal/SCALES],-1)
@t.inference_mode()
def calibrate(view):
    family,z,c,_,sec=n.calibrate(view,np.zeros((len(view['commands']),4,10),'f'))
    # Fit the first 28 frames in each family, independent of suffix commands.
    rows=np.arange(512)%len(z)
    early=[]
    for kind in ('base','bend'):
        n.select(kind)
        theta,cost=fit.fit_early({k:v[rows]for k,v in view.items()})
        early.append((theta[:len(z),0].cpu().numpy(),cost[:len(z)].cpu().numpy()))
    arm=(early[0][1]>early[1][1]).astype(int)
    raw=columns(np.stack([v[0]for v in early],1),arm)
    # Early fit forecasts source-time packets only. Split the total delay with any legal support.
    profiles=np.zeros_like(z)
    profiles[:,0,:9]=raw
    profiles[:,0,7]=np.maximum(0.,raw[:,6]-18.)
    profiles[:,0,6]=raw[:,6]-profiles[:,0,7]
    profiles[:,0,9]=1.
    return family,z,c,arm,profiles
def generate():
    q.tr.setup(4711)
    view=d.read('stream',['commands','rx','valid','plans'])
    plans=view.pop('plans')
    history=keep(view,slice(0,48))
    libs={k:n.library(k)for k in ('base','bend')}
    start=time.monotonic();family,z,c,arm,early=calibrate(history)
    seconds=time.monotonic()-start
    src=n.Reference(arm,early,libs)
    extrap=src.run(history['commands'][:,None])[:,0,:,:3]
    sim=LoadState(history,extrap,libs,family,z,c,(arm,early))
    store={};chosen=[]
    for end in range(48,289):
        if end>48:sim.update(keep(view,slice(end-1,end)))
        if end in CUTS:
            chosen.append(sim.choice.copy())
            for kind in (0,1):
                row=sim.inputs(plans,kind)
                if end==48:
                    if kind==0:first=row
                    else:
                        for a,b in zip(first,row):np.testing.assert_allclose(a,b,rtol=1.e-5,atol=1.e-5)
                for key,arr in zip(('x','c','u'),row):
                    store.setdefault(str(kind)+key,[]).append(arr)
    # No trajectory label loaded until every input is frozen.
    z0,x,u,_,*_=d.simulate('stream')
    labels=[]
    for end in CUTS:
        h,y=d.m.simulate(z0,x[:,:end],u)
        labels.append(y[...,:6].astype('f'))
    np.testing.assert_array_equal(labels[-1],d.read('stream',['truth'])['truth'])
    f=D/'tmp'/'online.npz'
    co.save(f,**{k:np.stack(a)for k,a in store.items()},label=np.stack(labels),
            switch=z0[:,16],choice=np.stack(chosen),family=family,par=z,context=c,arm=arm,early=early,extrap=extrap)
    co.write(D/'state'/'online.json',dict(source=code(),sha=co.sha(f),n=len(z),cuts=CUTS,calibration_batch_sec=seconds))
    print('STREAM FROZEN',len(z),len(CUTS),seconds,flush=True)
def features(pack,k,i):
    return [t.from_numpy(pack[str(k)+key][i])for key in ('x','c','u')]
def analyze(y,pred,cuts,switch):
    a=np.stack([norms(movement(row)-movement(y))for row in pred]).mean(0)
    lag=cuts[:,None]-switch[None]
    # Include each object at most once in each aggregate, even if multiple cuts lie in it.
    result={}
    for key,mask in [('before',lag<=-10),('early',(lag>0)&(lag<=8)),('settling',(lag>8)&(lag<=40)),
                     ('late',lag>40),('last',np.broadcast_to(cuts[:,None]==288,lag.shape))]:
        counts=mask.sum(0)
        assert counts.min()>=1
        v=(a*mask).sum(0)/counts
        result[key]=dict(average=float(v.mean()),tail=float(np.sort(v)[-7:].mean()),n=len(v))
    return result
@t.inference_mode()
def measure(arrays):
    q.tr.setup(4711)
    r=d.read('stream',['commands','rx','valid','plans'])
    v=r.pop('plans')[:1]
    libs={k:n.library(k)for k in ('base','bend')}
    first={k:arr[:1]for k,arr in r.items()}
    base=keep(first,slice(0,48))
    engine=LoadState(base,arrays['extrap'][:1],libs,arrays['family'][:1],arrays['par'][:1],arrays['context'][:1],
                     (arrays['arm'][:1],arrays['early'][:1]))
    model=q.tr.load(q.job('port'),device='cpu')
    samples=[]
    for i in range(48,288):
        a=time.perf_counter_ns()
        engine.update(keep(first,slice(i,i+1)))
        b=time.perf_counter_ns()
        f=engine.inputs(v,True)
        y=model(*[t.from_numpy(x)for x in f]).numpy()*SCALES
        stop=time.perf_counter_ns()
        samples.append([(b-a)*1e-6,(stop-b)*1e-6,(stop-a)*1e-6])
        assert np.isfinite(y).all()
        if i+1 in CUTS:
            for side,value in zip(features(arrays,1,CUTS.index(i+1)),f):
                np.testing.assert_allclose(value,side[:1].numpy(),rtol=1.e-5,atol=1.e-5)
    times=np.array(samples)
    co.save(D/'tmp'/'latency.npz',ms=times)
    return dict(n=224,excluded=16,scope='D57 CPU one thread after initial calibration, 11 inertia hypotheses',
        update=n.summary(times[16:,0]),roll=n.summary(times[16:,1]),total=n.summary(times[16:,2]),
        over20=int((times[16:,2]>=20).sum()))
@t.inference_mode()
def score():
    q.tr.setup(4711)
    meta=json.loads((D/'state'/'online.json').read_text())
    f=D/'tmp'/'online.npz'
    assert meta['source']==code() and meta['sha']==co.sha(f)
    with np.load(f)as ar:box={k:ar[k]for k in ar.files}
    results={};weights={}
    for mode in ('physics','port','gru','attention'):
        models=[] if mode=='physics'else [q.tr.load(q.job(mode,seed=s),device='cpu')for s in q.tr.SEEDS]
        if models:weights[mode]=[q.tr.receipt(q.job(mode,seed=s))['sha']for s in q.tr.SEEDS]
        for kind in (0,1):
            preds=[]
            for model in (models or [None]):
                rows=[]
                for i in range(len(CUTS)):
                    x,c,u=features(box,kind,i)
                    y=(u[...,1:]if model is None else model(x,c,u)).numpy()*SCALES
                    np.testing.assert_allclose(y[:,1,:2],y[:,3,:2],rtol=.0001,atol=.0001)
                    assert np.isfinite(y).all()
                    rows.append(y)
                preds.append(np.stack(rows))
            name=mode+('_adaptive'if kind else '_fixed')
            results[name]=analyze(box['label'],preds,np.asarray(CUTS),box['switch'])
            print(name,results[name]['last'],flush=True)
    out=D/'reports'/'stream.json'
    co.write(out,dict(source=code(),input=meta,latency=measure(box),results=results,weights=weights,
               hardware=False,scope='secondary synthetic stability and online tracking of inertia hypotheses'))
    co.write(D/'state'/'stream.json',dict(code=code(),sha=co.sha(out)))
if __name__=='__main__':
    co.verify()
    with (D/'state'/'online.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        {'generate':generate,'score':score}[sys.argv[1]]()
