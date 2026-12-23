"""A/B/C streaming entry. Start with 48 packets, then accept or forecast without any teacher files."""
from pathlib import Path
import numpy as np,torch as t,time,json,fcntl
import p1r_score as s
import p1r_probe as probe
import p1n as reference
from p1r_score import tr,q,A,C,co,d,D,SCALE
from p1r_world import INERTIA,W,fit
def sign():return [co.sha(__file__),co.sha(reference.__file__),*probe.signature()]
@t.inference_mode()
def calibrate(commands,packets):
    assert commands.shape==(48,)and packets.shape==(48,3)
    assert np.isfinite(commands).all()and np.isfinite(packets).all()
    tile=lambda a:np.repeat(a[None],512,axis=0)
    values=[]
    for k in ('base','bend'):
        reference.select(k)
        out=fit.estimate(dict(commands=tile(commands),rx=tile(packets)))
        values.append({key:val[:1].cpu().numpy()for key,val in out.items()})
    which=int(values[1]['score'][0]<values[0]['score'][0])
    a=values[which]
    j=np.array([[a['par'][0,0,0],*INERTIA]],dtype='f')
    state=np.column_stack([a['coordinates']*2-1,a['par'][:,0,8],which,np.log1p(a['score'])]).astype('f')
    return which,a['par'],a['mass'],j,state
class Online:
    """One synthetic plant. CPU controlled rollouts after optional CUDA calibration."""
    @t.inference_mode()
    def __init__(self,model,commands,packets,calibration=None,libs=None):
        if calibration is None:calibration=calibrate(commands,packets)
        if libs is None:libs={k:reference.library(k)for k in ('base','bend')}
        family,par,mass,self.j,c=calibration
        profile=np.concatenate([par,mass[...,None]],2)
        self.plant=reference.Reference(np.full(W,family),np.repeat(profile,W,axis=0),libs)
        self.plant.run(np.broadcast_to(commands,(W,1,48)),True)
        for _,rows,z,_ in self.plant.rows:z[:,:,0]=self.j[0,rows,None]
        self.model=model
        self.state=model.initial(t.from_numpy(c))
        self.cost=np.zeros((1,W),'f')
        self.weight=A.posterior(self.cost)
        self.pending=None
    def worlds(self,plans,commit=False):
        plans=np.asarray(plans,dtype='f')
        assert plans.ndim==2 and np.isfinite(plans).all()
        return self.plant.run(np.broadcast_to(plans,(W,*plans.shape)),commit).transpose(1,2,0,3)
    @t.inference_mode()
    def predict_step(self,issued):
        if self.pending is not None:raise RuntimeError('consume or mask the preceding packet first')
        cmd=np.array([[issued]],'f')
        worlds=self.worlds(cmd,True)
        x=A.features(cmd,worlds,self.weight[:,None],self.j)
        before=t.from_numpy(x)
        self.state,y,_=self.model.scan(self.state,before)
        self.pending=(worlds,before[:,0],y[:,0])
        return y[0,0].numpy()*SCALE
    @t.inference_mode()
    def consume(self,packet=None):
        if self.pending is None:raise RuntimeError('no outstanding sample')
        worlds,x,forecast=self.pending
        if packet is not None:
            rx=np.asarray(packet,dtype='f')
            assert rx.shape==(3,) and np.isfinite(rx).all()
            self.cost=A.evidence(rx[None,None],worlds,self.cost)[:,-1]
            self.weight=A.posterior(self.cost)
            center=(worlds[:,0]*self.weight[:,:,None]).sum(1)/SCALE
            row=t.from_numpy(np.concatenate([rx[None]/SCALE[:3],center,np.ones((1,1),'f')],1))
            if self.model.mode=='gru':self.state=(*self.state[:2],row)
            else:self.state=self.model.observe(self.state,x,forecast,row)
        self.pending=None
    @t.inference_mode()
    def forecast(self,plans):
        if self.pending is not None:raise RuntimeError('finish packet handling before branching')
        plans=np.asarray(plans,dtype='f')
        signals=self.worlds(plans)
        features=A.features(plans[None],signals[None],self.weight[:,None,None],self.j)
        predicted=self.model.forecast(self.state,t.from_numpy(features)).numpy()*SCALE
        return predicted[0]
    def compare(self,plans):
        pred=self.forecast(plans)
        return dict(y=pred,open=int(C.choose(pred[None],False)[0]),guard=int(C.choose(pred[None],True)[0]))
    def suggest(self,pulses,plans):
        # All proposed branches start from identical state and queue. No future observations.
        assert pulses.shape==(3,4)and plans.shape==(4,10)
        paths=np.concatenate([np.repeat(pulses,4,axis=0),np.tile(plans,(3,1))],1)
        all_paths=self.worlds(paths).reshape(3,4,14,W,6)
        wait=self.forecast(paths[:4])[:,4:]
        k,ambiguity,utility=probe.decide(self.weight,all_paths[None,:,0,:4],all_paths[None,:,:,4:],wait[None])
        return int(k[0]),float(ambiguity[0]),utility[0]
def timing(values):
    a=np.array(values)[12:]
    return dict(n=len(a),warm=12,median=float(np.median(a)),p95=float(np.percentile(a,95)),
                p99=float(np.percentile(a,99)),maximum=float(a.max()),over20=int((a>20.).sum()))
def clock():return time.perf_counter_ns()/1e6
@t.inference_mode()
def check():
    co.verify();tr.setup(4811);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    libs={k:reference.library(k)for k in ('base','bend')}
    report={};drift=[]
    for tag,index in [('normal',1),('up',1),('rest60',1)]:
        b=d.load(tag,['commands','rx','plans'])
        u,rx,plans=[b[k][index]for k in ('commands','rx','plans')]
        start=clock();cal=calibrate(u[:48],rx[:48]);elapsed=clock()-start
        # Calibrate directly from visible packets, then check the cached physics, never the reverse.
        family,par,mass,j,c=A.world.bank(tag)
        assert family[index]==cal[0]
        np.testing.assert_allclose(c[index],cal[-1][0],atol=2e-5,rtol=2e-5)
        for mode in ('joint','gru'):
            spec=q.spec(mode)
            model=tr.load(spec,device='cpu')
            state=Online(model,u[:48],rx[:48],cal,libs)
            ts=[];err=[]
            for i in range(48,160):
                start=clock()
                state.predict_step(u[i]);state.consume(rx[i])
                tick=state.compare(plans[-1])
                ts.append(clock()-start)
                assert np.isfinite(tick['y']).all()
                if i+1 in d.CUTS:
                    at=d.CUTS.index(i+1)
                    z=state.forecast(plans[at])
                    np.testing.assert_array_equal(z,state.forecast(plans[at]))
                    perm=[1,0,3,2]
                    np.testing.assert_allclose(z[perm],state.forecast(plans[at,perm]),atol=1.e-5,rtol=1.e-5)
                    with np.load(s.path(spec))as a:cached=a[tag][index,at]
                    err.append(float(np.max(np.abs(z[...,3]-cached[...,3]))*1000.))
            try:state.consume(rx[-1])
            except RuntimeError:pass
            else:raise AssertionError('duplicate')
            report[tag+'_'+mode]=dict(calibration_ms=elapsed,clock=timing(ts),max_load_mrad=err,
                weights=tr.receipt(spec)['sha'])
            print(tag,mode,report[tag+'_'+mode],flush=True)
    # The same transition without observations must reproduce an autonomous branch.
    for mode in ('joint','gru'):
        model=tr.load(q.spec(mode),device='cpu')
        agent=Online(model,u[:48],rx[:48],cal,libs)
        path=u[48:58]
        a=agent.forecast(path[None])[0]
        b=[]
        for issued in path:
            b.append(agent.predict_step(issued));agent.consume()
        np.testing.assert_allclose(a,b,rtol=5.e-5,atol=5.e-5)
        drift.append(float(np.max(abs(a-b))))
        agent.suggest(np.asarray([[0,0,0,0],[.045,.045,-.022,0],[-.045,-.045,.022,0]],'f'),plans[-1])
    co.write(D/'reports'/'online.json',dict(source=sign(),hardware=False,scope='CPU reference after CUDA calibration',
                checks=report,masked_drift=drift))
if __name__=='__main__':
    with (D/'state'/'live.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check()
