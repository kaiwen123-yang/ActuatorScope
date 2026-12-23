"""Streaming P1N. One 48-sample calibration, then carry each compatible physical state and learned tape."""
import os,json,hashlib,time,subprocess as sp,ctypes as ct,fcntl
from pathlib import Path
import torch as t
import numpy as np
import p1k_run as batch
from p1k_run import tr,co,D
from p1k_data import ph,m,controls,SCALES,past
from p1m import p
BASE=p.CPP
# One-frame CPU implementation. Preserve all clock states. Candidate branches only read copies.
SUFFIX=r"""
extern "C" void next(int n,int k,int l,int commit,double* z,double* state,double* old,double* u,double* out){
 for(int row=0;row<n;row++){
 for(int w=0;w<7;w++){
 int id=row*7+w;
 double *d=z+id*10;
 if(!d[9])continue;
 Model p={d[0],d[1],d[2],d[3],d[4],d[5],int(d[6]+.5),int(d[7]+.5),d[8]};
 double *q=state+id*8;
 for(int a=0;a<k;a++){
 X x={q[0],q[1],q[2],q[3],q[4],q[5],q[6],q[7]};
 double prev=old[row];
 for(int j=0;j<l;j++){
 double cmd=u[(row*k+a)*l+j];
 X src=x;
 for(int m=0;m<20;m++){
 for(int r=0;r<4;r++)x=advance(p,x,m<p.lag?prev:cmd,.00025);
 if(m+1==20-p.rx)src=x;
 }
 double val[6]={src.a,src.v,src.i,x.q,mesh(p,x),x.i};
 for(int c=0;c<6;c++)out[((row*k+a)*l+j)*6+c]+=val[c]*d[9];
 prev=cmd;
 }
 if(commit){
 q[0]=x.a;q[1]=x.v;q[2]=x.q;q[3]=x.w;q[4]=x.i;q[5]=x.r;q[6]=x.z;q[7]=x.h;
 }
 }
 }
 }
}
"""
def select(kind):
    p.CPP=BASE
    ph.init(kind)
def library(kind):
    select(kind)
    code=p.CPP.split('FN X record')[0]+SUFFIX
    so=D/'tmp'/('stream'+hashlib.sha256(code.encode()).hexdigest()[:14]+'.so')
    if not so.exists():
        temp=so.with_suffix('.cpp');temp.write_text(code)
        dest=so.with_suffix('.part')
        sp.run(['g++','-shared','-fPIC','-ffp-contract=off','-O3','-std=c++17',str(temp),'-o',str(dest)],check=True)
        dest.replace(so)
    fn=ct.CDLL(str(so)).next
    fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*5;fn.restype=None
    return fn
class Reference:
    def __init__(self,family,z,libs):
        self.family=family
        self.rows=[]
        n=len(z);self.prev=np.zeros(n)
        for i,kind in enumerate(('base','bend')):
            row=np.flatnonzero(family==i)
            if not len(row):continue
            self.rows.append((libs[kind],row,np.ascontiguousarray(z[row],dtype='d'),np.zeros((len(row),7,8))))
    def run(self,u,commit=False):
        n,k,l=u.shape
        assert (k==1 or not commit)and n==len(self.prev)and l>0 and np.isfinite(u).all()
        result=np.zeros((n,k,l,6))
        for fn,rows,z,state in self.rows:
            out=np.zeros((len(rows),k,l,6))
            args=[z,state,np.ascontiguousarray(self.prev[rows]),np.ascontiguousarray(u[rows],dtype='d'),out]
            fn(len(rows),k,l,int(commit),*[v.ctypes.data for v in args])
            result[rows]=out
        if commit:self.prev=u[:,0,-1].astype('d')
        return result.astype('f')

@t.inference_mode()
def calibrate(view,plans):
    assert set(view)=={'commands','rx','valid'} and view['commands'].shape[1]==48
    n=len(plans)
    copies=np.arange(512)%n
    vis={k:v[copies]for k,v in view.items()}
    out=[];sec=[]
    for kind in ('base','bend'):
        select(kind)
        t.cuda.synchronize();tic=time.perf_counter()
        z=ph.h.fit(vis)
        data=ph.h.propagate(vis,plans[copies],z)
        out.append({name:data[name][:n].cpu().numpy()for name in ('theta','cost','physical','wide')})
        sec.append(time.perf_counter()-tic)
    y,c,_,ids,_=controls(*out)
    idx=ids[:,0]
    theta=np.concatenate([a['theta']for a in out],1)[np.arange(n),idx]
    par,pn,_=ph.h.r.clock(ph.h.T(theta[:,None]))
    par[:,:,8]=ph.h.T(np.asarray(ph.BASIC)[idx%5])[:,None]
    z=t.cat([par,pn[:,0,:,None]],2).cpu().numpy()
    return idx//5,z,c,y['best'],sec

def feed(view):
    return t.from_numpy(past(view))
def future(plans,nom):
    return t.from_numpy(np.concatenate([plans[...,None]/.08,nom/SCALES],-1).astype('f'))
def frame(view,i):
    return {k:v[:,i:i+1]for k,v in view.items()}
def summary(arr):
    return {k:float(v)for k,v in zip(('median','p95','p99','maximum'),np.percentile(arr,[50,95,99,100]))}
def now():return time.perf_counter_ns()*.000001
def copylast(a):
    return tuple(v.clone()for v in a)
def prefix(model,x):
    return model.tape.history(x)
def forecast(model,mem,ctx,plan):
    return model.rollout(model.start(mem,ctx),plan)
def effects(z,truth):
    d=1000*(z[...,3]-truth[...,3])
    return dict(abs_mrad=float(np.sqrt(np.mean(d*d,(1,2))).mean()),
                effect_mrad=float(np.sqrt(np.mean((d[:,1:]-d[:,:1])**2,(1,2))).mean()))
@t.inference_mode()
def main():
    co.verify();tr.setup(4611)
    models={k:tr.load(batch.job(k),device='cpu')for k in ('cold','joint')}
    libs={k:library(k)for k in ('base','bend')}
    d=m.read('stream',['commands','rx','valid','plans'])
    plans=d.pop('plans')
    vis={k:v[:,:48]for k,v in d.items()}
    family,z,ctx,check,sec=calibrate(vis,plans)
    ref=Reference(family,z,libs)
    ref.run(vis['commands'][:,None],True)
    initial=ref.run(plans)
    gap=float(abs(initial[...,3]-check[...,3]).max()*1000)
    print('calibration',sec,'CPU/CUDA q max mrad',gap,flush=True)
    assert gap<.5
    x=feed(d);c=t.from_numpy(ctx);n=len(c)
    memories={k:prefix(model,x[:,:48])for k,model in models.items()}
    # At each cut, record the actual next ten issued commands as a given plan, plus alternative plans.
    # No measured future is sent to a branch. Read the other labels only after producing forecasts.
    answers={};maxparity=0.
    for end in range(48,289):
        if end>48:
            ref.run(d['commands'][:,None,end-1:end],True)
            for k,model in models.items():
                memories[k]=model.tape.update(memories[k],x[:,end-1])
        if end%48:continue
        u=plans.copy()
        if end<288:u[:,0]=d['commands'][:,end:end+10]
        nominal=ref.run(u)
        query=future(u,nominal)
        row={'physical':nominal}
        for k,model in models.items():
            y=forecast(model,memories[k],c,query)
            replay=model(x[:,:end],c,query)
            maxparity=max(maxparity,float((replay-y).abs().max()))
            t.testing.assert_close(y,replay,atol=.00025,rtol=.00025)
            row[k]=y.numpy()*SCALES
            t.testing.assert_close(y[:,1,:2],y[:,3,:2],atol=3.e-5,rtol=3.e-5)
        if end==288:
            np.testing.assert_array_equal(nominal,ref.run(u))
            for k,model in models.items():
                row[k+'_last48']=model(x[:,-48:],c,query).numpy()*SCALES
        answers[end]=row
    labels=m.read('stream',['truth','history_label'])
    drift={}
    for end,row in answers.items():
        if end==288:continue
        q=labels['history_label'][:,end:end+10,3]
        drift[str(end)]={k:float(np.sqrt(((v[:,0,:,3]-q)**2).mean(1)).mean()*1000)for k,v in row.items()}
    final={k:effects(v,labels['truth'])for k,v in answers[288].items()}
    print('drift',drift,'last',final,'parity',maxparity,flush=True)
    # Timing uses an actual single input varying across 240 frames. Include feature and plan preparation.
    # Batch calibration time above is not amortized into the per-tick result.
    lat={}
    for k,model in models.items():
        one={name:v[:1]for name,v in d.items()}
        def reset():
            port=Reference(family[:1],z[:1],libs)if k=='joint'else None
            if port:port.run(one['commands'][:,None,:48],True)
            return port,prefix(model,feed({name:v[:,:48]for name,v in one.items()}))
        a=now();port,memory=reset();init=now()-a
        clock=[]
        for i in range(48,288):
            a=now()
            sample=frame(one,i)
            memory=model.tape.update(memory,feed(sample)[:,0])
            if port:port.run(sample['commands'][:,None],True)
            b=now()
            u=plans[:1]
            nom=port.run(u)if port else np.zeros((1,4,10,6),'f')
            query=future(u,nom)
            pred=forecast(model,memory,c[:1],query).numpy()*SCALES
            end=now()
            assert np.isfinite(pred).all()
            clock.append([b-a,end-b,end-a])
        # First 16 live calls are warm-up. Never reset memory at that boundary.
        clocks=np.array(clock[16:])
        lat[k]=dict(init_after_fit_ms=init,warm=16,n=len(clocks),update=summary(clocks[:,0]),
                    branches=summary(clocks[:,1]),total=summary(clocks[:,2]),p99_under20=bool(np.percentile(clocks[:,2],99)<20),
                    over20=int((clocks[:,2]>=20).sum()))
        co.save(D/'scores'/('latency_'+k+'.npz'),ms=np.array(clock))
    # Single observed item with the same pinned solver layout. Only timing; not a new fitted test model.
    one={k:v[:1]for k,v in vis.items()}
    start=now()
    one_family,one_z,one_ctx,_,_=calibrate(one,plans[:1])
    single=now()-start
    assert one_family[0]==family[0]
    np.testing.assert_allclose(one_ctx,ctx[:1],rtol=2e-5,atol=2e-5)
    co.write(D/'reports'/'stream.json',dict(code=co.sha(__file__),models={k:batch.receipt(batch.job(k))['sha']for k in models},
        data=co.sha(m.path('stream')),scope='synthetic streaming CPU one thread after CUDA calibration if required',
        objects=n,frames=288,init_gpu_seconds=sec,single_calibration_ms=single,latency_ms=lat,ref_gap_mrad=gap,
        max_replay_error=maxparity,known_suffix_q_rms_mrad=drift,final=final,base_count=int((family==0).sum())))
    print('N signed',lat,'fit',single,flush=True)
if __name__=='__main__':
    with (D/'state'/'stream.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
