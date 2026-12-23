"""Build the protected offline two-decision branch bank. No trajectory labels are loaded here."""
import os,sys,time,fcntl,ctypes as ct,hashlib,json,subprocess as sp
import torch as t,numpy as np
import p1t_active_data as data
import p1t_coordinates as frames
import p1t_evidence as feat
import p1t_fit as fit
from p1t_beam import M,d,co,D,T,design
from p1t_active_data import P,G,K,H,R,ROOTS
from p1t_data import SCALE
BLOCK=64
METHODS={'assumed':(K,0),'read':(G,0),'skipped':(G,1),'blind':(1,2)}
HYPOTHESIS=M.CXX+r"""
__global__ void possible(int n,const M *initial,const float *u,const float *probe,float *out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n*9*9)return;
 int r=i/81,b=i%9,a=(i/9)%9;
 M p=initial[r];X x={};
 for(int j=0;j<144;j++)x=frame(p,x,u+144*r,j,4);
 if(b==1)p.j=.005f;
 if(b==2)p.j=.017f;
 if(b==3){p.f*=.55f;p.l*=1.80f;}
 if(b==4){p.f*=1.80f;p.l*=.55f;}
 if(b==5){p.k*=.65f;p.b*=1.54f;}
 if(b==6){p.k*=1.40f;p.b*=.71f;}
 if(b==7)p.lag=fmaxf(1.f,p.lag-3.f);
 if(b==8)p.lag=fminf(24.f,p.lag+3.f);
 float previous=u[144*r+143],earlier=u[144*r+142];
 for(int j=0;j<16;j++){
   float v=probe[(r*9+a)*16+j];
   x=advance(p,x,earlier,previous,v,4);
   project(p,x,previous,v,out+(i*16+j)*6);
   earlier=previous;previous=v;
 }
}
extern "C" int run(int n,const M *initial,const float *u,const float *probe,float *out,cudaStream_t st){
 possible<<<(n*81+127)/128,128,0,st>>>(n,initial,u,probe,out);
 return int(cudaGetLastError());
}
"""
def sign():return [co.sha(__file__),*data.sign(),*frames.source(),*feat.source()]
def signature(tag):return [co.sha(data.path('visible',tag)),*sign()]
def packet_version(tag,kind):
    digests=[co.sha(data.path('model',tag))]
    if kind in ('read','skipped'):digests+=[co.sha(data.path('packet',tag))]
    return [*digests,*signature(tag)]
def common(tag):return data.get('model',tag,signature(tag))
def blocks(tag):
    n=ROOTS[tag][1]
    return tuple(range(0,n,BLOCK))
def ident(tag,i):return f'{tag}_{i:04}'
def packed(tag,i,name):
    return data.get(name,ident(tag,i),packet_version(tag,name))
def imagined(par,u,probe):
    n=len(u)
    assert u.shape==(n,144)and probe.shape==(n,9,16)and par.shape==(n,14)
    fn=M.compile_lib(HYPOTHESIS,'plausible').run
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*5;fn.restype=ct.c_int
    result=t.empty((n,P,K,16,6),device='cuda')
    args=(T(par),T(u),T(probe),result)
    assert fn(n,*[v.data_ptr()for v in args],t.cuda.current_stream().cuda_stream)==0
    return result.cpu().numpy()
def rollout(par,u,rx,plans,skip):
    n=len(par)
    assert u.shape==(n,160)and rx.shape==(n,160,3)and plans.shape==(n,3,8,10)and par.shape==(n,14)
    code=frames.SRC.replace('if(lane==ix){','if(j>=12 && j<'+str(12+skip)+')ix=0; if(lane==ix){')
    assert code!=frames.SRC
    fn=M.compile_lib(code,'missing').forecast
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*14;fn.restype=ct.c_int
    make=lambda *shape:t.empty((n,*shape),device='cuda')
    prior=make(112,8,6);replay=make(14,8,8,3);cost=make(14,8,2);prop=make(14,8,7)
    state=make(3,8,8);model=make(3,8,14);result=make(3,8,10,8,6);taps=make(14,8,8)
    args=[T(par),T(u),T(rx),T(design()),T(plans),prior,replay,cost,prop,state,model,result,taps]
    assert fn(n,*[v.data_ptr()for v in args],t.cuda.current_stream().cuda_stream)==0
    # When observations are masked, lane zero coasts, without a candidate change.
    # The skipped blocks must also be omitted from the evidence accumulator.
    visible=[*range(12),*range(12+skip,14)]
    selected=prop.cpu().numpy()
    assert not selected[:,12:12+skip,:,6].any()
    z=feat.evidence(rx[:,48:].reshape(n,14,8,3)[:,visible],replay.cpu().numpy()[:,visible],
        selected[:,visible],cost.cpu().numpy()[:,visible],par)
    a=np.zeros((n,14,8,feat.FEATURES),'f');a[:,visible]=z
    gy=taps.cpu().numpy()/np.tile(np.array([.08,3.,.08,3.],'f'),2)
    gy[:,12:12+skip]=0.
    v=prior.cpu().numpy()
    h=np.concatenate([u[:,48:,None]/.08,(v/SCALE).reshape(n,112,48)],-1)
    f=np.concatenate([plans[:,2,:,:,None]/.08,(result[:,2].cpu().numpy()/SCALE).reshape(n,8,10,48)],-1)
    return dict(coast=h,received=rx[:,48:]/SCALE[:3],supports=a,taps=gy,branch=f)
def calibrate(tag):
    vis=data.get('visible',tag)
    assert set(vis)=={'u','rx','plans','probes'}
    u=vis['u'];rx=vis['rx'];n=len(u)
    start=fit.bank.calibrate(u[:,:48],rx[:,:48])
    calibrated=M.refine(start,u[:,:48],rx[:,:48])
    par=calibrated['param']
    context=np.column_stack([2*calibrated['normalized']-1.,np.log1p(calibrated['residual']),np.log1p(calibrated['score'])]).astype('f')
    signals=imagined(par,u,vis['probes'])
    # These are counterfactual sensors generated with the estimated model, before any observation.
    masked=rollout(par,np.pad(u,((0,0),(0,16))),np.pad(rx,((0,0),(0,16),(0,0))),
            np.zeros((n,3,8,10),'f'),2)
    result=dict(context=context,param=par,imagined=signals,coast=masked['coast'][:,:96],
           received=masked['received'][:,:96],supports=masked['supports'][:,:12],taps=masked['taps'][:,:12],**vis)
    data.store('model',tag,signature(tag),**result)
def synth(x):
    return (np.rint(x['imagined'][...,:3]/d.p.UNIT)*d.p.UNIT).astype('f')
def extend(x,obs,skip,check=False):
    n,nprobe,hyp=obs.shape[:3]
    assert nprobe==P and obs.shape[-2:]==(16,3)
    rows=np.repeat(np.arange(n),P*hyp);action=np.tile(np.repeat(np.arange(P),hyp),n)
    out=[]
    for i in range(0,len(rows),768):
        ids=rows[i:i+768];which=action[i:i+768]
        cmd=np.column_stack((x['u'][ids],x['probes'][ids,which]))
        suffix=obs.reshape(-1,16,3)[i:i+768].copy()
        suffix[:,:8*skip]=0.
        rx=np.concatenate([x['rx'][ids],suffix],axis=1)
        plans=np.broadcast_to(x['plans'][ids,None],(len(ids),3,8,10))
        b=rollout(x['param'][ids],cmd,rx,plans,skip)
        for k in ('coast','received','supports','taps'):
            point=x[k].shape[1]
            if check:np.testing.assert_array_equal(b[k][:,:point],x[k][ids])
            b[k]=b[k][:,point:].copy()
        if check:
            # No new sensor can affect the pre-update physical trajectory for the same eight ticks.
            for j in range(min(4,len(ids))):
                sel=(ids==ids[j])&(which==which[j])
                np.testing.assert_array_equal(b['coast'][sel,:8],np.repeat(b['coast'][j:j+1,:8],sel.sum(),axis=0))
        out.append(b)
    return {k:np.concatenate([x[k]for x in out]).reshape(n,P,hyp,*out[0][k].shape[1:])for k in out[0]}
def build(tag,kind):
    hyp,skip=METHODS[kind]
    x=common(tag)
    if kind=='assumed':r=synth(x)
    elif kind=='blind':r=np.zeros((len(x['context']),P,1,H,3),'f')
    else:r=data.get('packet',tag)['measured']
    assert r.shape==(len(x['context']),P,hyp,H,3)
    for i in blocks(tag):
        label=ident(tag,i)
        f=data.path(kind,label)
        if f.with_suffix('.json').exists():packed(tag,i,kind);continue
        sub={k:v[i:i+BLOCK]for k,v in x.items()}
        result=extend(sub,r[i:i+BLOCK],skip,tag=='pilot')
        if tag=='pilot'and kind=='skipped':
            alt=r[:3].copy();alt[:,:,:,:8]*=-3.
            z=extend({k:v[:3]for k,v in x.items()},alt,skip,True)
            for k in z:np.testing.assert_array_equal(z[k],result[k][:3])
        data.store(kind,label,packet_version(tag,kind),**result)
    co.write(R/'state'/(tag+'_'+kind+'.json'),dict(version=packet_version(tag,kind),
           files={ident(tag,k):co.sha(data.path(kind,ident(tag,k)))for k in blocks(tag)}))
    print('PACKED',tag,kind,hyp,skip,time.strftime('%T'),flush=True)
def main():
    M.setup()
    with (R/'state'/'prep.lock').open('a')as g:
        fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for tag in ROOTS:
            if not data.path('model',tag).with_suffix('.json').exists():calibrate(tag)
            for name in METHODS:build(tag,name)
        co.write(R/'state'/'prepared.json',dict(code=sign(),files={k+'_'+w:co.sha(R/'state'/(k+'_'+w+'.json'))for k in ROOTS for w in METHODS}))
if __name__=='__main__':main()
