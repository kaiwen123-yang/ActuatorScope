"""P1 training diagnosis only. Compare source/end/mean residuals on the identical physical references."""
import ctypes as ct
import fcntl
from functools import lru_cache
import hashlib
import os
import subprocess
import sys
import torch as t
import numpy as np
from base37 import D,SCALE,sha,get,load,write,save,sign,rms,pair
from comparison37 import summarize
import draw37 as draw
import plant37 as sim
import bank37 as bank

ROOT=D/'moments'
TAGS=('train00','train02','train25','train47')
SOURCE=bank.chart.M.CXX+r"""
// The state supplied by the bank is at the packet source. Shift the start and
// end of the physical integration by rx, leaving total command lag unchanged.
__global__ void integrate(int n,int a,int h,int sub,const X* states,const M* parameters,
        const float* delayed,const float* commands,float* out){
 int id=blockIdx.x*blockDim.x+threadIdx.x;
 if(id>=n*a*8)return;
 int row=id/(a*8),g=id%8,slot=id/8;
 M p=parameters[row*8+g];
 int lag=int(p.lag+.5f);
 int begin=max(0,lag-18),end=min(6,lag-1);
 float dt=.001f/sub;
 for(int rx=begin;rx<=end;rx++){
    X x=states[row*8+g];
    float sum=0.f;
    for(int tick=0;tick<20*h+rx;tick++){
        int s=tick-lag;
        float u=(s<0)?delayed[(row*2+(s>=-20))*8+g]:commands[slot*h+s/20];
        for(int k=0;k<sub;k++){
            X tmp=add(x,rhs(p,x,u),dt*.5f);
            if(tick>=rx)sum+=torque(p,tmp);
            x=add(x,rhs(p,tmp,u),dt);
        }
        if(tick>=rx && (tick+1-rx)%20==0){
           int j=(tick-rx)/20;
           float* z=out+((slot*h+j)*8+g)*6;
           float v=1.f/(end-begin+1);
           z[0]+=v*x.q;z[1]+=v*torque(p,x);z[2]+=v*x.i;
           z[3]+=v*x.w;z[4]+=v*sum/(20*sub);z[5]+=v*x.v;
           sum=0.f;
        }
    }
 }
}
extern "C" int moments(int n,int a,int h,int sub,const X* states,const M* parameters,
                 const float* delayed,const float* commands,float* out,cudaStream_t stream){
 integrate<<<(n*a*8+127)/128,128,0,stream>>>(n,a,h,sub,states,parameters,delayed,commands,out);
 return int(cudaGetLastError());
}
"""


@lru_cache(None)
def code():
    arch='sm_'+''.join(map(str,t.cuda.get_device_capability()))
    key=hashlib.sha256((SOURCE+arch).encode()).hexdigest()[:16]
    so=D/'tmp'/('moments_'+key+'.so')
    with (D/'tmp'/'moments.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not so.exists():
            src=so.with_suffix('.cu')
            tmp=so.with_suffix('.part')
            src.write_text(SOURCE)
            subprocess.run([os.getenv('NVCC','/usr/local/cuda/bin/nvcc'),'-arch='+arch,'--fmad=false',
                         '-Xcompiler','-fPIC','-std=c++17','-O3','-shared',str(src),'-o',str(tmp)],check=True)
            tmp.replace(so)
    fn=ct.CDLL(str(so)).moments
    fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*6
    fn.restype=ct.c_int
    return fn


def physical(bank_data,commands,sub=4):
    n,a,h=commands.shape
    z=t.zeros((n,a,h,8,6),device='cuda')
    bank.call(code(),[n,a,h,sub],[*(bank.tensor(bank_data[k])for k in ('xs','ms','delay')),
                                 bank.tensor(commands),z])
    return z.cpu().numpy()


def objects(tag):
    assert tag in ('pilot','valid',*draw.TRAIN)
    v,h=draw.basic_paths(tag)
    meta=get(D/'meta'/f'{tag}.raw.json')
    assert sha(v)==meta['visible'] and sha(h)==meta['teacher']
    b=bank.path(tag)
    assert sha(b)==get(b.with_suffix('.json'))['sha']
    return load(v,'commands','plans'),load(h,'param','end','truth'),load(b,'xs','ms','delay','plans','evidence')


def target(vis,z,sub=4):
    u=vis['commands']
    wave,_=sim.forks(z['param'],z['end'],u[:,-1],u.shape[1],vis['plans'],sub)
    if sub==4:
        np.testing.assert_array_equal(wave[...,:6].astype('f'),z['truth'])
    return wave


def features(y):
    # Source angle and source velocity are at the *same* instant. At the load
    # the independent object supplies both endpoint rate and interval-mean shaft.
    drive=y[...,1:,1]-np.diff(y[...,0],axis=2)/.02
    load=y[...,1:,8]-np.diff(y[...,3],axis=2)/.02
    shaft=y[...,1:,4]-y[...,1:,9]
    return dict(drive_rate=drive,load_rate=load,shaft=shaft)


def diagnostics(tag):
    v,z,b=objects(tag)
    truth=target(v,z)
    nominal=b['plans'][...,1:].reshape(*v['plans'].shape,8,6)*SCALE
    phys=physical(b,v['plans'])
    np.testing.assert_allclose(phys[...,:3],nominal[...,3:6],atol=1.4e-5,rtol=1.e-5)
    w=b['evidence'][:,-1,:,16].astype('d')
    np.testing.assert_allclose(w.sum(1),1.,atol=2.e-6)
    reference=np.zeros_like(truth)
    reference[...,:6]=(nominal*w[:,None,None,:,None]).sum(3)
    reference[...,8:10]=(phys[...,3:5]*w[:,None,None,:,None]).sum(3)
    rows=[]
    # Independent half-step check on the first 32 parents of each training block.
    small=lambda a:{k:value[:64]for k,value in a.items()}
    verify=target(small(v),small(z),8)
    finer=physical(small(b),v['plans'][:64],8)
    alt=reference[:64].copy()
    alt[...,3:6]=(finer[...,:3]*w[:64,None,None,:,None]).sum(3)
    alt[...,8:10]=(finer[...,3:5]*w[:64,None,None,:,None]).sum(3)
    for name,full in features(truth).items():
        residual=features(truth-reference)[name]
        half=features(verify-alt)[name]
        if name=='drive_rate':
            # Only teacher is refined here. The source-time reference is fixed.
            half=features(verify-reference[:64])[name]
        for label,op in [('wave',lambda a:a),('action',lambda a:a[:,1:]-a[:,:1])]:
            fields=[pair(rms(op(x),(1,2)))for x in (full,residual,half-residual[:64])]
            raw,err,delta=fields
            rows.append(dict(group=tag,field=name,unit='Nm' if name=='shaft'else 'rad_per_s',
                 scope=label,parents=len(raw),raw=raw.mean(),residual=err.mean(),
                 residual_p95=np.quantile(err,.95),refinement_parents=len(delta),
                 refinement_delta=delta.mean(),check_max=float(abs(phys[...,:3]-nominal[...,3:6]).max())))
    write(ROOT/f'{tag}.json',dict(table=rows,source=sign(__file__,sim.__file__,bank.__file__)))
    print(tag,len(rows),flush=True)


if __name__=='__main__':
    t.set_num_threads(1)
    if sys.argv[1]=='table':
        summarize(ROOT/'report',dict(kinematics=[r for tag in TAGS for r in get(ROOT/f'{tag}.json')['table']]))
    else:
        diagnostics(sys.argv[1])
