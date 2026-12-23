"""Eight continuous physical interpretations updated from completed observation intervals only.
Each warp evaluates 32 local alternatives starting from a legitimate previous state.
"""
import sys,json,time,os,ctypes as ct,fcntl,subprocess as sp
import numpy as np,torch as t
from scipy.stats import qmc
import p1t_motor as M
from p1t_motor import d,co,D,T
from p1t_data import CUTS
GROUPS=('fixed','inertia','friction','contact','clock','strain','coupled','joint')
B=8
K=8
SRC=M.CXX+r"""
FN float score(X x,const float *y){
  float a=(x.a-y[0])/.0015f,v=(x.v-y[1])/.045f,i=(x.i-y[2])/.035f;
  return log1pf(.25f*a*a)+log1pf(.25f*v*v)+log1pf(.25f*i*i);
}
FN float revise(M &m,X &x,int g,int lane,const float *d,const M *old){
  if(lane==0||g==0)return 0.f;
  M before=m;
  int l=(lane-1)%16;
  float r=(l+.5f)/16.f;
  if(g==1){
    m.j=(lane<=8)?m.j+(.0007f+.0028f*(l/2)*.33333f)*(l%2?1.f:-1.f):
                  .0036f+.0168f*r;
  }
  if(g==2){
    float factor=lane<=8?(.54f+.125f*l):(.26f+2.04f*r);
    m.f*=factor;
    if(lane>8)m.l/=factor;
  }
  if(g==3){
    float a=lane<=8?.65f+.10f*l:.46f+1.28f*r;
    m.k*=a;
    if(lane>8)m.b/=a;
  }
  if(g==4){
    m.lag+=float((l/2+1)*(l%2?1:-1));
  }
  if(g==5){
    x.q+=d[0]*.0032f;x.w+=.21f*d[1];
    x.z=bound(x.z+.45f*d[2],-1.f,1.f);x.h=bound(x.h+.35f*d[3],-1.f,1.f);
  }
  if(g==6||g==7){
    if(g==7&&lane>=17){
      m.j=old[1].j;m.f=old[2].f;m.l=old[2].l;m.k=old[3].k;m.b=old[3].b;
      m.lag=old[4].lag;
    }
    if(lane!=17||g!=7){
      float rad=lane<10?.24f:(lane<17?.57f:(g==6?1.f:.38f));
      m.j+=rad*.013f*d[0];m.f*=expf(.93f*rad*d[1]);m.l*=expf(.68f*rad*d[5]);
      m.k*=1.f+.56f*rad*d[2];m.b*=expf(rad*(.45f*d[3]-.36f*d[2]));
      if(lane>8)m.lag+=roundf(5.f*rad*d[4]);
      if(g==7){x.q+=rad*.0018f*d[6];x.w+=rad*.17f*d[7];}
    }
  }
  m.j=bound(m.j,.003f,.0215f);m.f=bound(m.f,.009f,.30f);m.l=bound(m.l,.015f,7.f);
  m.k=bound(m.k,26.f,203.f);m.b=bound(m.b,.0002f,.012f);m.lag=bound(m.lag,1.f,24.f);
  float amp=fabsf(m.j-before.j)/.012f+fabsf(m.f-before.f)/.14f+fabsf(m.k-before.k)/100.f+
       fabsf(m.b-before.b)/.008f+fabsf(m.lag-before.lag)/6.f;
  return .017f+.025f*amp+(g>=6?.017f:0.f)+(g==5?.021f:0.f)+(lane>=17?.012f:0.f);
}
__global__ void filter(int n,const M* initial,const float *cmd,const float *rx,const float *draw,
  float *forecast,float *replayed,float *evidence,float *param,X *xs,M *ms){
 int row=blockIdx.x,tid=threadIdx.x;
 if(row>=n)return;
 int g=tid/32,lane=tid%32;
 __shared__ M old[8],next[8];
 __shared__ X history[8],updated[8];
 __shared__ float loss[256];
 const float *u=cmd+row*160,*y=rx+row*480;
 if(tid==0){
   X x={};M m=initial[row];
   for(int k=0;k<48;k++)x=frame(m,x,u,k,4);
   for(int i=0;i<8;i++){old[i]=m;history[i]=x;}
 }
 __syncthreads();
 for(int j=0;j<14;j++){
   int cut=48+8*j;
   int from=g;
   if(lane>=17)from=g<=5?0:(g==6?(lane-17)%6:(lane==17?0:6));
   X start=history[from];M a=old[from];
   float penalty=revise(a,start,g,lane,draw+8*(j*256+tid),old);
   X x=start;
   float e=0.f;
   if(g||lane==0){
     for(int t=0;t<8;t++){
       int k=cut+t;
       x=frame(a,x,u,k,4);
       if(lane==0)project(a,x,u[k-1],u[k],forecast+((row*112+(k-48))*8+g)*6);
       e+=score(x,y+k*3);
     }
   }else e=1.e12f;
   loss[tid]=isfinite(e)?e/24.f+penalty:1.e11f;
   __syncwarp();
   float best=loss[tid];int ib=lane;
   for(int delta=16;delta>0;delta>>=1){
     float q=__shfl_down_sync(0xffffffff,best,delta);
     int other=__shfl_down_sync(0xffffffff,ib,delta);
     if(lane+delta<32&&(q<best||(q==best&&other<ib))){best=q;ib=other;}
   }
   int ix=__shfl_sync(0xffffffff,ib,0);
   if(lane==ix){
     int pos=(row*14+j)*8+g;
     float *dst=param+pos*7;
     dst[0]=a.j;dst[1]=a.f;dst[2]=a.l;dst[3]=a.k;dst[4]=a.b;dst[5]=a.lag;
     dst[6]=float(lane);
     evidence[pos*2]=loss[g*32];evidence[pos*2+1]=e/24.f;
     next[g]=a;updated[g]=x;
     // For the local comparison at the boundary, replay from the same winning start.
     X r=start;
     for(int t=0;t<8;t++){
        r=frame(a,r,u,cut+t,4);
        float *b=replayed+((row*14+j)*8*8+t*8+g)*3;
        b[0]=r.a;b[1]=r.v;b[2]=r.i;
     }
     if(j==3||j==7||j==13){
       int stop=j==3?0:(j==7?1:2),at=(row*3+stop)*8+g;
       xs[at]=x;ms[at]=a;
     }
   }
   __syncthreads();
   if(tid<8){old[tid]=next[tid];history[tid]=updated[tid];}
   __syncthreads();
 }
}
__global__ void counterfactual(int n,const X* xs,const M* ms,const float* cmd,const float *plans,float* out){
 int id=blockIdx.x*blockDim.x+threadIdx.x;
 if(id>=n*3*8*8)return;
 int row=id/192,stop=(id/64)%3,group=id%8,branch=(id/8)%8;
 int cut=stop==0?80:(stop==1?112:160),p0=(row*3+stop)*8+group;
 X x=xs[p0];M a=ms[p0];
 float prev=cmd[row*160+cut-1],first=cmd[row*160+cut-2];
 for(int j=0;j<10;j++){
   int k=((row*3+stop)*8+branch)*10+j;
   float u=plans[k];
   x=advance(a,x,first,prev,u,4);
   project(a,x,prev,u,out+(k*8+group)*6);
   first=prev;prev=u;
 }
}
extern "C" int forecast(int n,const M* p,const float *u,const float *rx,const float *design,
 const float *future,float *prior,float *replay,float *cost,float *param,X* state,M* model,float *out,cudaStream_t stream){
 filter<<<n,256,0,stream>>>(n,p,u,rx,design,prior,replay,cost,param,state,model);
 counterfactual<<<(n*192+127)/128,128,0,stream>>>(n,state,model,u,future,out);
 return int(cudaGetLastError());
}
"""
def signature():return [co.sha(__file__),*M.source()]
def sign(k):return [*signature(),d.rawsha(k),d.digest('refine',k)]
def read(k,fields=None):return d.get('physical',k,sign(k),fields)
def design():
    v=qmc.Sobol(d=8,scramble=True,seed=63).random_base2(m=12)
    return (2.*v[:14*256]-1.).astype('f')
def run(par,u,rx,plans):
    n=len(u)
    assert par.shape==(n,14)and u.shape==(n,160)and rx.shape==(n,160,3)and plans.shape==(n,3,8,10)
    make=lambda *shape:t.empty((n,*shape),device='cuda')
    prior=make(112,8,6);replay=make(14,8,8,3);cost=make(14,8,2);prop=make(14,8,7)
    state=make(3,8,8);model=make(3,8,14);result=make(3,8,10,8,6)
    fn=M.compile_lib(SRC,'beam').forecast
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*13;fn.restype=ct.c_int
    args=[T(par),T(u),T(rx),T(design()),T(plans),prior,replay,cost,prop,state,model,result]
    assert fn(n,*[v.data_ptr()for v in args],t.cuda.current_stream().cuda_stream)==0
    out={k:a.cpu().numpy()for k,a in dict(history=prior,response=replay,loss=cost,directions=prop,future=result).items()}
    assert np.max(out['loss'])<1e4
    np.testing.assert_array_equal(out['future'][:,:,1,:2],out['future'][:,:,3,:2])
    np.testing.assert_allclose(out['history'][:,:,0,:3],out['response'][:,:,:,0].reshape(n,112,3),rtol=1e-5,atol=2.e-6)
    assert (out['loss'][:,:,:,1]<=out['loss'][:,:,:,0]+1.e-6).all()
    return out
def pilot(par,u,rx,f,orig):
    alternative=f.copy()
    alternative[:,0,0]=u[:,80:90];alternative[:,1,0]=u[:,112:122]
    alternative[:,2,6,6:]*=-1.
    a=run(par,u,rx,alternative)
    for k in ('history','directions','response','loss'):np.testing.assert_array_equal(orig[k],a[k])
    for j,cut in enumerate(CUTS[:2]):
        np.testing.assert_array_equal(a['future'][:,j,0,:8],a['history'][:,cut-48:cut-40])
    np.testing.assert_array_equal(a['future'][:,2,6,:6],orig['future'][:,2,6,:6])
    y=rx.copy();y[:,113:]*=-1
    b=run(par,u,y,f)
    np.testing.assert_array_equal(b['future'][:,:2],orig['future'][:,:2])
    np.testing.assert_array_equal(b['history'][:,:72],orig['history'][:,:72])
    np.testing.assert_array_equal(b['directions'][:,:8],orig['directions'][:,:8])
    # Independently compute measured-channel fit cost and confirm the record is pre- then post-selection.
    before=orig['history'][...,:3].reshape(len(u),14,8,8,3)
    diff=lambda x:np.log1p(.25*((x-rx[:,48:].reshape(len(u),14,8,1,3))/[.0015,.045,.035])**2).mean((2,4))
    for k,v in enumerate((before,orig['response'])):np.testing.assert_allclose(diff(v),orig['loss'][...,k],rtol=1e-5,atol=3.e-6)
    co.write(D/'reports'/'beam_pilot.json',dict(source=signature(),n=len(u),
            pre=orig['loss'][...,0].mean((0,1)).tolist(),post=orig['loss'][...,1].mean((0,1)).tolist(),
            identical_first_eight=True,altered_packets_causal=True,forecast_prefix=True))
def one(k):
    if d.file('physical',k).with_suffix('.json').exists():read(k,['loss']);return
    obs=d.read(k,['commands','rx','plans'])
    par=M.read(k)['param']
    u,y,f=(obs[key]for key in ('commands','rx','plans'))
    rows=[]
    for i in range(0,len(par),1024):
        sl=slice(i,i+1024)
        out=run(par[sl],u[sl],y[sl],f[sl])
        if i==0 and k=='pilot':pilot(par[sl],u[sl],y[sl],f[sl],out)
        rows.append(out)
    values={key:np.concatenate([z[key]for z in rows])for key in rows[0]}
    if k=='unseen':
        for a in values.values():np.testing.assert_array_equal(a[::2],a[1::2])
    d.save('physical',k,sign(k),**values)
    print('PHYSICAL',k,len(par),time.strftime('%T'),flush=True)
def main(follow):
    M.setup()
    with (D/'state'/'physical.lock').open('a')as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for k in M.order():
            src=d.file('refine',k).with_suffix('.json')
            while not src.exists():
                if not follow or (sp.run(['tmux','has-session','-t','as-p1trefine'],capture_output=True).returncode and not src.exists()):raise RuntimeError(k)
                time.sleep(7)
            one(k)
        co.write(D/'state'/'physical.json',dict(source=signature(),files={k:d.digest('physical',k)for k in M.order()}))
if __name__=='__main__':main('follow'in sys.argv)
