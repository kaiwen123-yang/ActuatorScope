"""Store observer coordinates on both sides of each update. Check the whole carried bank bytewise.
This diagnostic kernel only adds state taps to the original P1T transition.
"""
import sys,time,os,fcntl,subprocess as sp,ctypes as ct
import numpy as np,torch as t
import p1t_beam as a
from p1t_beam import M,d,co,D,T
from p1t_data import SCALE
SRC=a.SRC
def revise(old,new):
    global SRC
    assert SRC.count(old)==1,old
    SRC=SRC.replace(old,new)
revise('float *param,X *xs,M *ms){','float *param,X *xs,M *ms,float *taps){')
revise('float *out,cudaStream_t stream){','float *out,float *taps,cudaStream_t stream){')
revise('cost,param,state,model);','cost,param,state,model,taps);')
revise('loss[tid]=isfinite(e)?',r"""
   if(lane==0){
     float *tap=taps+((row*14+j)*8+g)*8;
     tap[0]=x.a;tap[1]=x.v;tap[2]=forecast[((row*112+cut+7-48)*8+g)*6+3];tap[3]=x.w;
   }
   loss[tid]=isfinite(e)?""")
revise('next[g]=a;updated[g]=x;',r"""
     next[g]=a;updated[g]=x;
     float projected[6];
     project(a,x,u[cut+6],u[cut+7],projected);
     float *tp=taps+pos*8;
     tp[4]=x.a;tp[5]=x.v;tp[6]=projected[3];tp[7]=x.w;""")
def source():return [co.sha(__file__),*a.signature()]
def signature(k):return [d.digest('physical',k),*a.sign(k),*source()]
def read(k):return d.get('refine',k+'_taps',signature(k))['taps']
def run(par,u,rx,plans,ref):
    n=len(par)
    assert par.shape==(n,14)and u.shape==(n,160)and rx.shape==(n,160,3)and plans.shape==(n,3,8,10)
    make=lambda *shape:t.empty((n,*shape),device='cuda')
    prior=make(112,8,6);replay=make(14,8,8,3);cost=make(14,8,2);prop=make(14,8,7)
    state=make(3,8,8);model=make(3,8,14);result=make(3,8,10,8,6);taps=make(14,8,8)
    fn=M.compile_lib(SRC,'charts').forecast
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*14;fn.restype=ct.c_int
    args=[T(par),T(u),T(rx),T(a.design()),T(plans),prior,replay,cost,prop,state,model,result,taps]
    assert fn(n,*[v.data_ptr()for v in args],t.cuda.current_stream().cuda_stream)==0
    for name,val in dict(history=prior,response=replay,loss=cost,directions=prop,future=result).items():
        np.testing.assert_array_equal(ref[name],val.cpu().numpy())
    coords=taps.cpu().numpy()
    np.testing.assert_array_equal(coords[:,:,:,0:3],ref['history'][:,7::8][:,:,:,[0,1,3]])
    np.testing.assert_array_equal(coords[:,:,:,4:6],ref['response'][:,:,-1,:,:2])
    np.testing.assert_array_equal(coords[:,:,0,:4],coords[:,:,0,4:])
    scale=np.tile(np.array([.08,3.,.08,3.],'f'),2)
    return coords/scale
def one(k):
    if d.file('refine',k+'_taps').with_suffix('.json').exists():read(k);return
    obs=d.read(k,['commands','rx','plans'])
    par=M.read(k)['param'];ref=a.read(k)
    arrays=[]
    for i in range(0,len(par),1024):
        ix=slice(i,i+1024)
        rows=run(par[ix],obs['commands'][ix],obs['rx'][ix],obs['plans'][ix],{j:v[ix]for j,v in ref.items()})
        arrays.append(rows)
    d.save('refine',k+'_taps',signature(k),taps=np.concatenate(arrays))
    print('COORDINATES',k,len(par),time.strftime('%T'),flush=True)
def main(follow):
    M.setup()
    with (D/'state'/'taps.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for k in M.order():
            f=d.file('physical',k).with_suffix('.json')
            while not f.exists():
                if not follow or (sp.run(['tmux','has-session','-t','as-p1tbeam'],capture_output=True).returncode and not f.exists()):raise RuntimeError(k)
                time.sleep(9)
            one(k)
        co.write(D/'state'/'taps.json',dict(code=source(),files={k:d.digest('refine',k+'_taps')for k in M.order()}))
if __name__=='__main__':main('follow'in sys.argv)
