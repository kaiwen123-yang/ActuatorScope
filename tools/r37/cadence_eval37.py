"""Identical histories under fixed or demand-driven physical updates."""
import sys
import numpy as np
import torch as t
from base37 import get,write,load,save,sha,SEEDS,pair,rms
from cadence37 import ROOT,TYPES,TIMES,PHASES,model,OLD,proposals,fb
from comparison37 import contrast,summarize

CONTROL=('pooled','joint','equal','gru')
NEW=('port','gru37')


def measure(y,gold):
    # y has axes arm, method, action, sample, channel.
    q=1000.*(y[:,:,:4,:,3].astype('d')-gold[:,None,:4,:,3])
    e=q[:,:,1:]-q[:,:,:1]
    err=rms(e,(2,3))
    return np.stack([err[::2],err[1::2],rms(e[1::2]-e[::2],(2,3)),pair(rms(q,(2,3)))],2)


@t.inference_mode()
def run(m,kind):
    seeds=OLD[m] if m in CONTROL else SEEDS
    networks=[model(m,k) for k in seeds]
    files={}
    for j in TIMES:
        record=get(ROOT/(kind+'.json'))['rows'][str(j)]
        p=ROOT/f'{kind}_{j}.npz'
        g=ROOT/f'{kind}_{j}.truth.npz'
        assert sha(p)==record['bank']
        f=ROOT/'values'/f'{m}_{kind}_{j}.npz'
        b=load(p)
        readings=[]
        for net in networks:
            pieces=[]
            for a in range(0,len(b['rx']),512):
                data=fb.tensor_bank(b,a,a+512)
                z=proposals(m,net,data)
                pieces.append(z.cpu().numpy())
            readings.append(np.concatenate(pieces))
        assert sha(g)==record['truth']
        actual=load(g,'y')['y']
        result=np.stack([measure(y,actual)for y in readings])
        assert np.isfinite(result).all()
        alt=1 if record['tail']==8 else 3
        np.testing.assert_array_equal(result[:, :,0],result[:,:,alt])
        save(f,errors=result)
        files[str(j)]=sha(f)
        print(m,kind,j,record['tail'],len(readings),flush=True)
    write(ROOT/'values'/f'{m}_{kind}.json',dict(files=files,source=sha(__file__)))


def table(stage):
    rows=[];effects=[]
    for m in (CONTROL if stage=='old'else (*CONTROL,*NEW)):
        for kind in TYPES:
            cache={}
            for j in TIMES:
                f=ROOT/'values'/f'{m}_{kind}_{j}.npz'
                assert sha(f)==get(ROOT/'values'/f'{m}_{kind}.json')['files'][str(j)]
                z=load(f)['errors']
                variables=['control_arm','second_arm','interaction','absolute']
                y=z.mean(0)
                assert y.shape==(512,4,4)
                cache[j]=y
                for i,label in enumerate(PHASES):
                    rows.append(dict(model=m,kind=kind,packets=j,mode=label,
                                     parents=len(y),seeds=len(z),**dict(zip(variables,y[:,i].mean(0)))))
                for i,k,way in [(0,1,'normal_minus_flush'),(2,3,'frozen_minus_fast'),(3,1,'fast_minus_flush')]:
                    for col in range(4):
                        effects.append(dict(model=m,kind=kind,packets=j,field=variables[col],
                                      contrast=way,**contrast(y[:,i,col]-y[:,k,col])))
            for col in range(4):
                # The change between packets 4 and 5 includes the new physical state
                # and the block boundary. Compare both at k=5 with matched commands.
                before=cache[4][:,0,col]
                after=cache[5][:,0,col]
                noevent=cache[5][:,3,col]
                for way,x in [('observed_4_to_5',before-after),('same_time_5_refresh',noevent-after),
                              ('without_refresh_4_to_5',before-noevent)]:
                    effects.append(dict(model=m,kind=kind,packets=5,field=variables[col],
                                        contrast=way,**contrast(x)))
    summarize(ROOT/('report_'+stage),dict(cadence=rows,impacts=effects))


if __name__=='__main__':
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    if sys.argv[1]=='table':
        table(sys.argv[2])
    else:
        run(sys.argv[1],sys.argv[2])
