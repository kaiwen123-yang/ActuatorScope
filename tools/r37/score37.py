"""Read frozen predictions against isolated RK4 outputs; keep parent-level scores private."""
from pathlib import Path
import sys
import numpy as np

from base37 import D, get, load, write, sha, save, pair, rms, metrics, delta, digest_arrays
from draw37 import P1,P2,basic_paths

STEPS=(1,2,4,6,10,25,50)
MEASURES=('track_mrad','i_peak_A','i_rms_A','shaft_peak_Nm','shaft_rms_Nm')


def planar(z,y):
    pred=z['wave'].astype('d')
    truth=y['truth'].astype('d')
    assert pred.shape==truth.shape
    error=pred-truth
    ang=error[...,3]*1.e3
    action=ang[:,1:]-ang[:,:1]
    metrics1=dict(q=pair(rms(ang,(1,2))),effect=pair(rms(action,(1,2))),
                  original=pair(rms(action[:,:3],(1,2))),changed_arm=rms(action[1::2],(1,2)),
                  interaction=rms(action[1::2]-action[::2],(1,2)),
                  i=pair(rms(error[...,5],(1,2))),shaft=pair(rms(error[...,4],(1,2))),
                  drive=pair(1000*rms(error[...,0],(1,2))),velocity=pair(rms(error[...,1],(1,2))),
                  packet_i=pair(rms(error[...,2],(1,2))))
    for k in STEPS[:5]:
        metrics1[f'q_{k}']=pair(rms(ang[...,:k],(1,2)))
    dy=truth[:,1:,:,3]-truth[:,:1,:,3]
    metrics1['actual_pair']=1000*rms(dy[1::2]-dy[::2],(1,2))
    metrics1['interaction_excess']=metrics1['interaction']-metrics1['actual_pair']
    return metrics1


def closed(z,gold):
    seq=z['sequence'].astype('d')
    ref=gold['ref'].astype('d')
    truth=gold['sequence'].astype('d')
    dense=gold['dense'].astype('d')
    mass=z['mass'].astype('d')
    assert seq.shape[:2]+seq.shape[3:]==truth.shape
    np.testing.assert_allclose(mass.sum(-1),1.,atol=2e-6)
    np.testing.assert_allclose(seq[:,:,:,0,0],np.broadcast_to(truth[:,:,None,0,0],seq.shape[:3]),atol=1e-6)
    avg=(seq*mass[:,None,:,None,None]).sum(2)
    err=avg-truth
    predicted=metrics(seq[...,4:7],ref[:,None,None,:])
    estimate=(predicted*mass[:,None,:,None]).sum(2)
    actual=metrics(truth[...,4:7],ref[:,None,:])
    # Dense quadrature holds the target fixed within each 20 ms interval.
    q2=dense[...,4]-2.*ref[:,None,:]*dense[...,5]+ref[:,None,:]**2
    high=np.stack([1000*np.sqrt(q2.mean(-1).clip(0)),dense[...,0].max(-1),
                   np.sqrt(dense[...,1].mean(-1)),dense[...,2].max(-1),
                   np.sqrt(dense[...,3].mean(-1))],-1)
    assert (high[...,1]+1e-10>=actual[...,1]).all() and (high[...,3]+1e-10>=actual[...,3]).all()
    result={}
    def add(label,v):
        assert v.shape==truth.shape[:2]
        result[label]=pair(v.mean(1))
        result['law_'+label]=pair(v)
    for h in STEPS:
        add(f'q{h}',1000*rms(err[:,:,:h,4]))
        add(f'command{h}',1000*rms(err[:,:,:h,0]))
    add('packet',1000*rms(err[...,1]))
    add('shaft',rms(err[...,5]))
    add('amps',rms(err[...,6]))
    for i,k in enumerate(MEASURES):
        add(k,abs(estimate[...,i]-actual[...,i]))
        add('dense_'+k,abs(estimate[...,i]-high[...,i]))
    # Only sampled forecasts are available here; missing a dense peak is reported separately.
    for a,k in [(5,'shaft'),(6,'amps')]:
        add(k+'_peak_time_ms',20*abs(abs(avg[...,a]).argmax(-1)-abs(truth[...,a]).argmax(-1)))
    sign=np.sign(ref[:,32])[:,None,None]
    overshoot=lambda y:1000*np.maximum(0.,(-sign*y[:,:,43:,4]).max(-1))
    add('return_overshoot',abs(overshoot(avg)-overshoot(truth)))
    chosen=estimate[...,0].argmin(-1)
    best=actual[...,0].argmin(-1)
    at=np.arange(len(chosen))
    result['controller_regret']=pair(actual[at,chosen,0]-actual[at,best,0])
    result['controller_wrong']=pair((chosen!=best).astype(float))
    result['controller_oracle_gain']=pair(actual[:,0,0]-actual[at,best,0])
    result['controller_gain']=pair(actual[:,0,0]-actual[at,chosen,0])
    result['mean_wave_gap']=pair(abs(metrics(avg[...,4:7],ref[:,None,:])[...,0]-estimate[...,0]).mean(1))
    def allowed(c):
        return (delta(c)[...,1:]<=1.e-7).all(-1)
    ok=allowed(estimate)
    sampled=allowed(actual)
    fine=allowed(high)
    sel=np.where(ok,estimate[...,0],np.inf).argmin(-1)
    result['burden_flips']=pair((ok[:,1:]!=sampled[:,1:]).mean(1))
    result['dense_sample_flips']=pair((sampled[:,1:]!=fine[:,1:]).mean(1))
    result['selected_fraction']=pair((sel!=0).astype(float))
    result['selected_breach']=pair((~sampled[at,sel]).astype(float))
    result['selected_dense_breach']=pair((~fine[at,sel]).astype(float))
    result['selected_gain']=pair(actual[:,0,0]-actual[at,sel,0])
    return result


def check(pred,tag):
    f=D/'forecasts'/pred/(tag+'.npz')
    mark=get(D/'meta'/f'locked_{pred}.json')
    assert mark['files'][tag]==sha(f)
    assert sha(D/'p1'/f'{tag}.bank.npz')==get(f.with_suffix('.json'))['bank']
    if tag in P1:
        p=basic_paths(tag)[1]
        assert get(D/'meta'/f'{tag}.raw.json')['teacher']==sha(p)
        out=planar(load(f,'wave'),load(p,'truth'))
    elif tag in P2:
        p=D/'p2'/(tag+'.npz')
        assert get(p.with_suffix('.json'))['sha']==sha(p)
        q=load(p)
        assert get(f.with_suffix('.json'))['reference']==digest_arrays(q['ref'])
        out=closed(load(f,'sequence','mass'),q)
    else:
        raise ValueError(tag)
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def run(pred):
    target=D/'results'/pred
    files={}
    for tag in [*P1,*P2]:
        scores=check(pred,tag)
        f=target/(tag+'.npz')
        save(f,**scores)
        files[tag]=sha(f)
    write(target/'scored.json',dict(pred=pred,source=sha(__file__),files=files,
                                     locked=sha(D/'meta'/f'locked_{pred}.json')))
    print('sealed score',pred,len(files),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
