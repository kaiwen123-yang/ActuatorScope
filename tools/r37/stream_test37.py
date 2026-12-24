"""Streaming tests with batch forecasts made before the labels were opened."""
import sys
import time
import numpy as np
import torch as t
from base37 import RUN,D,SIGMA,SCALE,UNIT,sha,sign,write,load,get,digest_arrays,rms
import actuator37 as api
import draw37
import laws37 as laws
import plant37 as plant


def build(tag,seed):
    weights=D/'models'/f'port_{seed}_24_48_576.pt'
    return api.load_port(weights)


def start(m,tag,row,steps):
    f=draw37.basic_paths(tag)[0]
    fit=D/'p1'/f'{tag}.fit.npz'
    assert sha(f)==get(fit.with_suffix('.json'))['visible']
    assert sha(fit)==get(fit.with_suffix('.json'))['sha']
    cal={k:v[row:row+1]for k,v in load(fit).items()}
    visible=load(f)
    u=visible['commands'][row]
    r=visible['rx'][row]
    device=api.Actuator(m,u[:48],r[:48],cal,1)
    for command,packet in zip(u[48:steps],r[48:steps]):
        device.predict(command)
        device.consume(packet)
    return device,visible


def capture(act):
    return digest_arrays(*[t.numpy() for t in act.state],act.weights,act.models,act.states,
                         act.last,act.delay,act.evidence.info,act.evidence.acc,act.buffer,act.measurement)


def match(net,seed):
    records=[]
    for tag in ['id','long','feedback','challenge','restart','future']:
        archive=D/'forecasts'/f'port_{seed}'/f'{tag}.npz'
        assert sha(archive)==get(archive.with_suffix('.json'))['sha']
        signed=load(archive)
        for row in [1,10,17,92]:
            device,visible=start(net,tag,row,draw37.SET[tag][2])
            frozen=capture(device)
            plans=visible['plans'][row]
            pred=device.forecast(plans)
            fixed=pred.mean
            scrambled=device.forecast(plans[::-1]).mean[::-1]
            np.testing.assert_allclose(scrambled,fixed,atol=4e-6,rtol=4e-6)
            np.testing.assert_allclose(device.forecast(plans[:1,:4]).response,pred.response[:1,:,:4],
                                       atol=5e-5,rtol=4e-5)
            err=abs(fixed-signed['wave'][row])
            rec=dict(group=tag,row=row,max_abs=err.max((0,1)).tolist(),rms_mrad=float(rms(1000*err[...,3],(0,1))))
            if 'sequence' in signed:
                target=laws.references(tag,len(visible['rx']))[row]
                diff=[]
                for i,law in enumerate(laws.HELD):
                    def control(j,y,previous,state):
                        return laws.reference_action(law,y,target[j],0. if state is None else state,previous)
                    q=device.feedback(len(target),control)
                    a=signed['sequence'][row,i]
                    np.testing.assert_allclose(q.commands[:, :,0],a[None,:,0,0],atol=1e-6)
                    mean=(a[:,:,1:]*signed['mass'][row,:,None,None]).sum(0)
                    diff.append([float(rms((q.mean[0,:,3]-mean[:,3])*1000)),
                                 int((abs(q.commands[0]-a[:,:,0])>1.e-6).any(0).sum())])
                rec['closed_rms_mrad_and_different_steps']=diff
            assert capture(device)==frozen
            records.append(rec)
            print(tag,row,rec['rms_mrad'],flush=True)
    return records


def continuous(net):
    u0,r0=draw37.basic_paths('pilot')
    z=load(r0,'param','end')
    n=4096
    rng=np.random.default_rng(3701803)
    ma,vis=start(net,'pilot',0,160)
    u=np.arange(n)*.02
    cmd=.022*np.sin(u*5)+.042*np.sin(u*11.5)
    gold=plant.propagate(z['param'][:1],cmd[None],z['end'][:1],vis['commands'][0:1,-1],160)[1][0]
    packet=plant.receive(gold,rng.normal(size=(n,3))*SIGMA)
    times=[]
    wave=[]
    for k in range(n):
        toc=time.perf_counter()
        prediction=ma.predict(cmd[k])
        ma.consume(packet[k])
        wave.append(prediction)
        times.append(1000.*(time.perf_counter()-toc))
    assert ma.tick==112+n and np.isfinite(wave).all()
    old=capture(ma)
    a=ma.forecast(cmd[:250])
    b=ma.forecast(cmd[:250])
    assert np.isfinite(a.response).all()
    np.testing.assert_array_equal(a.response,b.response)
    assert old==capture(ma)
    ma.predict(0.)
    ma.consume(None)
    assert np.isfinite(ma.forecast([[.01,0.]]).response).all()
    return dict(executed=n,seconds=n*.02,open_steps=250,read_gap=True,
                errors=np.sqrt(np.mean((np.stack(wave)-gold[:,:6])**2,0)).tolist(),
                latency_ms=np.percentile(times,[50,95,99,100]).tolist(),
                over20=int((np.asarray(times)>20).sum()),time_includes='advance plus assimilate only')


if __name__=='__main__':
    t.set_num_threads(1)
    t.backends.mkldnn.enabled=True
    seed=int(sys.argv[1])
    m=build('pilot',seed)
    cases=match(m,seed)
    long=continuous(m)
    write(D/'results'/f'stream_{seed}.json',dict(samples=cases,long=long,
         seed=seed,source=sign(__file__,api.__file__)))
    print(long,flush=True)
