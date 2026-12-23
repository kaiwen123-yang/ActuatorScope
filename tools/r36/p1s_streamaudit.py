"""Audit single-query information flow, latency and agreement with frozen batch forecasts."""
import time,sys,json,fcntl,subprocess as sp
import numpy as np,torch as t
import p1s_stream as stream
from p1s_stream import tr,q,pred,fit,w,co,D,bank,active,C
from p1s_active import raw,R
import p1s_data as d
def sign():return [co.sha(__file__),*stream.signature()]
def now():return time.perf_counter_ns()/1.e6
def summary(v):
    a=np.asarray(v)
    return dict(n=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),p99=float(np.percentile(a,99)),
       maximum=float(a.max()),over_20ms=int((a>20.).sum()))
def from_cal(z,i):return {k:v[i:i+1].copy()for k,v in z.items()}
def physical(tag,i):
    g,p,m,c=fit.pick(tag)
    return dict(family=g[i:i+1],par=p[i:i+1],mass=m[i:i+1],
         j=np.asarray([[p[i,0,0],*w.INERTIA]],'f'),context=c[i:i+1])
def rejects(fn):
    try:fn()
    except RuntimeError:return True
    raise AssertionError('invalid order was accepted')
def compare(s,m,tag,datum,i=1,perf=False):
    locks=pred.read(pred.calibrator(s))['locks']
    u,rx,f=[datum[k][i]for k in ('commands','rx','plans')]
    fit48=physical(tag,i)
    start=now()
    if tag=='normal':
        new=stream.calibration(u[:48],rx[:48])
        for k in new:np.testing.assert_allclose(new[k],fit48[k],atol=1e-6,rtol=2e-6)
    fit_time=now()-start
    a=stream.Stream(m,u[:48],rx[:48],locks,fit48)
    b=stream.Stream(m,u[:48],rx[:48],locks,fit48,vector=False)
    target=pred.forecast(s,tag)
    outs=[];cpu=[];timing=[];act=[];risk=[];streamed=[];checks=0
    for k in range(48,160):
        v=now();one,flag=a.predict(u[k])
        if k==48:
            rejects(lambda:a.predict(u[k]));rejects(lambda:a.act(f[-1]))
        a.consume(rx[k])
        w0=now()
        if k==48:rejects(lambda:a.consume(rx[k]))
        outs.append(one)
        if perf:
            choice,y,r=a.act(f[-1])
            w1=now()
            timing.append((w0-v,w1-w0,w1-v))
        if k+1 in d.CUTS:
            j=d.CUTS.index(k+1);saved=[r.clone()for r in a.state]
            saved_p=a.physical.copy()
            sel,y,r=a.act(f[j]);streamed.append(y);risk.append(r)
            idx,score=C.scores(target['y'][i:i+1,j],target['risk'][i:i+1,j],f[j:j+1],'learn')
            ref=int(C.apply(idx,score,locks['8'])[0]);act.append([sel,ref])
            for x,z in zip(saved,a.state):t.testing.assert_close(x,z,rtol=0,atol=0)
            np.testing.assert_array_equal(a.physical,saved_p)
        if perf:
            z=now();p,_=b.predict(u[k]);b.consume(rx[k]);c,y2,r2=b.act(f[-1]);cpu.append(now()-z)
            np.testing.assert_array_equal(p,one)
            np.testing.assert_array_equal(b.physical,a.physical)
            if k+1 not in d.CUTS:
                assert c==choice
                np.testing.assert_array_equal(y2,y)
                np.testing.assert_array_equal(r2,r)
                checks+=1
    history=abs(np.asarray(outs)-target['one'][i]).max(0)
    future=abs(np.asarray(streamed)-target['y'][i]).max((0,1,2))
    risk_gap=float(abs(np.asarray(risk)-target['risk'][i]).max())
    assert np.isfinite(risk_gap) and max(history.max(),future.max())<1.e-3,(s,tag,future,history)
    result=dict(history=history.tolist(),future=future.tolist(),risk_max=risk_gap,act=act,same_trajectory=checks,
             vector=bool(a.dll.accelerated),frames=112,fit_ms=float(fit_time)if tag=='normal'else None)
    if perf:
        v=np.asarray(timing)[12:]
        result.update(before_after_ms=summary(v[:,0]),choices_ms=summary(v[:,1]),total_ms=summary(v[:,2]),
                      scalar_total_ms=summary(cpu[12:]))
    return result
def single_decision(s,m):
    tag='demo';x=raw.visible(tag)
    locks=pred.read(pred.calibrator(s))['locks']
    cal=raw.load('fit',tag,bank.fit_sign())
    front=raw.load('decision',active.uid(s,tag),active.version(s,tag))
    obs=raw.load('packet',tag,raw.source())['measured']
    post=raw.load('post',active.uid(s,tag),active.deps(s,tag))
    i=3
    u=x['commands'][i];rx=x['rx'][i]
    st=stream.Stream(m,u[:48],rx[:48],locks,from_cal(cal,i))
    for k in range(48,144):st.predict(u[k]);st.consume(rx[k])
    retain=tuple(a.clone()for a in st.state)
    costs=[]
    for _ in range(3):
        start=now()
        p,detail=st.suggest(x['pulses'][i],x['plans'][i])
        costs.append(now()-start)
    for a,b in zip(st.state,retain):t.testing.assert_close(a,b,rtol=0,atol=0)
    for k in range(16):
        st.predict(x['pulses'][i,p,k])
        st.consume(obs[i,p,4,k])
    act,future,risk=st.act(x['plans'][i])
    errors=abs(future[...,3]-post['read_angles'][i,p,4])
    assert errors.max()<1.e-4 and np.isfinite(errors).all()
    return dict(index=i,pulse=p,batch_pulse=int(front['locked_joint'][i]),task=act,batch_task=int(post['locked_read'][i,p,4]),
       max_angle_error_rad=float(errors.max()),first_choice_times_ms=costs,
       max_information_error=float(abs(detail['info'][0]-front['info'][i]).max()))
def main(mode,follow):
    co.verify();tr.setup()
    assert mode in ('abc','gru')
    s=q.spec(mode)
    with (D/'state'/('online_'+mode+'.lock')).open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not active.receipt('post',s,'demo').exists():
            if not follow or (sp.run(['tmux','has-session','-t','as-p1sactive'],capture_output=True).returncode and not active.receipt('post',s,'demo').exists()):raise RuntimeError('Missing decisions')
            time.sleep(8)
        m=tr.load(s,'cpu')
        rows={}
        for tag in d.TEST:
            obs=d.read(tag,['commands','rx','plans'])
            rows[tag]=compare(s,m,tag,obs,perf=tag in ('normal','heavy','up','rest92'))
            r=rows[tag]
            print(mode,tag,'max',max(r['future']),'same',r['same_trajectory'],'p95',r.get('total_ms',{}).get('p95'),flush=True)
        value=single_decision(s,m)
        print('DECISION',value,flush=True)
        co.write(D/'reports'/('stream_'+mode+'.json'),dict(code=sign(),weight=pred.cert(s)['weight'],
            scope='one history per group, development only, shared D57 load, no hard real-time claim',
            rows=rows,probe=value,seed=4911))
if __name__=='__main__':main(sys.argv[1],'follow'in sys.argv)
