"""Predeclared parent-paired scores; additional readout and timing diagnostics are descriptive."""
import json,sys,time
from pathlib import Path
import numpy as np
import torch as t
from scipy.stats import t as student
from concurrent.futures import ThreadPoolExecutor
import p1g_net as net
from p1g_net import p,b,r,H,T
CONTROLS=('best','centers','wide','analytic','gru','transformer','flat','wrong')
SPECIAL=('bridge','recur')
DEFAULT=('centers','best','wide','analytic','narrow','likelihood')
def version():
    return [*net.source(),*[p.co.sha(Path(__file__).with_name('p1g_'+q+'.py'))for q in ('check','run','score')],
            p.co.sha(H/'state'/'trained.json')]
def trained():
    reg=json.loads((H/'state'/'trained.json').read_text())
    assert len(reg['models'])==len(net.MODES)*3
    assert {m['sha']for m in reg['models']}=={p.co.sha(net.dest(k,s))for k in net.MODES for s in p.SEEDS}
    return reg
def tagsig(tag):
    return [*version(),*net.stamp(tag),*r.stamp(tag)]
def filepath(tag):return H/'pred'/(tag+'.npz')
@t.inference_mode()
def frozen(tag,models):
    target=filepath(tag)
    if target.exists():
        with np.load(target,allow_pickle=False)as f:np.testing.assert_array_equal(f['sig'],tagsig(tag))
        return
    obs=p.get(tag);view={k:obs[k]for k in ('commands','rx','valid','plans')}
    bank=r.read(tag);prior=b.read(tag)
    h,q,M,base=net.blocks(view,bank)
    rows=np.arange(len(base))
    roll=bank['roll'][...,:6]
    ph=t.softmax(-48*T(bank['cost']),1).cpu().numpy()
    est=dict(centers=base.cpu().numpy(),best=roll[rows,bank['cost'].argmin(1)],
             wide=bank['broad'][:,:4,...,:6].mean(1),
             analytic=(base+M.sum(-1).view_as(base)*T(net.OUT)).cpu().numpy(),
             likelihood=np.einsum('nj,njbtc->nbtc',ph,roll),
             narrow=prior['roll'][:,:4,...,:6].mean(1))
    for k in net.MODES:
        trials=[]
        for seed in p.SEEDS:
            model=models[k,seed]
            # Evaluation in FP32 to keep state transport and ablation comparisons aligned.
            out=t.cat([model(*batch) for batch in zip(h.split(256),q.split(256),M.split(256))])
            pred=base+out*T(net.OUT)
            t.testing.assert_close(pred[:,1,:2],pred[:,3,:2],rtol=1.e-5,atol=2.e-6)
            trials.append(pred.cpu().numpy())
        est[k]=np.stack(trials)
    assert all(np.isfinite(x).all() for x in est.values())
    p.co.save(target,sig=np.array(tagsig(tag)),**est)
    print('FORECAST',tag,flush=True)
def rms(x):return np.sqrt((x*x).reshape(len(x),-1).mean(1))
def metric(y,a):
    err=a-y;E=err[:,1:]-err[:,:1]
    qerr=E[...,3]*1000
    ref=y[:,1:,:,3]-y[:,:1,:,3];hat=a[:,1:,:,3]-a[:,:1,:,3]
    peak=lambda x,j:np.abs(x[...,j]).max(2)
    z=dict(primary=rms(qerr),q_mrad=1000*rms(err[...,3]),q_terminal_mrad=rms(qerr[:,:,-1]),
       shaft_Nm=rms(err[...,4]),current_A=rms(err[...,5]),encoder_mrad=1000*rms(err[...,0]),
       speed_rad_s=rms(err[...,1]),source_A=rms(err[...,2]),shaft_peak_mae_Nm=np.abs(peak(a,4)-peak(y,4)).mean(1),
       i_peak_mae_A=np.abs(peak(a,5)-peak(y,5)).mean(1),
       response_reversed=((np.sign(ref[:,:,-1])*np.sign(hat[:,:,-1])<0)&(abs(ref[:,:,-1])>.001)).mean(1))
    J=lambda y:1.e3*np.sqrt((y[...,3]**2).mean(2))
    true,pred=J(y),J(a)
    k=pred.argmin(1)
    z['ranking_regret_mrad']=true[np.arange(len(y)),k]-true.min(1)
    z['changed_best']=(k!=true.argmin(1)).astype(float)
    z['by_time']=np.sqrt((qerr*qerr).mean(1))
    return z
def diff(control,candidate,count=64):
    e=control-candidate
    n=len(e);se=float(np.std(e,ddof=1)/np.sqrt(n));m=float(e.mean())
    return dict(gain=m,lo=m-student.ppf(.975,n-1)*se,hi=m+student.ppf(.975,n-1)*se,
                lower=m-student.ppf(1.-.025/count,n-1)*se,better=int((e>1.e-7).sum()),
                worse=int((e< -1.e-7).sum()),worse1=int((e< -1.).sum()),worst_loss=float(-e.min()))
def score(tag):
    data=p.get(tag)
    y=data['truth'][...,:6]
    out={};pairs={};tail={}
    with np.load(filepath(tag),allow_pickle=False)as pack:
        np.testing.assert_array_equal(pack['sig'],tagsig(tag))
        for name in (*DEFAULT,*net.MODES):
            v=pack[name]
            if v.ndim==4:v=v[None]
            metrics=[metric(y,u.astype(float))for u in v]
            comb={k:np.mean([m[k]for m in metrics],0)for k in metrics[0]}
            e=comb['primary'];assert np.isfinite(e).all()
            out[name]=dict(**{k:np.mean(v,0).tolist()for k,v in comb.items()},
                           tail5=float(np.sort(e)[-int(np.ceil(.05*len(e))):].mean()),worst=float(e.max()),
                           seed_means=[float(z['primary'].mean())for z in metrics])
            pairs[name]=e
    tests={k:{m:diff(pairs[m],pairs[k]) for m in (*DEFAULT,*net.MODES) if m!=k} for k in SPECIAL}
    passed={k:all(tests[k][m]['lower']>0 for m in CONTROLS) for k in SPECIAL}
    p.co.save(H/'reports'/('pairs_'+tag+'.npz'),**pairs)
    print('SCORED',tag,{k:round(x['primary'],4)for k,x in out.items()},passed,flush=True)
    return tag,dict(n=len(y),root=p.SPLIT['id1' if tag in p.STRESS else tag][0],methods=out,paired=tests,
                    passed=passed,signature=tagsig(tag),forecast=p.co.sha(filepath(tag)))
def main():
    net.setup(4211)
    reg=trained()
    models={(k,s):net.load(k,s)[0]for k in net.MODES for s in p.SEEDS}
    jobs=[]
    with ThreadPoolExecutor(5)as pool:
        for tag in ('valid',*p.TEST,*p.STRESS):
            frozen(tag,models)
            jobs.append(pool.submit(score,tag))
        scores=dict(f.result()for f in jobs)
    result=dict(scope='synthetic P1G development',hardware=False,sealed=False,signature=version(),
        train=reg,controls=CONTROLS,primary_unit='mrad',comparisons=64,scores=scores,
        passed={k:all(scores[t]['passed'][k]for t in p.TEST)for k in SPECIAL})
    p.co.write(H/'reports'/'results.json',result)
    print('VERIFIED',result['passed'],flush=True)
if __name__=='__main__':main()
