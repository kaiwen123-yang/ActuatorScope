"""Read-back verification from stored forecasts, row-wise and group-wise. No training or mutation."""
import sys,json,os,fcntl,time,subprocess as sp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import p1t_score as m
from p1t_score import s,p,q,co,D,d,read,feat,C,tr,R,TEST,STRESS,ALL,PHYS,BASE
import p1s_audit as old
def code():return [co.sha(__file__),co.sha(old.__file__),*m.source()]
def compare(k,tag,values,truth):
    # Use a Euclidean norm on the flattened three-by-ten planned response contrast.
    n=len(truth)//2
    cols=[]
    for r in values:
        z=r['y'][:,:,:4,:,3].astype('d')-truth[:,:,:4,:,3]
        e=1000.*(z[:,:,1:]-z[:,:,:1])
        rms=lambda x:np.linalg.norm(x.reshape(len(x),3,30),axis=-1)/np.sqrt(30.)
        rows=rms(e)
        item=dict(interaction=rms(e[1::2]-e[::2]),changed=rows[1::2],
                  average=rows.reshape(n,2,3).mean(1))
        cols.append(item)
    summary={}
    for name,key,at in s.cases(m.alias(tag)):
        v=np.mean([x[key][:,at]for x in cols],0)
        np.testing.assert_allclose(v,m.col(k,tag,name),rtol=1e-10,atol=1e-9)
        summary[name]=float(v.mean())
    return summary
def replay(k,all_fields=False):
    z=m.validate(k)
    checked={}
    for tag,stored in z['roots'].items():
        if not all_fields and tag not in ('check','up','joint','rest92','unseen'):continue
        values,locks=m.get(k,tag)
        raw=d.read(tag,['truth','plans'])
        metrics=compare(k,tag,values,raw['truth'])
        if k in m.NEW:
            a=d.get('features',tag,feat.signature(tag),['supports','branch'])
            for cut,event in enumerate(feat.OFFSETS):
                w=a['supports'][:,event-1,:,16]
                ref=a['branch'][:,cut,:,:,1:].reshape(len(w),8,10,8,6)
                if k=='anchor':v=ref[:,:,:,0]
                elif k=='selected':v=np.stack([r[:,:,i]for r,i in zip(ref,w.argmax(1))])
                else:v=np.sum(ref.astype(float)*w[:,None,None,:,None],-2)
                np.testing.assert_allclose(v*p.SCALE,values[0]['y'][:,cut],rtol=2e-6,atol=3.e-6)
        for width in (4,8):
            y=raw['truth'][:,2,:width]
            delta=old.independent(y);cmd=raw['plans'][:,2,:width]
            np.testing.assert_allclose(delta,C.signal(y),atol=2e-12)
            for rule in ('wave',)if k in PHYS else ('wave','learn'):
                saved=m.col(k,tag,'choice_'+str(width)+'_'+rule+'10')
                for i,v in enumerate(values):
                    risk=None if k in PHYS else v['risk'][:,2,:width,:12]
                    choices,score=old.ranking(v['y'][:,2,:width],cmd,rule,risk)
                    step=2 if tag=='unseen'else 1
                    order=np.argsort(-score[::step],kind='stable')
                    take=order[:int(np.ceil(len(order)/10))]
                    action=np.zeros(len(order),int);action[take]=choices[::step][take]
                    np.testing.assert_array_equal(action.repeat(step),saved[i])
            if k not in PHYS:
                selected=m.col(k,tag,'strict_'+str(width))
                entries=stored['strict'][str(width)]['joint_1']['runs']
                for i,v in enumerate(entries):
                    act=selected[i]
                    actual=delta[np.arange(len(act)),act]
                    bad=(actual[:,1:]>1e-7).any(1)
                    fail=bad|((actual[:,0]<=.01)&(act!=0))
                    assert int(bad.reshape(-1,2).any(1).sum())==v['bad_parents']
                    assert int(fail.reshape(-1,2).any(1).sum())==v['affected_failures']
                    np.testing.assert_allclose(actual[:,0].mean(),v['gain'],atol=1e-10)
                    np.testing.assert_allclose(actual[:,1:].mean(0),v['burden'],atol=1e-10)
        checked[tag]=dict(parents=len(raw['truth'])//2,metrics=metrics)
    return checked
def physical():
    with ProcessPoolExecutor(4)as pool:
        rows=dict(zip(PHYS,pool.map(replay,PHYS,[True]*len(PHYS))))
    lower=read(m.signed('anchor'))['roots']['unseen']['unseen']
    z=d.read('unseen',['truth','commands','rx','plans'])
    for k in ('commands','rx','plans'):np.testing.assert_array_equal(z[k][::2],z[k][1::2])
    a=z['truth'][:,2,:4,:,3].astype('d');e=1000*(a[:,1:]-a[:,:1])
    dist=np.linalg.norm((e[1::2]-e[::2]).reshape(-1,30),axis=1)/np.sqrt(30.)
    np.testing.assert_allclose(.5*dist.mean(),lower['half_pair_distance'],atol=1e-10)
    co.write(R/'physical_audit.json',dict(code=code(),inputs={k:co.sha(m.signed(k))for k in PHYS},
        rows=rows,unseen=lower,pair_p95=float(np.percentile(dist,95))))
    print('PHYSICAL VERIFIED',len(PHYS),len(rows['fixed']),lower,flush=True)
def verify():
    trained=read(D/'state'/'trained.json')
    assert trained['code']==q.signature()and len(trained['files'])==len(q.jobs())
    for spec in q.jobs():
        assert q.completed(spec)and trained['files'][tr.key(spec)]==tr.receipt(spec)['sha']
    scores=read(D/'state'/'scored.json');forecasts=read(D/'state'/'forecasts.json')
    assert scores['source']==m.source()and forecasts['code']==p.sign()
    for spec in p.jobs():
        assert co.sha(p.receipt(spec))==forecasts['hashes'][tr.key(spec)]
        rec=p.certify(spec)
        assert all(co.sha(p.file(spec,k))==a for k,a in rec['hashes'].items())
        assert read(p.locked(spec))==p.calibrate(spec)
    for k in ALL:
        m.validate(k);assert co.sha(m.signed(k))==scores['methods'][k]
    assert read(R/'first.json')['results']==m.primary()
    print('VERIFIED',len(q.jobs()),len(p.jobs()),len(ALL),flush=True)
def main(mode):
    co.verify()
    if mode=='physics':return physical()
    if mode=='verify':return verify()
    if mode not in ('all','first'):raise ValueError(mode)
    methods=ALL if mode=='all'else BASE
    if mode=='all':verify()
    with ProcessPoolExecutor(int(os.getenv('T_AUDIT','4')))as pool:
        rows=dict(zip(methods,pool.map(replay,methods,[k in BASE for k in methods])))
    co.write(R/('audit_'+mode+'.json'),dict(code=code(),methods=rows,
      source={k:co.sha(m.signed(k))for k in methods}))
    print('RECOMPUTED',len(methods),sum(len(v)for v in rows.values()),flush=True)
if __name__=='__main__':main(sys.argv[1])
