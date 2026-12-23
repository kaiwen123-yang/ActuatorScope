"""Single-query comparison with a parent-maximum rank threshold on independent synthetic groups."""
import json,sys,os,time,fcntl,subprocess as sp
import numpy as np,torch as t
from scipy.special import log_expit
import p1s_strictdata as data
from p1s_strictdata import R,ROOTS,co
import p1s_predict as pred
from p1s_predict import tr,q,read,risk as C,SCALE
NAMES=('abc','gru','detach')
LEVELS=(1,4,20)
def specs():return ['fixed',*(s for s in q.jobs()if s[0]in NAMES and s[1]==1)]
def key(s):return 'fixed'if s=='fixed'else tr.key(s)
def locked(s):return R/'policies'/(key(s)+'.json')
def report(s):return R/'results'/(key(s)+'.json')
def signature():return [co.sha(__file__),*data.sign(),*pred.sign()]
def source(s):
    return [*signature(),co.sha(R/'receipts'/'pack.json'),*([co.sha(pred.signed(s))]if s!='fixed'else [])]
def spread_margin(y,cmd):
    # If an action shares a prefix with the baseline, that prefix cancels from energy differences.
    # For maxima, only an unshared candidate sample could exceed the entire baseline maximum.
    suffix=np.maximum.accumulate(cmd!=cmd[:,:1],axis=-1)
    def pair(k):
        wave=abs(y[...,k].astype(float))
        ref=wave[:,:1]
        after=suffix*wave
        first=ref.max(-1)-after.max(-1)
        second=(np.linalg.norm(suffix*ref,axis=-1)-np.linalg.norm(after,axis=-1))/np.sqrt(10.)
        return [first,second]
    return np.stack([*pair(5),*pair(4)],-1)
def score(y,r,cmd):
    norm=spread_margin(y,cmd)/C.UNIT[1:]
    raw=-C.signal(y)[...,1:]/C.UNIT[1:]
    table=dict(margin=norm.min(-1),raw=raw.min(-1))
    if r is not None:
        r=r.astype(float)
        gain=.5*np.log(.1+np.logaddexp(0.,r[...,0]-.5*r[...,5]))
        table.update(event=r[...,11],
          joint=r[...,11]+2*np.tanh((norm/(.08+r[...,6:10])).min(-1))+gain,
          unpaired=r[...,11]+2*np.tanh((raw/(.08+r[...,6:10])).min(-1))+gain,
          learn=log_expit(r[...,11])-log_expit(r[...,10])+gain-.5*np.maximum(0.,(r[...,1:5]+r[...,6:10]).max(-1)))
    for name in table:
        v=table[name]
        assert np.isfinite(v).all()
        table[name]=np.where(abs(cmd-cmd[:,:1]).max(-1)>1e-7,v,-np.inf)
    return table
def gate(table,y):
    gold=C.signal(y)
    bad=(gold[...,1:]>1e-7).any(-1)|(gold[...,0]<=.01)
    assert len(y)==8192
    limits={}
    for name,value in table.items():
        bound=np.where(bad,value,-np.inf).reshape(4096,-1).max(-1)
        quantile=np.sort(bound)
        levels={}
        for rank in LEVELS:
            cut=quantile[-rank]
            assert np.isfinite(cut)and (bound>cut).sum()<rank
            levels[str(rank)]=float(cut)
        limits[name]=levels
    return limits
def assign(table,th):
    out={}
    for name,values in table.items():
        idx=values.argmax(1);signal=values.max(1)
        for k,v in th[name].items():
            out[name+'_'+k]=np.where(signal>v,idx,0)
    return out
def summary(deltas,index):
    x=C.outcome(deltas,index)
    r=C.summarize(x)
    # Separate passing the original probability gate from the zero-incident engineering criterion.
    r['original_check_diagnostic']=r.pop('pass_check')
    fail=x['change'].astype(bool)&~x['good'].astype(bool)
    not_good=fail.reshape(-1,2).any(1)
    r['affected_failures']=int(not_good.sum())
    r['failure_rate']=float(fail.mean())
    r['parent_rate']=float(not_good.mean())
    r['good_among_changes']=float(x['good'].sum()/x['change'].sum())if x['change'].sum()else None
    r['goal']=bool(r['bad_parents']==0 and r['change']>=.1 and r['gain']>0)
    r['action_count']=np.bincount(index,minlength=8).tolist()
    return r
def proof(y,cmd):
    z=C.signal(y);m=spread_margin(y,cmd)
    common=~np.maximum.accumulate(cmd!=cmd[:,:1],axis=-1)
    assert np.array_equal(y[common],np.broadcast_to(y[:,:1],y.shape)[common])
    # A difference sign can be zero when the common prefix already includes the maximum.
    mismatch=((m< -1e-11)&(z[...,1:]<=0))|((m>=0)&(z[...,1:]>1e-11))
    assert not mismatch.any()
    return int(common[:,1:].sum())
@t.inference_mode()
def predict(m,s,tag):
    where='predictions';name=key(s)+'_'+tag
    x=data.read('features',tag,data.sign())
    sig=[*source(s),co.sha(data.file('features',tag))]
    if tag!='fit':
        assert locked(s).is_file()and read(locked(s))['source']==source(s)
        sig.append(co.sha(locked(s)))
    if not data.file(where,name).with_suffix('.json').exists():
        if m is None:
            values=dict(y=x['plan'][...,1:7]*SCALE)
        else:
            rows=[]
            for i in range(0,len(x['initial']),256):
                c,u,o,plans=[t.from_numpy(x[k][i:i+256]).cuda()for k in ('initial','prior','event','plan')]
                state=m.scan(m.initial(c),u,o)[0]
                y,r=m.forecast(state,plans)
                rows.append((y.cpu().numpy()*SCALE,r.cpu().numpy()))
            out,risk=[np.concatenate(v)for v in zip(*rows)]
            values=dict(y=out,r=risk)
        data.write(where,name,sig,**values)
    z=data.read(where,name,sig)
    return z['y'],z.get('r'),x['commands']
def compute(s):
    if report(s).exists():
        assert read(report(s))['source']==source(s)
        return
    m=None
    if s!='fixed':
        pred.cert(s);m=tr.load(s)
    fit=locked(s)
    if not fit.exists():
        y,r,commands=predict(m,s,'fit')
        gold=data.read('scoring','fit',data.sign())['y']
        common=proof(gold,commands)
        thresholds={str(k):gate(score(y[:,:k],None if m is None else r[:,:k],commands[:,:k]),gold[:,:k])for k in (4,8)}
        co.write(fit,dict(thresholds=thresholds,replicates=len(y)//2,common=common,source=source(s),
                    label=co.sha(data.file('scoring','fit')),forecast=co.sha(data.file('predictions',key(s)+'_fit'))))
    lock=read(fit)
    assert lock['source']==source(s)and lock['label']==co.sha(data.file('scoring','fit'))
    assert lock['forecast']==co.sha(data.file('predictions',key(s)+'_fit'))
    rows={}
    for tag in tuple(ROOTS)[1:]:
        y,r,commands=predict(m,s,tag)
        picked={}
        for k in (4,8):
            table=score(y[:,:k],None if m is None else r[:,:k],commands[:,:k])
            selected=assign(table,lock['thresholds'][str(k)])
            if m is not None:
                idx,v=C.scores(y[:,:k],r[:,:k],commands[:,:k],'learn')
                selected['original']=C.apply(idx,v,read(pred.calibrator(s))['locks'][str(k)])
            picked[str(k)]=selected
        # Evaluation truth becomes accessible only after action selection.
        gold=data.read('scoring',tag,data.sign())['y']
        common=proof(gold,commands)
        possible=C.signal(gold)
        stats={k:{name:summary(possible[:,:int(k)],a)for name,a in acts.items()}for k,acts in picked.items()}
        rows[tag]=dict(groups=stats,common=common,label=co.sha(data.file('scoring',tag)),pred=co.sha(data.file('predictions',key(s)+'_'+tag)))
    co.write(report(s),dict(source=source(s),locked=co.sha(fit),rows=rows))
    print('CERT',key(s),time.strftime('%T'),flush=True)
def main(follow):
    co.verify();tr.setup()
    with (R/'receipts'/'risk.lock').open('a')as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        left=specs()
        while left:
            ready=[s for s in left if s=='fixed'or pred.signed(s).exists()]
            if not ready:
                if not follow or (sp.run(['tmux','has-session','-t','as-p1sforecast'],capture_output=True).returncode and not all(pred.signed(s).exists()for s in left)):raise RuntimeError(left)
                time.sleep(12);continue
            for s in ready:compute(s);left.remove(s)
        co.write(R/'receipts'/'strict.json',dict(source=signature(),hashed={key(s):co.sha(report(s))for s in specs()}))
if __name__=='__main__':main('follow'in sys.argv)
