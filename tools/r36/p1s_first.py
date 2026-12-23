"""Primary-only readout. Never uses validation curves to choose an epoch or a model."""
from pathlib import Path
import numpy as np,os,sys,json,time,fcntl,subprocess as sp
import p1s_score as s
import p1s_directions as a
from p1s_score import co,C,D,R,pred,read,q,tr,TEST
def summarize():
    primary=read(R/'early.json')
    assert s.comparisons()==primary['results']and primary['source']==s.sign()
    modes=(*s.PHYS,'abc','gru')
    table={mode:s.validate(mode)['roots']for mode in modes}
    rows={};choice={};lag={}
    for k in TEST:
        for name,field,i in s.cases(k):
            key=k+'_'+name;row={}
            for m in modes:
                data=table[m][k]['motion']
                row[m]=dict(mean=data[field][i],tail=data['tail_'+name],individual=data['seed_'+name])
            if k in s.REST:row['zero']=dict(mean=data['zero'][i])
            rows[key]=row
        if k in s.CHANGE:
            raw=s.d.read(k,['params'])['params']
            delays=112-raw[1::2,16].astype(int)
            assert min(delays)>=1 and max(delays)<=20
            tag={}
            for start,stop in ((1,4),(5,8),(9,12),(13,16),(17,20)):
                idx=(delays>=start)&(delays<=stop)
                vals={m:s.arr(m,k,['early'])['early'][idx]for m in modes}
                tag[str(start)+'-'+str(stop)]=dict(n=int(idx.sum()),means={m:float(v.mean())for m,v in vals.items()},
                    comparison=s.diff(vals['gru']-vals['abc'],25))
            lag[k]=tag
    for k in ('check',*TEST):
        entry={}
        for m in ('abc','gru'):
            x=table[m][k]
            rank={name:{f:v[f]for f in ('change','risk_if_changed','gain','bad','harm','burden')}for name,v in x['decision']['8'].items()if name in ('learn10','wave10','prob10','mean10','locked')}
            entry[m]=dict(selected=rank,previous=x['decision']['4']['locked']['change'],
                     independent=x['decision']['8']['locked']['seeds']if k=='check'else None,
                     onestep=x['one_step'])
        choice[k]=entry
    breakdown={m:a.analyze(m)for m in ('abc','gru')}
    co.write(R/'first_tables.json',dict(code=[co.sha(__file__),co.sha(a.__file__),*s.sign()],source=co.sha(R/'early.json'),
       motion=rows,lag=lag,decision=choice,evidence=breakdown))
    print('PRIMARY',primary['results']['motion_positive'],primary['results']['risk_positive'],primary['results']['matched'],
      primary['results']['check']['all_seeds_check'],flush=True)
    for m,r in breakdown.items():print(m,r['bytime']['load_vs_other'],flush=True)
def main(follow):
    co.verify()
    with (D/'state'/'first.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (R/'early.json').exists():
            if not follow or (sp.run(['tmux','has-session','-t','=as-p1sscore2'],capture_output=True).returncode and not (R/'early.json').exists()):
                raise RuntimeError('primary results missing')
            time.sleep(9)
        summarize()
if __name__=='__main__':main('follow'in sys.argv)
