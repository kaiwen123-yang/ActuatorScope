"""Reconstruct information gains and the eight effort differences from saved choices."""
from pathlib import Path
import json,fcntl
import numpy as np
from scipy.stats import t
import p1r_value as v
import p1r_score as s
from p1r_score import D,co,tr,q,read,TEST,C,cases
from p1r_verify import near
def run():
    co.verify()
    info=read(D/'reports'/'value.json')
    assert info['source']==v.sign()and read(D/'state'/'value.json')['sha']==co.sha(D/'reports'/'value.json')
    checked=tests=won=allgood=0
    for tag in v.exp.ROOTS:
        data=v.exp.read(tag)
        evidence=info['roots'][tag]
        f=D/'pred'/('opportunity_'+tag+'.npz')
        assert co.sha(f)==evidence['records']and co.sha(v.exp.file(tag))==evidence['source']
        with np.load(f)as saved:
            for method in ('physical','joint','gru','nopair'):
                seeds=[None]if method=='physical'else tr.SEEDS
                for policy in ('open','guard'):
                    agg={};loads={}
                    for rule in ('active','wait','early','late','active_masked','wait_masked','early_masked','late_masked'):
                        name=policy+'_'+rule
                        times=[];burdens=[]
                        for seed in seeds:
                            key=method+'_'+str(seed)+'_'+name
                            pulse=saved[key+'_pulse'];action=saved[key+'_command']
                            np.testing.assert_array_equal(pulse[::2],pulse[1::2])
                            if rule.endswith('masked'):
                                np.testing.assert_array_equal(pulse,saved[key.replace('_masked','')+'_pulse'])
                                np.testing.assert_array_equal(action[::2],action[1::2])
                            chosen=data['truth'][np.arange(len(pulse)),pulse,action].astype(float)
                            e=chosen[...,3].copy();e[:,-10:]-=data['goal'].repeat(2)[:,None]
                            times.append(1000*np.linalg.norm(e,axis=-1)/np.sqrt(26))
                            b=np.stack([fn(chosen[:,-l:,k])for l in (10,26)for k in (5,4)for fn in
                              (lambda x:np.max(abs(x),1),lambda x:np.sqrt((x*x).mean(1)))],1)
                            burdens.append(b)
                        agg[rule]=np.mean(times,0).reshape(512,2).mean(1)
                        loads[rule]=np.mean(burdens,(0,1))
                        record=evidence['stats'][method]['metrics'][policy][rule]
                        near(agg[rule].mean(),record['full']);near(loads[rule],record['burden'])
                        checked+=1
                    for other in ('active_masked','wait','early','late'):
                        diff=agg[other]-agg['active']
                        low=diff.mean()+t.ppf(.025/8,511)*diff.std(ddof=1)/np.sqrt(512)
                        r=evidence['stats'][method]['gains'][policy+'_'+other]
                        near(low,r['lower']);near(loads['active']-loads[other],r['delta'])
                        if method=='joint' and policy=='guard':
                            tests+=1;won+=int(low>0);allgood+=int(low>0 and r['all_nonincreasing'])
    assert checked==128 and tests==8 and info['positive']==won and info['all_pass']==(allgood==8)
    first=read(D/'reports'/'first.json');main=read(D/'reports'/'main.json')
    assert first['positive']==main['passed']
    for tag in TEST:
        for case,k,idx in cases(tag):
            r=first['table'][tag+'_'+case]
            for n,z in r['means'].items():
                if n!='zero':near(z,main['roots'][tag]['methods'][n][k][idx])
            for n,test in r['paired'].items():near(test['lower'],main['roots'][tag]['tests'][n+'_'+case]['lower'])
    report=dict(source=co.sha(__file__),main=co.sha(D/'state'/'audit.json'),value=co.sha(D/'reports'/'value.json'),
      first=co.sha(D/'reports'/'first.json'),policies=checked,tests=tests,positive=won,passed_including_effort=allgood)
    co.write(D/'state'/'secondary.json',report);print('SECONDARY',report)
if __name__=='__main__':run()
