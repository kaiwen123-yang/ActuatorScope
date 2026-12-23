"""First nine locked outcomes. This summary must agree with the eventual P1P audit."""
import json
from pathlib import Path
import numpy as np
import p1p_score as s
from p1p_score import co,tr,q,d,D
from p1p_verify import values,measure
def run():
    co.verify()
    regs=[q.job(k,seed=seed)for k in q.PRIMARY for seed in tr.SEEDS]
    weights={tr.name(spec):s.verify(spec)['weight']for spec in regs}
    table={};passed=0;total=0
    for tag in d.TEST:
        paired=tag in s.PAIRS
        z=d.read(tag,['truth'])['truth'].astype(float)
        ground=values(z)
        physics=s.physics(tag)[0]
        rows={}
        for k in ('best','soft',*q.PRIMARY):
            if k in physics:
                items=[physics[k]]
            else:
                items=[]
                for seed in tr.SEEDS:
                    with np.load(s.archive(q.job(k,seed=seed)))as ar:items.append(ar[tag])
            vals=[measure(values(a)-ground,paired) for a in items]
            rows[k]={m:np.mean([v[m] for v in vals],0)for m in vals[0]}
        if paired:rows['zero']=measure(-ground,True)
        metric='long' if paired else 'primary'
        checks={}
        if tag in (*s.PRIMARY,*s.PAIRS):
            for k in (('best','gru','zero')if paired else ('best','soft','gru')):
                checks[k]=s.compare(rows[k][metric],rows['port'][metric])
                passed+=int(checks[k]['lower']>0);total+=1
        means={k:{m:float(v.mean())for m,v in row.items()}for k,row in rows.items()}
        table[tag]=dict(n=len(rows['best']['primary']),metrics=means,tests=checks)
        print(tag,{k:round(v[metric],4)for k,v in means.items()},flush=True)
    assert total==21 and sum(v['n']for v in table.values())==18432
    guard=table['exact']['metrics']['port']['primary']<=1.05*table['exact']['metrics']['best']['primary']
    co.write(D/'reports'/'first.json',dict(source=[co.sha(__file__),*s.signature()],weights=weights,
             scope='primary three-seed rows, full job registry independently audited separately',
             table=table,pass_count=passed,tests=total,matched=guard))
    print('PRIMARY',passed,total,guard)
if __name__=='__main__':run()
