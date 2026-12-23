"""Transferred P1S on independent P1T draws. Keep this comparison separate from the P1S and T decisions."""
import numpy as np,json,os
import p1t_directions as e
import p1t_score as m
from p1t_score import TEST,STRESS,co,s,D,R
def main():
    co.verify()
    methods=(*m.PHYS,'p1s_abc','p1s_gru')
    records={k:m.validate(k)for k in methods}
    metrics={};effects={'legacy':{},'new_physics':{},'additional':{}}
    for tag in TEST:
        if tag in STRESS:cases=s.cases(m.alias(tag))[-1:]
        else:cases=s.cases(tag)
        for name,_,j in cases:
            label=tag+'_'+name
            rows={k:m.col(k,tag,name)for k in methods}
            if tag=='unseen':
                rows={k:np.array(records[k]['roots'][tag]['motion']['average'][-1])for k in methods}
            if name=='preload':rows['zero']=m.col('p1s_abc',tag,'zero')
            metrics[label]={k:float(v.mean())for k,v in rows.items()}
            if tag in ('exact','unseen'):continue
            for k,v in rows.items():
                if k=='p1s_abc':continue
                scope,count=('additional',50)if tag in STRESS else ('new_physics',51)if k in m.NEW else ('legacy',72)
                effects[scope][label+'_'+k]=s.diff(v-rows['p1s_abc'],count)
    assert [len(v)for v in effects.values()]==[72,51,50]
    counts={key:sum(row['lower']>0 for row in z.values())for key,z in effects.items()}
    directions={k:e.alignment(k)for k in ('p1s_abc','p1s_gru')}
    co.write(R/'transferred.json',dict(source=[co.sha(__file__),*e.signature()],
        inputs={k:co.sha(m.signed(k))for k in methods},metrics=metrics,
        scopes=effects,positive=counts,direction=directions))
    print(counts,flush=True)
    for v in effects.values():print('vs GRU',sum(r['lower']>0 for k,r in v.items()if k.endswith('p1s_gru')))
if __name__=='__main__':main()
