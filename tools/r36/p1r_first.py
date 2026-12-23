"""First 6 models, same primary formulas, no checkpoint or root selection."""
import numpy as np
import p1r_score as s
from p1r_score import d,co,C,q,D,tr,read,TEST
from p1r_verify import value,contrasts
def run():
    co.verify()
    rows={};total=positive=0
    weights={}
    for tag in TEST:
        truth=value(d.load(tag,['truth'])['truth'])
        zero=contrasts(-truth)
        by={k:contrasts(value(a)-truth)for k,a in s.physical(tag).items()}
        for method in ('joint','gru','train_only'):
            items=[]
            for seed in tr.SEEDS:
                spec=q.spec('joint'if method=='train_only'else method,seed)
                weights[tr.key(spec)]=s.cert(spec)['weight']
                with np.load(s.path(spec))as z:
                    y=z[s.key(tag,method!='train_only')]
                items.append(contrasts(value(y)-truth))
            by[method]={k:np.mean([a[k]for a in items],0)for k in items[0]}
        for case,metric,idx in s.cases(tag):
            vals={k:r[metric][:,idx]for k,r in by.items()}
            if metric=='interaction':vals['zero']=zero[metric][:,idx]
            est={k:float(a.mean())for k,a in vals.items()}
            comparisons={}
            if tag!='exact':
                for control in ('fixedphys','map','soft','gru',*(['zero']if 'zero'in vals else [])):
                    obj=s.compare(vals[control],vals['joint'])
                    total+=1;positive+=int(obj['lower']>0)
                    comparisons[control]=obj
            print(tag,case,{k:round(v,4)for k,v in est.items()},flush=True)
            rows[tag+'_'+case]=dict(means=est,paired=comparisons)
    assert total==38 and len(weights)==6
    co.write(D/'reports'/'first.json',dict(weights=weights,source=[co.sha(__file__),*s.sign()],positive=positive,total=total,table=rows))
    print('FIRST',positive,total,flush=True)
if __name__=='__main__':run()
