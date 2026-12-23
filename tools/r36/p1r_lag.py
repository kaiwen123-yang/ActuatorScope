"""Descriptive timing, action and correction diagnostics, conditional on the locked P1R result."""
import numpy as np
import p1r_score as s
from p1r_score import co,D,q,C,d,tr,read
from p1r_verify import value
def summarize(tag):
    truth=d.load(tag,['change','truth'])
    y=value(truth['truth'])
    preds=s.predictions(tag)
    base=value(preds['soft'][0][0])
    idx=1 if tag in ('up','down')else 2
    rows=np.arange(1,len(y),2)if tag in ('up','down')else np.arange(len(y))
    if tag in ('up','down'):
        age=112-truth['change'][rows]
        assert age.min()>=1 and age.max()<=20
        parts={str(i+1)+'-'+str(i+4):rows[(age>i)&(age<=i+4)]for i in range(0,20,4)}
    else:parts={'all':rows}
    result={}
    for phase,j in parts.items():
        needed=(y-base)[j,idx]
        result[phase]={}
        for mode in ('joint','gru','fixed','test_only','train_only','nopair','soft','fixedphys','carry','open','norest'):
            a=np.stack([value(pred[0])[j,idx]for pred in preds[mode]])
            move=a-base[j,idx]
            err=move-needed
            orig=float(np.mean(needed**2))
            delta=float(np.mean(move**2))
            align=float(np.mean(move*needed))
            final=float(np.mean(err**2))
            np.testing.assert_allclose(orig+delta-2*align,final,rtol=1.e-8,atol=1.e-8)
            result[phase][mode]=dict(n=len(j),initial_mse=orig,motion_mse=delta,twice=2*align,final_mse=final,
                cosine=align/max(np.sqrt(orig*delta),1.e-12),rms=float(np.sqrt(np.mean(err**2,axis=2)).mean()))
    return result
def run():
    co.verify()
    audit=read(D/'state'/'audit.json')
    assert audit['root_conditions']==184
    results={t:summarize(t)for t in ('up','down','heavy','normal','exact','far')}
    f=D/'reports'/'lag.json'
    co.write(f,dict(scope='synthetic retrospective; first post-change cut, otherwise final cut',
         source=[co.sha(__file__),co.sha(D/'state'/'audit.json')],values=results))
    print('TIMING',len(results))
if __name__=='__main__':run()
