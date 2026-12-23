"""Alternate A: verify paired interventions directly from stored teacher and predictions."""
from pathlib import Path
import json,sys,fcntl
import numpy as np
from scipy.stats import t
import p1r_change as ch
import p1r_score as s
from p1r_verify import near,value,contrasts
from p1r_support import co,E,D,tr,q,read,TEST
from p1r_report import table
def check():
    co.verify()
    f=E/'reports'/'result.json';sig=read(E/'state'/'scored.json');r=read(f)
    assert sig['sha']==co.sha(f)and r['source']==ch.source()
    weights={};checked=won=parents=0
    for k in ch.MODES:
        for j in tr.SEEDS:
            key=ch.name(k,j);a=ch.receipt(k,j)
            assert a==r['training'][key]and a['steps']==2048
            weights[key]=a['sha']
            weights['original_'+key]=tr.receipt(q.spec(k,j))['sha']
    sets=[]
    for tag in TEST:
        source=E/'raw'/(tag+'.npz')
        assert co.sha(source)==read(ch.a.path(tag).with_suffix('.json'))['raw']
        with np.load(source)as ar:
            y=value(ar['truth'])
            assert y.shape==(1024,3,30)
            parents+=len(y)//2
        pred=E/'pred'/(tag+'.npz')
        assert co.sha(pred)==r['metrics'][tag]['sha']
        with np.load(pred)as ar:
            for case,key,ix in s.cases(tag):
                name=tag+'_'+case
                x=r['table'][name]
                by={}
                for method in ar.files:
                    by[method]=np.mean([contrasts(value(a)-y)[key][:,ix]for a in ar[method]],0)
                    near(by[method].mean(),x['values'][method])
                if key=='interaction':near(contrasts(y)[key][:,ix].mean(),x['values']['zero'])
                for other,test in x['checks'].items():
                    diff=by[other]-by['after_joint']
                    lo=diff.mean()+t.ppf(.025/36,511)*diff.std(ddof=1)/np.sqrt(512)
                    near(lo,test['lower']);near(diff.mean(),test['gain']);checked+=1;won+=int(lo>0)
                sets.append((name,x))
    assert checked==36 and won==r['positive']and parents==4096
    rows=['# A 的持续证据规则　独立复核','[事前约定](p1r_support.md) · [数值与曲线](p1r_support_results.json)',
       '每组 512 个独立父。负载作用差 RMS 为 mrad，静置组用预压的作用差之差。早晚切点均以命令起点为准。各网络均用原来的 16 轮训练和三个种子，变更的是 A 对假设的权重规则。物理列是没有神经修正的相应参考。',
       table(['分组','原物理均值','新物理均值','固定标定','原 B','新 B','原 GRU','新 GRU','零差'],[
           [name,*[v['values'][k]for k in ('soft','prior','fixedphys','before_joint','after_joint','before_gru','after_gru')],v['values'].get('zero','—')]for name,v in sets]),
       f'预设 36 项中有 {won} 项校正下界为正。对手减新 B，正下界支持新 B。',
       table(['分组','对照','增益','下界','退步父'],[[name,k,a['gain'],a['lower'],a['worse']]for name,v in sets for k,a in v['checks'].items()])]
    out=E/'reports'/'table.md';out.write_text('\n\n'.join(rows)+'\n')
    co.write(E/'state'/'audit.json',dict(source=co.sha(__file__),weights=weights,summary=co.sha(out),result=co.sha(f),
         models=6,updates=12288,tested=checked,passed=won,parents=parents))
    print('SUPPORT VERIFIED',checked,won,flush=True)
if __name__=='__main__':check()
