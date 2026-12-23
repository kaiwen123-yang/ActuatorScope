"""Collect secondary studies without mixing them into the 21 primary tests."""
import json,sys
import numpy as np
from pathlib import Path
from scipy.stats import t
from p1p_report import table,R
import p1p_score as s
import p1p_moment_train as mt
import p1p_newroots as fresh
import p1p_clock as clock
import p1p_refresh as refresh
import p1p_switch as switch
from p1p_verify import values,measure
from p1p_score import D,co,read,q,tr
E=fresh.E
def outcomes():
    meta=read(E/'scored.json')
    f=E/'reports'/'check.json'
    assert meta['sha']==co.sha(f)
    result=read(f)
    assert result['source']==co.sha(Path(__file__).with_name('p1p_moment_score.py'))
    tests=won=parents=records=0
    for k in mt.MODES:
        for seed in tr.SEEDS:
            r=mt.receipt(k,seed)
            assert result['model_records'][mt.key(k,seed)]==r
    for k,weight in result['weights'].items():
        for i,seed in enumerate(tr.SEEDS):
            assert weight[i]==(mt.receipt(k,seed) if k in mt.MODES else tr.receipt(q.job(k,seed=seed)))['sha']
    for tag,row in result['primary'].items():
        d=fresh.fetch(tag)
        assert result['data']['hashes'][tag]==co.sha(fresh.file(tag))
        n=len(set(d['group']));parents+=n
        truth=values(d['truth'])
        p=E/'pred'/(tag+'.npz')
        assert row['n']==n and row['sha']==co.sha(p)
        paired=tag in s.PAIRS;field='long'if paired else 'primary'
        with np.load(p)as a:
            calc={}
            for k in (*a.files,'best','soft'):
                data=d[k][None]if k in ('best','soft')else a[k]
                errs=[measure(values(v)-truth,paired)[field]for v in data]
                calc[k]=np.mean(errs,axis=0)
                value=row['metrics'][k][field]
                np.testing.assert_allclose(calc[k].mean(),value['error']if paired else value)
                records+=len(data)
            calc['zero']=measure(-truth,paired)[field]
            for k,b in row['pairs'].items():
                delta=calc[k]-calc['moment']
                lo=delta.mean()+t.ppf(.025/30,n-1)*delta.std(ddof=1)/np.sqrt(n)
                np.testing.assert_allclose(lo,b['lower'],atol=1.e-7)
                tests+=1;won+=int(lo>0)
    assert parents==7168 and won==result['positive']and tests==30 and records==136
    return result
def final():
    x=outcomes();freshrows=x['primary']
    first=read(R/'first.json')
    full=read(R/'main.json')
    assert first['pass_count']==full['passed']
    for k,row in first['table'].items():
        for test,stat in row['tests'].items():
            for name,value in stat.items():np.testing.assert_allclose(value,full['roots'][k]['comparison'][test][name],atol=1.e-7)
    sw=read(R/'switch.json')
    assert sw['source'][0]==co.sha(switch.__file__)
    for tag,a in sw['rows'].items():
        f=D/'pred'/('shift_'+tag+'.npz')
        assert a['sha']==co.sha(f)
        with np.load(f)as pred:
            y=fresh.d.read(tag,['truth'])['truth']
            for name,v in measure(values(pred['prediction'])-values(y),tag in s.PAIRS).items():
                np.testing.assert_allclose(pred[name],v,atol=1.e-7)
    clocks=read(R/'clock.json')
    assert clocks['code']==clock.stamp()
    for k,v in clocks['stats'].items():
        assert clocks['source']['files'][k]==co.sha(clock.folder(k))
        for method,z in clock.assess(k)['results'].items():
            for a,b in z.items():np.testing.assert_allclose(v['results'][method][a],b,atol=1.e-7)
    ref=read(R/'refresh.json')
    assert ref['source']['source']==refresh.source()
    assert ref['source']['sha']==co.sha(D/'tmp'/'refresh.npz')
    for k,v in ref['weights'].items():assert v==[tr.receipt(q.job(k,seed=j))['sha']for j in tr.SEEDS]
    head=['# P1P 补充检验汇总',
       '[新根预设](p1p_moment.md) · [30 项逐项结果](p1p_moment_results.json) · [额外换载物理](p1p_switch.json) · [刷新证据](p1p_refresh.json) · [时间分配](p1p_clock.json)',
       '补充检验源自主组部分结果出现后的假设，用新生成根复核。每种网络三种子，不在原 21 项上重新挑赢家。moment 与 locked 只相差末速度的时间矩项。其他结构之间同时改变了历史读入和内部动态，不可把差归为单个部件。',
       '## 新的 7,168 个独立对象',
       '八组均列 mrad。两组 idle 使用长静置的正反预载作用差误差，其余按三个换案和十个时点合并。']
    modes=('best','soft','port','gru','attention','locked','moment')
    def item(k,mode):
        m=freshrows[k]['metrics'][mode]
        return m['long']['error']if k in s.PAIRS else m['primary']
    head.append(table(['根','独立父',*modes],[[k,freshrows[k]['n'],*[item(k,m)for m in modes]]for k in fresh.TAGS]))
    head.append('## moment 的 30 个同时下界')
    head.append('按对手减 moment，正下界支持 moment。正确族单列。零差预测只在静置组中比较。')
    head.append(table(['根','对照','增益','校正下界','退步父'],[[k,m,z['gain'],z['lower'],z['worse']]
               for k,row in freshrows.items()for m,z in row['pairs'].items()]))
    head+=['## 旧证据与新参考的后验检查',
         '新根 397310，128 条连续轨迹，条件为惯量改变后超过 40 拍。列出实际作用差误差及其相对更新惯量但保留旧证据的增益。物理更新与学习更新均不可读真实切换时间。']
    head.append(table(['模式','物理','B','GRU'],[[key,ref['physics'][key]['late']['average']if key in ref['physics']else '同 adaptive',
      *[ref['networks'][mode][key]['late']['average']for mode in ('port','gru')]]for key in refresh.TREAT]))
    head.append(table(['相对 adaptive','增益','六项校正下界','退步父'],[[k,*[a[key]for key in ('gain','lower','worse')]]for k,a in ref['paired'].items()]))
    head+=['## 相容时钟的诊断下界',
        '只在已知生成参数、总延迟和组内先验的诊断中使用。每父枚举时间分配，检查所有可见报文相等。idle 组对共同物体的长静置正反预载共享分配，其他组使用动作作用差。下界和积分误差为 mrad。占比为时钟条件方差除以条件均方误差，不适用于直接相减平均 RMS。',
        table(['根','相容分配','三角下界','B 积分误差','B 占比','GRU 占比'],[
         [tag,v['profiles'],v['lower'],v['results']['port']['mean_rms'],*[f"{v['results'][k]['clock_fraction']*100:.2f}%"for k in ('port','gru')]]
          for tag,v in clocks['stats'].items()])]
    (R/'supplement.md').write_text('\n\n'.join(head)+'\n')
    co.write(D/'state'/'supplement.json',dict(code=co.sha(__file__),primary=co.sha(D/'state'/'audit.json'),
        extra_updates=6*mt.STEPS,extra_parents=7168,checks=30,positive=x['positive'],correct=x['protected'],
        verified_estimators_per_root=17,extra_roots=8,summary=co.sha(R/'supplement.md'),check=co.sha(E/'reports'/'check.json')))
    print('SUPPLEMENT VERIFIED',x['positive'],x['protected'])
if __name__=='__main__':co.verify();final()
