"""Reconstruct full charge, physical effort and movement choices on the held weak-pulse cases."""
from scipy.stats import t
import numpy as np
import p1r_weak as w
import p1r_oracle as oracle
from p1r_report import table
from p1r_verify import near
from p1r_score import co,D,d,C,tr,q,read
R=D/'reports'
def weak():
    report=read(R/'weak.json')
    assert report['source']==w.source()and co.sha(R/'weak.json')==read(D/'state'/'weak.json')['sha']
    tests=positive=passed=0
    for tag,record in report['roots'].items():
        f=D/'pred'/('weak_'+tag+'.npz')
        data=w.wd.get(tag)
        assert co.sha(f)==record['record']and record['source']==co.sha(w.wd.file(tag))
        truth=data['truth']
        with np.load(f)as ar:
            for model in ('joint','gru','physical'):
                z=record['rows'][model]
                cost={};load={}
                for arm in ('net','mask','wait','risk','info'):
                    all_y=[]
                    for seed in (tr.SEEDS if model!='physical'else [None]):
                        prefix=model+'_'+str(seed)+'_'
                        pulse=ar[prefix+arm+'_pulse'];cmd=ar[prefix+arm+'_pick']
                        np.testing.assert_array_equal(pulse[::2],pulse[1::2])
                        if arm=='mask':
                            np.testing.assert_array_equal(pulse,ar[prefix+'net_pulse'])
                            np.testing.assert_array_equal(cmd[::2],cmd[1::2])
                        all_y.append(truth[np.arange(len(cmd)),pulse,cmd])
                    y=np.stack(all_y).astype(float)
                    mass=np.stack([fn(y[:,:,-l:,c])for l in (10,26)for c in (5,4)for fn in
                       (lambda x:np.max(abs(x),2),lambda x:np.sqrt((x*x).mean(2)))],2)
                    e=y[...,3].copy();e[:,:,16:]-=data['goal'].repeat(2)[None,:,None]
                    loss=1000.*np.linalg.norm(e,axis=-1)/np.sqrt(26.)
                    cost[arm]=loss.mean(0).reshape(-1,2).mean(1)
                    load[arm]=mass.mean((0,1))
                    near(cost[arm].mean(),z['metrics'][arm]['full']);near(load[arm],z['metrics'][arm]['burden'])
                for arm,u in z['comparisons'].items():
                    delta=cost[arm]-cost['net']
                    bound=delta.mean()+t.ppf(.025/8,511)*delta.std(ddof=1)/np.sqrt(512.)
                    near(u['lower'],bound);near(load['net']-load[arm],u['burden'])
                    if model=='joint':
                        tests+=1;positive+=int(bound>0);passed+=int(bound>0 and u['ok'])
    assert tests==8 and positive==report['positive']and passed==report['positive_with_effort']
    return report
def main():
    co.verify()
    info=read(R/'value.json')
    bound=read(R/'opportunity_bound.json')
    assert bound['reference']==co.sha(R/'value.json')and bound['source']==co.sha(oracle.__file__)
    extra=weak()
    lines=['# A 取得的信息能否让 C 改变动作',
        '[原预设](p1r_value.md) · [原始结果](p1r_value.json) · [条件上限](p1r_opportunity_bound.json) · [独立弱探测](p1r_weak.md) · [弱探测结果](p1r_weak.json)',
        '每根 512 对模拟对象，静置后可能换载，探测前两臂无法区分。时长统一为 16 拍信息期加 10 拍动作。每个位置计划相同，学习方法各三种子。完整 26 拍 RMS 相对零位与非零任务目标分段计算，单位 mrad。八项为任务及全段的采样电流和传动轴矩峰值与 RMS。',
        '## 原幅度 0.043 rad',
        '对照减主动规则，正增益支持主动规则。mask 比较同样的脉冲，差异只来自是否使用信息期的新报文。相对等待另含脉冲本身造成的运动与负担。']
    for tag in ('benign','hard'):
        group=info['roots'][tag]['stats']
        lines.append(table([tag,'方法','触发率','全程','后悔','相对屏蔽','校正下界','相对等待','校正下界','对等待八项不升'],
            [[tag,k,g['metrics']['guard']['active']['trigger'],g['metrics']['guard']['active']['full'],
             g['metrics']['guard']['active']['regret'],*[g['gains'][m][v]for m in ('guard_active_masked','guard_wait') for v in ('gain','lower')],
             g['gains']['guard_wait']['all_nonincreasing']]for k,g in group.items()]))
    lines+=['## 已知真值的上限',
        '仅诊断。允许提前知道一对孪生对象的全部可能响应和等概率先验。等待比较器在两臂选同一最优任务动作。探测必须先选同一个脉冲，随后允许完全揭示真实物体并分别选最优动作。负担版同时要求每个真实物体的八项都不超过等待比较器。参考本身具有特权，界限只适用于这四个脉冲与四个任务动作。',
        table(['分组','父','完全信息后可能改善','加入负担约束后可能改善','允许放弃时均值上限','带负担上限'],
         [[tag,*[v[k]for k in ('parents','worth_perfect','worth_perfect_effort','best_nonzero_or_wait_gain','constrained_best_or_wait_gain')]]
         for tag,v in bound['results'].items()]),
        '## 0.012 rad，另两个独立新根',
        'net 先比较预计全部 RMS 并按预计负担筛选。risk 仅按全程代价选探测，info 按原信息代理。三者后十拍都用约束动作选择。与原幅度使用不同对象，跨批差异不能单独归为幅度。']
    for tag in ('benign','hard'):
        group=extra['roots'][tag]['rows']
        lines.append(table([tag,'方法','触发率','net','risk','info','屏蔽','等待','对等待下界','对等待八项不升'],[
         [tag,k,v['metrics']['net']['trigger'],*[v['metrics'][m]['full']for m in ('net','risk','info','mask','wait')],
            v['comparisons']['wait']['lower'],v['comparisons']['wait']['ok']]for k,v in group.items()]))
    lines.append(f"原幅度联合主模型 8 项中 {info['positive']} 项跟踪下界为正。弱探测 8 项中 {extra['positive']} 项跟踪下界为正，{extra['positive_with_effort']} 项同时通过负担筛选。不能将相对强制激励的收益当成相对等待的收益。")
    (R/'decision.md').write_text('\n\n'.join(lines)+'\n')
    co.write(D/'state'/'decision.json',dict(source=co.sha(__file__),oracle=co.sha(R/'opportunity_bound.json'),weak=co.sha(R/'weak.json'),
                 summary=co.sha(R/'decision.md'),positive=extra['positive'],combined=extra['positive_with_effort']))
    print('DECISION VERIFIED',extra['positive'],extra['positive_with_effort'])
if __name__=='__main__':main()
