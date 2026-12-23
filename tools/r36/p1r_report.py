"""P1R aggregate-only tables. No retraining, no test-time selection."""
from p1r_score import d,q,tr,C,A,co,D,TEST,read,cases,compare
import numpy as np
R=D/'reports'
def table(h,rows):
    def val(x):return f'{x:.4f}' if isinstance(x,(np.floating,float))else str(x)
    return '\n'.join('|'+'|'.join(map(val,r))+'|'for r in [h,['---',*['---:']*(len(h)-1)],*rows])
def tagrows(results):
    for tag in TEST:
        for case,k,idx in cases(tag):
            yield tag,case,k,idx,results[tag]['methods']
def report():
    audit=read(D/'state'/'audit.json')
    for k,sha in audit['files'].items():assert sha==co.sha(R/(k+'.json'))
    main=read(R/'main.json');data=main['roots']
    live=read(R/'online.json');probe=read(R/'probe.json')
    evidence=read(R/'evidence.json')
    lines=['# P1R　连续预测与联合诊断数值',
      '[协议](p1r_plan.md) · [联合算法](p1r_train.md) · [全分组指标](p1r_main.json) · [训练记录](p1r_runs.json) · [核验](p1r_audit.json)',
      '每个独立父有两条历史。主表为负载角作用差误差，越小越好，单位 mrad。普通、重载和外推在 160 拍取两臂平均。换载在 112 和 160 拍只取变化臂。静置在 160 拍取两条预载历史的作用差之差。每次先在三个换案相对回零的十个点合并 RMS，再平均种子与独立父。每根 1,024 个父。正确物理族另列保护条件。主组 16 轮末步，三种子。小模型和单项消融只有 4811。']
    names=['fixedphys','map','soft','joint','gru','fixed','test_only','train_only','nopair']
    lines+=['## 同一历史和物理参考',
           table(['根','切点',*names],[[t,d.CUTS[i],*[b[a][k][i]for a in names]]for t,case,k,i,b in tagrows(data)]),
           'fixedphys 为初始标定物理，map 和 soft 分别为 A 更新后的最大支持分支及分布均值。joint 为动态训练与动态运行。fixed 两端固定，test_only 仅推理时更新，train_only 仅训练时更新，nopair 关闭差中差监督。不同参考条件使用对应的同一份模型。',
           '## 主比较',
           f"38 项单侧差值按族错误率 0.025 校正，正下界 {main['passed']} 项。增益为对手减 joint。正确族相对固定物理退步不超过 5% 的条件"+('通过。'if main['protected']else '没有通过。'),
           table(['分组','对照与切点','增益','下界','退步父','最大退步'],[[tag,k,v['gain'],v['lower'],v['worse'],v['max_loss']]for tag,r in data.items()for k,v in r['tests'].items()])]
    other=['joint','carry','norest','open','joint_small','gru_small']
    lines+=['## 诊断版本',
       'carry 保留重复解释的增量，norest 去掉额外静置释放，open 去掉网络报文校正但 A 仍更新，small 是约 80 万参数。下表 joint 同样仅取 4811，便于归因。']
    rows=[]
    for tag,case,k,i,b in tagrows(data):
        runs=q.jobs()
        vals={}
        for name in other:
            mode='joint'if name=='joint_small'else 'gru'if name=='gru_small'else name
            spec=q.spec(mode,level=0 if name.endswith('_small')else 1)
            from p1r_score import path
            truth=d.load(tag,['truth'])['truth'].astype(float)
            with np.load(path(spec))as f:vals[name]=C.metrics(truth,f[tag])[k][:,i].mean()
        rows.append([tag,d.CUTS[i],*[vals[n]for n in other]])
    lines.append(table(['根','切点',*other],rows))
    lines+=['## 末切点的机制与动作差中差',
      'zero 等于直接假设机制或前史不改变动作效果时的误差。与 C 的训练比较使用同一个 joint 结构及相同训练量。',
      table(['根','zero','物理均值','joint','nopair','gru','B 预测幅度'],[[t,r['methods']['joint']['zero'][2],
        *[r['methods'][k]['interaction'][2]for k in ('soft','joint','nopair','gru')],r['methods']['joint']['amplitude'][2]]for t,r in data.items()])]
    for key,title in [('absolute','绝对负载角 RMS，mrad'),('current','电流误差，A'),('shaft','传动轴矩误差，N·m'),
            ('current_peak','采样电流峰值绝对误差，A'),('shaft_peak','采样轴矩峰值绝对误差，N·m')]:
        lines+=[table([title,*names[:5]],[[t,*[r['methods'][n][key][2]for n in names[:5]]]for t,r in data.items()])]
    lines+=['## C 的同预算动作比较',
      '四案均在第 160 拍分支，两个孪生臂等权。open 仅比较负载角 RMS，guard 要求预测负担不高于回零。gain 为模拟实际回零减所选动作的跟踪误差，regret 为所选减模拟最优。违规是四项采样负担中至少一项高于本条历史的回零。仅为预报后查表，不能代替闭环或安全验收。',
      table(['分组','方法','open 错选','open regret','guard 换案率','guard gain','guard regret','guard 违规率'],
          [[tag,n,*[r['methods'][n][k]for k in ('open_wrong','open_regret','guard_nonzero','guard_gain','guard_regret','guard_exceeded')]]
             for tag,r in data.items()for n in ('soft','joint','nopair','gru')])]
    lines+=['## A 的被动辨识',
       '从每条轨迹已到报文计算有效惯量分布均值。仅评分用仿真惯量，还原惯量不是入选条件。相对标定值朝变化方向移动超过 0.002 kg·m² 为事后诊断标记。假阳性取同父未换载臂。误差单位 kg·m²。',
       table(['组','新报文数','固定误差','动态误差','方向命中','假阳性'],
             [[tag,lag,*[evidence['roots'][tag]['by_lag'][str(lag)][k]for k in ('fixed','mae','directional_rate','false_positive')]]
               for tag in ('up','down')for lag in (0,1,2,4,8,16,32,48)])]
    lines+=['## A 的主动信息与完整代价',
      '1,024 个独立父。统一等待或探测 4 拍再做 10 拍任务。active 自主选择，masked 同一选择但屏蔽报文。matched 只在相同触发样本上随机选方向，fixed 无条件等幅随机脉冲，wait 等时等待。blindpulse、blindwait 为屏蔽对应报文。下表采用 guard，跟踪、全段和后悔单位 mrad。越界相对于等待加回零。详细八项负担与非约束动作见 JSON。',
      table(['方法','探测规则','触发率','熵','跟踪','全段','后悔','相对等待越界'],
        [[n,k,*[v[a]for a in ('rate','entropy','tracking','full','regret','cross_wait')]]for n,r in probe['stats'].items()for k,v in r['policies']['guard'].items()]),
      '每种方法各自检验 open 与 guard 共八项全程 RMS，按 0.025/8 计算单侧下界。正增益支持 active。负担不升只检查均值，不构成每个对象的保证。',
      table(['方法','对照','全程增益','校正下界','任务增益','八项均值均不升'],
        [[k,z,v['gain'],v['lower'],v['task_gain'],v['all_nonincreasing']]for k,r in probe['stats'].items()for z,v in r['comparisons'].items()])]
    lines+=['## 在线入口',
      '每组各使用一条真实时间顺序的合成轨迹。单线程 CPU，单帧更新加四案与约束筛选，预热 12 次后计时 100 次。首次标定 GPU 另计。未包含通信和外部控制器。跨实现差值为三个切点的 CPU 双精度物理参考与批量 CUDA 单精度参考驱动同一权重时最大负载角差。',
      table(['版本','初始 ms','中位 ms','P99 ms','超 20 ms','最大差 mrad'],[[k,v['calibration_ms'],v['clock']['median'],v['clock']['p99'],v['clock']['over20'],max(v['max_load_mrad'])]for k,v in live['checks'].items()])]
    (R/'tables.md').write_text('\n\n'.join(lines)+'\n')
    co.write(D/'state'/'reported.json',dict(source=co.sha(__file__),audit=co.sha(D/'state'/'audit.json'),summary=co.sha(R/'tables.md')))
    print('TABLES',len(lines),flush=True)
if __name__=='__main__':co.verify();report()
