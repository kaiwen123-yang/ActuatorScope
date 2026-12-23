"""Aggregate-only P1P reporting. No calls to the optimizer. No root used to select a model."""
from pathlib import Path
import os,json
import numpy as np
import p1p_score as s
from p1p_score import D,d,q,tr,co,read
from p1p_verify import values
R=D/'reports'
def table(h,body):
    def cell(x):return f'{x:.4f}'if isinstance(x,(float,np.floating))else str(x)
    return '\n'.join('|'+'|'.join(map(cell,row))+'|' for row in [h,['---',*['---:']*(len(h)-1)],*body])
def geometry():
    out={}
    for tag in (*s.PRIMARY,'normal','exact','coupled'):
        y=values(d.read(tag,['truth'])['truth'])
        nom=values(s.physics(tag)[0]['best'])
        r=y-nom
        out[tag]={}
        for mode in (*q.PRIMARY,'legacy','nohold','norest','unbounded','free'):
            delta=[]
            for spec in q.jobs():
                if s.group(spec)!=mode:continue
                with np.load(s.archive(spec))as a:delta.append(values(a[tag])-nom)
            delta=np.stack(delta)
            base=float(np.mean(r*r));force=float(np.mean(delta*delta))
            saving=2*float(np.mean(delta*r));loss=float(np.mean((delta-r)**2))
            np.testing.assert_allclose(loss,base+force-saving)
            projection=(delta*r).mean((0,2))
            assert len(projection)==len(y)
            with np.load(D/'scores'/(tag+'.npz'))as z:
                np.testing.assert_allclose(np.sqrt(np.mean((delta-r)**2,2)).mean(0),z[mode+'_primary'],atol=1.e-7)
            out[tag][mode]=dict(base=base,change=force,twice=saving,final=loss,
               cosine=saving/(2*np.sqrt(base*force)+1.e-15),adverse=int((projection<=0).sum()))
    return out
def report():
    audit=read(D/'state'/'audit.json')
    assert audit['root_models']==280 and audit['models']==28
    for k,v in audit['evidence'].items():assert co.sha(R/(k+'.json'))==v
    model=read(R/'runs.json')['models']
    main=read(R/'main.json')
    stream=read(R/'stream.json')
    r=main['roots'];order=(*s.PRIMARY,*s.PAIRS,'exact','normal','coupled')
    methods=('best','soft','port','gru','attention','legacy','nohold','norest','unbounded','unpaired','free','point')
    geometry_rows=geometry()
    co.write(R/'geometry.json',dict(code=co.sha(__file__),rows=geometry_rows))
    lines=['# P1P 逐组成绩与配对下界',
       '[训练登记](p1p_train.md) · [统计方案](p1p_plan.md) · [主表 JSON](p1p_main.json) · [逐轮指标](p1p_runs.json) · [连续换载](p1p_stream.json) · [逐项核验](p1p_audit.json)',
       '离线仿真开发。主组是约 300 万参数、三种子、24 轮的末步模型。单个对象先合并三个换案的十个时点，再对种子和独立对象取平均。idle 根的四种前史在父内平均。幅度和误差除注明外均为 mrad。所有表保留失利。',
       '## 负载角作用差',
       table(['方法',*order],[[k,*[r[tag]['metrics'][k]['primary']for tag in order]]for k in methods]),
       'best、soft 分别为最小历史残差和软加权物理。port 为新 B。legacy 用上一版结构在此次新数据和监督上重新训练。nohold 去留出创新，norest 去静置额外释放，unbounded 去历史限幅，unpaired 去配对损失，free 放开两侧传动约束，point 为逐点前馈。各消融仅用 4711。']
    pairs=[]
    for tag in order:
        for mode,item in r[tag]['comparison'].items():
            pairs.append([tag,mode,item['n'],item['gain'],item['lower'],item['worse'],item['worst_loss']])
    lines+=['## 21 项主判',
        f"正下界 {main['passed']}/21。正确动力学族的 5% 保护判据"+('通过。'if main['protected']else '未通过。')+
        '增益为对照减 port，正数支持新 B。单侧族错误率 0.025。退步和最大退步按对象统计。idle 的主判使用长静置预压效应误差，zero 表示直接预测预载作用为零。',
        table(['根','对照','父','增益','校正下界','退步父','最大退步'],pairs),'## 静置后还有多少预载影响',
        '同一个对象改变预压方向，比较动作作用差的变化，短长之差再改变静置时长。zero 一行等于真实变化幅度。']
    for tag in s.PAIRS:
        header=[tag,'短误差','长误差','短长差误差','短预测幅度','长预测幅度']
        a=r[tag]['metrics'];fields=('short','long','contrast')
        lines.append(table(header,[['zero',*[a['port'][f]['target']for f in fields],0,0],
          *[[k,*[a[k][f]['error']for f in fields],a[k]['short']['estimate'],a[k]['long']['estimate']]for k in methods]]))
    lines+=['## 分解修正方向',
        '这里将负载角作用差在 30 个坐标、独立父和种子上取均方。物理误差加修正幅度再减两倍投影等于最终误差，单位 mrad²。反向数按父内平均内积非正统计。与先开方再平均的主指标分开。',
        table(['工况','方法','原物理','修正幅度','两倍投影','最终','余弦','反向数'],
          [[tag,k,*[a[k][v]for v in ('base','change','twice','final','cosine','adverse')]]
             for tag,a in geometry_rows.items()for k in ('port','gru','unbounded')])]
    for field,title in [('tail5','最差 5% 的平均作用差误差'),('q_mrad','绝对负载角 RMS'),('current_A','电流 RMS，A'),
        ('shaft_Nm','传动轴矩 RMS，N·m'),('changed_best','预测最优方案和实际最优不同的比例'),('ranking_regret_mrad','因错选增加的负载角 RMS')]:
        lines+=['## '+title,table(['方法',*order],[[k,*[r[tag]['metrics'][k][field]for tag in order]]for k in methods[:6]])]
    lines+=['## 固定预算对照和规模',
        'rich、half、ordinary 分别为增强全量、增强半量和原分布。更新与训练时间分别报告，秒数取训练进程末轮记录并包含验证，不含物理标定。比较单种子曲线时不能声称三种子稳定优胜。',
        table(['规格','参数','更新','训练秒','验证','混合一','混合二','外推','升载','降载','正确族'],
              [[k,v['params'],v['steps'],round(v['curve'][-1]['seconds'],1),v['curve'][-1]['valid'][1],
                    *[v['summary'][tag]['primary']for tag in (*s.PRIMARY,'exact')]]for k,v in model.items()]),
        '## 连续换载',
        '128 条 288 拍历史，各 31 个切点。先按每条轨迹内同一时段平均，各轨迹再等权。fixed 使用初始机理，adaptive 在同一校准后只更新有效惯量选择。全程不向预测器提供切换帧。',
        table(['方法','换载前','新报文 1–8 拍','9–40 拍','40 拍后','第 288 拍'],
          [[k,*[z[x]['average']for x in ('before','early','settling','late','last')]]for k,z in stream['results'].items()])]
    latency=stream['latency']
    lines+=[f"单例 CPU 单线程，预热 16 次后 {latency['n']} 次，含 11 个惯量候选、一次报文处理及四案预测。中位 {latency['total']['median']:.3f} ms，P99 {latency['total']['p99']:.3f} ms，超 20 ms 共 {latency['over20']} 次。初始化 CUDA 拟合单列，不含通信。"]
    (R/'tables.md').write_text('\n\n'.join(lines)+'\n')
    co.write(D/'state'/'reported.json',dict(source=co.sha(__file__),audit=co.sha(D/'state'/'audit.json'),
       table=co.sha(R/'tables.md'),geometry=co.sha(R/'geometry.json')))
    print('Report verified',audit['models'],main['passed'])
if __name__=='__main__':co.verify();report()
