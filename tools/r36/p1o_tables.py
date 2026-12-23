"""Export aggregate-only P1JO result tables. Never copy weights or trajectories."""
from pathlib import Path
import json,os,sys
import numpy as np
import common as co
D=co.RUN/'p1jo'
R=D/'reports'
def read(f):return json.loads(f.read_text())
def fmt(x):return f'{x:.4f}'
def table(head,rows):
    return '\n'.join(['|'+'|'.join(head)+'|','|'+'|'.join(['---']+['---:']*(len(head)-1))+'|']+
       ['|'+'|'.join(str(v)for v in row)+'|'for row in rows])
def export():
    audit=read(D/'state'/'audit.json')
    for k,v in audit['artifacts'].items():assert co.sha(R/(k+'.json'))==v
    runs=read(R/'capacity.json')['trained']
    primary=read(R/'primary.json')
    clock=read(R/'clock.json')
    assert clock['code'][2]==co.sha(D/'state'/'scored.json')
    roots=primary['roots']
    joint=['m7','joint2']
    rows=[]
    names={'best':'十选一物理','soft':'物理软权重','joint':'联合更新','gru':'同参考 GRU','attention':'普通 Transformer',
          'point':'逐点前馈','ssm':'神经状态空间','residual':'前馈物理残差','nomemory':'去时序记忆','untied':'去相反传动约束',
          'cold':'直接联合','rawgru':'原始 GRU','rawattn':'原始 Transformer'}
    def values(k,metric='primary'):
        return [fmt(roots[tag]['metrics'][k][metric])for tag in joint]
    for k,v in names.items():
        rows.append([v,*values(k),*values(k,'tail5'),*values(k,'changed_best')])
    parts=['# P1O　逐组数值和规模扫描','**AS-R36P1OR · D57 离线合成开发。** [解释与反例](p1o_review.md) · [主判](p1jo_plan.md) · [全量汇总](p1o_primary.json) · [规模](p1o_capacity.json) · [时钟](p1o_clock.json) · [签收](p1o_audit.json)',
        '## 两个联合偏移根，分别为 395107 和 395109',
        '各根 1,024 个对象。主误差与最差 5% 对象的平均误差均为 mrad。错选率按各案负载角绝对轨迹 RMS 最小的方案判断，在同一对象内平均种子。这个指标没有实际执行动作。',
        table(['方法','主一','主二','尾一','尾二','错选一','错选二'],rows)]
    pairs=[]
    for k in ('best','soft','gru','attention','point','ssm','residual','nomemory','untied'):
        vals=[]
        for tag in joint:
            r=roots[tag]['pairs'][k]
            vals.extend([fmt(r['gain']),fmt(r['lower']),r['worse']])
        pairs.append([names[k],*vals])
    parts+=['## 18 项同父比较','增益为对手减联合模型，正数支持联合模型。下界按单侧族错误率 0.025 对 18 项校正。退步为联合模型误差多于对手超过 1e−6 mrad 的独立对象数。',
           table(['对照','增益一','下界一','退步一','增益二','下界二','退步二'],pairs)]
    def arr(tag,metric,ordered):return [fmt(roots[tag]['metrics'][k][metric])for k in ordered]
    methods=('best','joint','gru','attention','cold','rawgru')
    parts+=['## 分机理开发根',
       table(['负载角作用差，mrad',*[names[k]for k in methods]],[[tag,*arr(tag,'primary',methods)]for tag in [*(f'm{i}'for i in range(1,9)),'joint2']])]
    for metric,label in [('shaft_Nm','轴矩 RMS，N·m'),('current_A','电流 RMS，A'),('q_mrad','负载绝对 RMS，mrad'),('ranking_regret_mrad','动作选错的附加 RMS，mrad')]:
        parts+=[table([label,*[names[k]for k in methods]],[[tag,*arr(tag,metric,methods)]for tag in ('m7','joint2','m8')])]
    parts+=['## 固定种子 4611，3,072 步，批量 256',
        '每档都用最后权重并分别在两个根计分。时间为共享卡实测训练段，含验证和部分检查点开销，不含先验拟合，不能当成单独速度基准。']
    for k in ('joint','gru','attention'):
        a=[]
        for lev,b in [(l,16)for l in range(6)]+[(2,b)for b in (1,4,64)]+[(3,64)]:
            q=runs[f'{k}_{lev}_{b}_3072_4611']
            a.append([q['params'],q['n'],fmt(q['validation']['angle']),*[fmt(q['effects'][tag])for tag in joint],
                      fmt(q['effects']['m8']),round(q['seconds'],2)])
        parts+=['### '+names[k],table(['参数','对象','验证','偏移一','偏移二','正确族 M8','秒'],a)]
    parts+=['## 仿真时钟条件计算',
        '只在已知真实生成参数及组内先验的诊断中枚举相同总延迟的所有合法分配，逐个验证过去及四个计划的可见通道完全相同。M6 有中途切换，不套用这个假设。三角下界来自反向分位数配对。占比为时钟条件方差除以模型在该分布下的均方误差。不可把百分比直接用于平均 RMS，也不能外推至 AK60-6 实物。',
        table(['根','相容分配数','下界 mrad','联合积分 RMS','联合时钟占比','GRU 时钟占比'],
             [[k,a['profiles'],fmt(a['triangle']),fmt(a['methods']['joint']['integrated_rms']),
               *[f"{100*a['methods'][i]['clock_fraction']:.2f}%"for i in ('joint','gru')]]for k,a in clock['table'].items()])]
    (R/'tables.md').write_text('\n\n'.join(parts)+'\n')
    print('verified aggregate tables',len(runs),len(parts))
if __name__=='__main__':co.verify();export()
