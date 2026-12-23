"""First P1S readout. Produce the same figures and method tables from the primary signed forecasts."""
import json,sys,fcntl,subprocess as sp,time
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
import p1s_first as first
from p1s_first import s,a,co,R,D,read,tr,TEST
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10.4,'svg.hashsalt':'p1s-primary','svg.fonttype':'none',
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b8c3cc','axes.labelcolor':'#294654',
        'xtick.color':'#374f5c','ytick.color':'#374f5c','axes.titlecolor':'#1d3647','axes.titlesize':12,
        'axes.titleweight':'bold','legend.frameon':False,'legend.fontsize':9.4})
ABC='#026c66';CONTROL='#c45b2b';INK='#183746';GRAY='#627782';BLUE='#476cb2'
GROUPS=(('normal','Ordinary'),('heavy','Heavy'),('far','Extrapolation'),('up','Load increase'),
 ('down','Load decrease'),('friction','Friction'),('spring','Transmission'),('joint','Joint change'),
 ('rest24','480 ms'),('rest60','1,200 ms'),('rest92','1,840 ms'),('sticky','Slow release'),('exact','Matched law'))
def rows():
    for name,label in GROUPS:
        for case,field,idx in s.cases(name):
            yield name,label,case,field,idx,name+'_'+case
def save(fig,name):
    f=R/(name+'.svg')
    fig.savefig(f,metadata={'Date':None})
    f.write_text('\n'.join(l.rstrip()for l in f.read_text().splitlines())+'\n')
    fig.savefig(D/'tmp'/(name+'.png'),dpi=106)
    plt.close(fig)
def figure(stats,primary):
    fig=plt.figure(figsize=(13.7,8.7))
    gs=fig.add_gridspec(2,2,left=.166,right=.973,bottom=.13,top=.826,hspace=.49,wspace=.285,width_ratios=(1.0,1.08))
    ax,top,low=(fig.add_subplot(g)for g in (gs[:,0],gs[0,1],gs[1,1]))
    fig.text(.04,.942,'Which mechanisms benefit from a structured state?',fontsize=20.5,weight='bold',color=INK)
    fig.text(.04,.897,'P1S   /   same 50 Hz history and candidate commands   /   200 ms forecast   /   1,024 paired parent devices per group',
           color=GRAY,fontsize=11)
    col=stats['motion'];tests=primary['results']['motion']
    names=[];vals=[];lower=[]
    for k,label,case,field,idx,key in rows():
        if k=='exact':continue
        suffix={'early':' · early','late':' · late','preload':' · preload','final':''}[case]
        names.append(label+suffix)
        d=tests[key+'_gru']
        vals.append(d['gain']);lower.append(d['lower'])
    y=np.arange(len(names));x=np.asarray(vals);l=np.asarray(lower)
    for point,value,ll in zip(y,x,l):
        color=ABC if ll>0 else (CONTROL if value<0 else GRAY)
        ax.plot([ll,value],[point]*2,color=color,linewidth=2)
        ax.scatter([value],[point],s=43,color=color,zorder=3)
        ax.plot(ll,point,marker='|',color=color,markersize=8)
    ax.axvline(0,color='#718998',lw=1,linestyle='--')
    ax.set_yticks(y,names,fontsize=10)
    ax.set_ylim(len(names)-.4,-.6)
    ax.xaxis.grid(True,color='#e5ecef',zorder=0)
    ax.set_title('1    Error reduction relative to GRU',loc='left',pad=14)
    ax.set_xlabel('GRU error minus ABC error (mrad)',labelpad=10)
    for h in (2.5,12.5):ax.axhline(h,color='#cdd7dc',linewidth=1)
    ab=stats['evidence']['abc']['paired']
    for tag,legend,color in (('up','Load up',ABC),('down','Load down',BLUE),('friction','Friction only',CONTROL),
                  ('spring','Transmission only','#72607e')):
        times=[0,1,2,4,8,16,32,48]
        v=[ab[tag][str(t)]['active'][0]*100 for t in times]
        top.plot(times,v,color=color,marker='o',markersize=4,label=legend,lw=1.9)
    top.set(xlabel='Reports available after switch',ylabel='Load score > 0.5 (%)',ylim=(-3,104),xticks=[0,4,8,16,24,32,40,48])
    top.set_title('2    Response to changes in the simulator',loc='left',pad=12)
    top.yaxis.grid(True,color='#e5ecef')
    top.legend(ncol=2,fontsize=8.8,loc='upper center',bbox_to_anchor=(.58,.78),facecolor='white',frameon=True,edgecolor='none',framealpha=.92)
    tags=['rest24','rest60','rest92','sticky']
    for j,(m,c,label)in enumerate((('abc',ABC,'ABC'),('gru',CONTROL,'GRU'),('fixed',BLUE,'Fixed physics'),('zero','#a7afb4','No effect'))):
        y=[col[k+'_preload'][m]['mean']for k in tags]
        low.bar(np.arange(4)+(j-1.5)*.188,y,.18,label=label,color=c)
    low.set_title('3    Does preload history help after rest?',loc='left',pad=12)
    low.set_xticks(np.arange(4),['480 ms','1,200 ms','1,840 ms','Slow release'])
    low.set_ylabel('Interaction error (mrad)');low.set_ylim(0.,low.get_ylim()[1]*1.26)
    low.legend(ncol=2,loc='upper center',fontsize=9)
    fig.text(.04,.044,'1   Dots show paired means. The left tick is the multiplicity-adjusted one-sided lower bound. Teal indicates a positive lower bound.',color=GRAY)
    fig.text(.04,.018,'2   The score is a model diagnostic, not physical truth.     3   The no-effect baseline always predicts exactly zero difference between the preloads.',color=GRAY)
    save(fig,'structured')
def table(stats,pr):
    results=pr['results'];tests=results['motion']
    fmt=lambda v:f'{v:.4f}'
    lines=['# P1S 前六份主权重的冻结对照','','**AS-R36P1S8 · 2026-12-23 · 同一批三种子，非另一组独立验证。** [方案](p1s_plan.md) · [结构](p1s_train.md) · [评分](p1s_eval.md) · [72 和 52 项原数](p1s_early.json) · [机理、时序和动作](p1s_first_tables.json)','',
      '![各工况增益、换载反应与静置预载](p1s_structured.svg)','',
      '所有结果是 50 Hz 合成开发。主比较只用原始四案。每根 1,024 个独立父，先在父内平均三个优化种子。对照减 ABC 为正表示改善。下表误差单位均为 mrad。普通工况比较作用差，变化组用变化臂，静置组用正反预载的作用差之差。早、晚分别对应第 112、160 拍后。下界按单侧 0.025/72 校正。匹配物理族单独检查 5% 退步限额。','',
      '|根与切点|固定|最支持|动态均值|GRU|ABC|相对 GRU 增益下界|ABC 最差 5% 均值|',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for tag,label,case,field,idx,key in rows():
        row=stats['motion'][key]
        gt=tests.get(key+'_gru',{}).get('lower')
        names=['fixed','map','soft','gru','abc']
        lines.append('|'+key+'|'+'|'.join(fmt(row[m]['mean'])for m in names)+'|'+('另判'if gt is None else fmt(gt))+'|'+fmt(row['abc']['tail'])+'|')
    lines+=['','静置组还要求优于零效应，早期反例与更晚新批分开。','',
         '|根|无效应误差|ABC 相对无效应增益下界|','|---|---:|---:|']
    for k in s.REST:
        lines.append('|'+k+'|'+fmt(stats['motion'][k+'_preload']['zero']['mean'])+'|'+fmt(tests[k+'_preload_zero']['lower'])+'|')
    lines+=['','## A 的方向诊断','',
        '只看升降载与只变摩擦或传动的变化臂，负载改变和未改变各 2,048 个父，方向分数以 0.5 作诊断切点。其余三方向组合和同父不变臂见原始表。分类能力不能代替实际运动改善。','',
        '|方法|晚切点换载区分度 AUC|召回率|误报率|原始 Brier|','|---|---:|---:|---:|---:|']
    for method in ('abc','gru'):
        v=stats['evidence'][method]['bytime']['load_vs_other']
        lines.append('|'+method+'|'+'|'.join(fmt(v[k])for k in ('auc','recall','false_positive','raw_brier'))+'|')
    lines+=['','## C 的独立单例门槛','',
        '用 410002 校准，再在 410003 同分布 4,096 对检查。越界父指该父任一已换案臂超出采样负担。跟踪改善按所有父的全部历史平均。只检验最后十拍。','',
        '|方法|种子|换案率|越界父 / 有换案父|单侧上界|平均增益 mrad|下界 mrad|通过|','|---|---:|---:|---:|---:|---:|---:|---|']
    for method in ('abc','gru'):
        for seed,v in zip(tr.SEEDS,stats['decision']['check'][method]['independent']):
            line=f"|{method}|{seed}|{v['change']:.2%}|{v['bad_parents']}/{v['changed_parents']}|{v['upper']:.2%}|{v['gain']:.4f}|{v['lower']:.4f}|"
            lines.append(line+('是'if v['pass_check']else'否')+'|')
    lines+=['','## 相同换案预算下的动作后果','',
       '以下 10% 排序用来比较同组的分数，不能直接用作单例门槛。负担越界比例按换案中的次数计算，收益按全部历史的十拍负载角 RMS 改善计，单位 mrad。先把每种子的收益和次数变为组平均，再计算相应比例。','',
       '|根|ABC 学习收益|ABC 波形收益|GRU 学习收益|ABC 学习越界|ABC 波形越界|GRU 学习越界|','|---|---:|---:|---:|---:|---:|---:|']
    for k in TEST:
        a=stats['decision'][k]
        r=[a[m]['selected'][v]for m,v in (('abc','learn10'),('abc','wave10'),('gru','learn10'))]
        lines.append('|'+k+'|'+'|'.join(fmt(v['gain'])for v in r)+'|'+'|'.join(f"{v['risk_if_changed']:.2%}"for v in r)+'|')
    lines+=['','换案门槛检查的是模拟采样负担，不涵盖帧间峰值或硬件安全。[帧间反例](p1u_diagnosis.md)与[等时探测](p1s_acquisition.md)使用不同口径。普通网络与专用结构在初始标定、历史和监督一致，完整核验还包括后续消融和独立回放。']
    (R/'tables.md').write_text('\n'.join(lines)+'\n')
def main():
    co.verify()
    stats=read(R/'first_tables.json');primary=read(R/'early.json')
    assert stats['source']==co.sha(R/'early.json')and s.comparisons()==primary['results']
    figure(stats,primary);table(stats,primary)
    print('READY',primary['results']['motion_positive'],primary['results']['risk_positive'],flush=True)
if __name__=='__main__':main()
