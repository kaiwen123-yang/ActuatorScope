"""Paired, explicitly secondary checks of the B consistency and C interaction terms."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t
from p1r_score import co,D,read,TEST,cases
from p1r_report import table
def run():
    co.verify()
    root=read(D/'reports'/'main.json')['roots']
    lines=[];test={};total=0
    for tag in TEST:
        f=D/'pred'/('paired_'+tag+'.npz')
        assert co.sha(f)==root[tag]['sha']
        with np.load(f)as a:
            for case,k,idx in cases(tag):
                if tag=='exact':continue
                for other in ('fixed','test_only','train_only'):
                    x=a[other+'_'+case]-a['joint_'+case]
                    test[(tag,case,other)]=x
            test[(tag,'C','nopair')]=a['nopair_interaction'][:,2]-a['joint_interaction'][:,2]
    count=len(test);assert count==35
    for (tag,case,other),x in test.items():
        assert x.shape==(1024,)
        lower=x.mean()+t.ppf(.025/count,1023)*x.std(ddof=1)/32.
        lines.append([tag,case,other,x.mean(),lower,int((x<-1.e-6).sum())])
        total+=int(lower>0)
    description=['# 训练与推理条件，以及 C 交互训练的追加配对诊断',
      '在主比较之外，用原先存下的同父误差重算。正增益代表对照减联合模型。前 27 项为 9 个主条件分别对比两端固定、只在推理更新、只在训练更新。每个根再看末拍差中差监督对比，共 35 个单侧同时下界，按 0.025/35 校正。每根独立父为 1,024 个，单位 mrad。C 行只比较动作差之差的预报误差，并不等同于实际动作选择改善。',
       table(['根','条件','对照','增益','下界','退步父'],lines)]
    f=D/'reports'/'consistency.md'
    f.write_text('\n\n'.join(description)+'\n')
    co.write(D/'state'/'consistency.json',dict(n=count,positive=total,code=co.sha(__file__),sha=co.sha(f)))
    print('PASS',total,count)
if __name__=='__main__':run()
