"""Frozen weak-pulse fork audit: hold the choice of probe and C rules fixed, change the response model."""
import json,fcntl
from pathlib import Path
import torch as t,numpy as np
from scipy.stats import t as student
import p1r_weak as w
from p1r_score import co,D,d,A,C,q,tr,read
from p1r_report import table
from p1r_probe import convert,suffix
MODES=('physical','joint','gru','nopair')
@t.inference_mode()
def choose(net,a,signal,schedule):
    state=None
    if net is not None:
        state=net.scan(net.initial(convert(a['context'])),convert(a['x']),convert(a['obs']))[0]
        state=w.v.extend_state(state)
    duplicate=lambda x:x.repeat(2,axis=0)
    js=duplicate(a['js'])
    picks={}
    for source,idx in schedule.items():
        j=idx[::2];np.testing.assert_array_equal(j,idx[1::2])
        world=duplicate(C.pick(a['bank'],j))
        events=world[:,0,:16]
        u=duplicate(C.pick(a['pulses'],j))
        measured=C.pick(signal,idx)
        costs=A.evidence(measured,events,duplicate(a['init']))
        x,o,weights=A.log_tape(u,measured,events,js,costs)
        f=A.features(duplicate(a['plans']),world[:,:,16:],weights[:,-1,None,None],js)
        pred=suffix(net,state,(x,o,f),True)
        picks[source]=w.v.optimize(pred,duplicate(a['goal']),True)
    return picks
def main():
    tr.setup(4811);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    raw=read(D/'reports'/'weak.json')
    out={};files={}
    for tag in w.wd.ROOTS:
        data=w.wd.get(tag);target=data.pop('truth');signal=data.pop('packets')
        f=D/'pred'/('weak_'+tag+'.npz')
        assert co.sha(f)==raw['roots'][tag]['record']
        with np.load(f)as a:prior={k:a[k]for k in a.files}
        records={};metrics={};tests={}
        for seed in tr.SEEDS:
            def prefix(name):return name+'_'+str(None if name=='physical'else seed)+'_net_'
            fixed={k:prior[prefix(k)+'pulse']for k in ('joint','physical','gru')}
            for method in MODES:
                model=None if method=='physical'else tr.load(q.spec(method,seed=seed))
                chunks=[]
                for j in range(0,512,64):
                    chunks.append(choose(model,{k:y[j:j+64]for k,y in data.items()},signal[2*j:2*(j+64)],
                                         {k:v[2*j:2*(j+64)]for k,v in fixed.items()}))
                for source,idx in fixed.items():
                    command=np.concatenate([r[source]for r in chunks])
                    if source==method:np.testing.assert_array_equal(command,prior[prefix(method)+'pick'])
                    records[source+'_'+method+'_'+str(seed)]=command
                    cost=w.v.metric(C.pick(target,idx),command,data['goal'].repeat(2))
                    row=metrics.setdefault(source,{}).setdefault(method,{k:[]for k in cost})
                    for key,val in cost.items():row[key].append(C.paired(val))
        summary={}
        for source,row in metrics.items():
            values={name:{key:np.mean(arr,0)for key,arr in item.items()}for name,item in row.items()}
            summary[source]={name:{key:v.mean(0).tolist()for key,v in a.items()}for name,a in values.items()}
            tests[source]={}
            for name in ('physical','gru','nopair'):
                diff=values[name]['full']-values['joint']['full']
                delta=values['joint']['burden']-values[name]['burden']
                assert diff.shape==(512,)and delta.shape==(512,8)
                lower=diff.mean()+student.ppf(.025/18,511)*diff.std(ddof=1)/np.sqrt(512)
                tests[source][name]=dict(gain=diff.mean(),lower=lower,worse=int((diff<-1e-6).sum()),
                  effort=delta.mean(0).tolist(),nonincrease=bool((delta.mean(0)<=0).all()))
        dst=D/'pred'/('cross_'+tag+'.npz')
        co.save(dst,**records);files[tag]=co.sha(dst)
        out[tag]=dict(rows=summary,comparisons=tests)
        print(tag,{k:[round(a[m]['full'],5)for m in MODES]for k,a in summary.items()},flush=True)
    report=D/'reports'/'cross.json'
    co.write(report,dict(code=co.sha(__file__),source=w.source(),scope='post hoc same first probe, same terminal budget, synthetic',archives=files,roots=out))
    text=['# 固定 A 的具体探测以后，单独替换 B','[弱探测来源](p1r_weak.md) · [结果与负担](p1r_cross.json)',
      '在已经看到主动选择效果后追加。每一行都在同一父、同一种子和同一个前置动作下，使用完全相同的已到报文、四个候选和 C 的约束。每个学习器按自己的模拟状态选择末段动作。对角线与原记录逐个核对。每根 512 个独立父，端到端的 26 拍 RMS 单位 mrad，越小越好。',
      table(['组','A 所用模型','纯物理 B','联合 B','GRU','去交互 B'],[[tag,src,*[v[k]['full']for k in MODES]]for tag,r in out.items()for src,v in r['rows'].items()]),
      '后验诊断的 18 项单侧校正下界，正数支持联合 B。负担是相对所列对手的八项样本均值变化。此处固定探测，不能理解为各方法独立闭环。',
      table(['组','A 所用模型','对手','增益','下界','退步父','八项均值不升'],[[tag,src,k,v['gain'],v['lower'],v['worse'],v['nonincrease']]
        for tag,r in out.items()for src,row in r['comparisons'].items()for k,v in row.items()])]
    dest=D/'reports'/'cross.md';dest.write_text('\n\n'.join(text)+'\n')
    co.write(D/'state'/'cross.json',dict(sha=co.sha(report),summary=co.sha(dest)))
if __name__=='__main__':
    co.verify()
    with (D/'state'/'cross.lock').open('a')as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
