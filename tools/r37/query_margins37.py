"""Severity and cause of the full B4 first-action violations, after forecasts are fixed."""
import numpy as np
from base37 import TOP,get,sha,load,metrics,delta,pair,SEEDS
from query_eval37 import Q,TEST
from query_analysis37 import choose,verified
from table37 import csvfile


def run():
    rows=[];bounds=[]
    for group,tags in [('ordinary',TEST[:8]),('heavy',TEST[8:])]:
        raw=[];ablation=[]
        for tag in tags:
            p=Q/'teachers'/f'{tag}.npz'
            e=Q/'estimate'/p.name
            assert verified(p) and verified(e)
            y=load(p,'dev','dense')
            ref=load(e,'ref')['ref'].astype('d')
            true=delta(metrics(y['dev'][...,4:7].astype('d'),ref[:,None,:10]))
            dense=y['dense']-y['dense'][:,:1]
            z=np.concatenate((true[...,1:],dense),-1)
            gain=true[...,0]
            i=np.arange(len(gain))
            for seed in SEEDS:
                f=Q/'pred'/f'full_{seed}_{tag}.npz'
                mark=get(f.with_suffix('.json'))
                assert sha(f)==mark['prediction'] and mark['input']==sha(e)
                v=load(f,'action','price')
                pred=delta(v['price'])
                selected=v['action']
                raw.append(np.column_stack((z[i,selected],gain[i,selected])))
                a=(true[...,1:]<=1.e-7)
                b=(dense<=1.e-7)
                alg=(pred[...,1:]<=1.e-7)
                masks=dict(estimated=alg.all(-1),actual_sample=a.all(-1),actual_dense=b.all(-1),
                           replace_current=((a&b)[...,:2].all(-1)&alg[...,2:].all(-1)),
                           replace_shaft=(alg[...,:2].all(-1)&(a&b)[...,2:].all(-1)),
                           both=(a&b).all(-1))
                items={}
                for key,valid in masks.items():
                    choice=choose(pred[...,0],valid)
                    if key=='estimated':np.testing.assert_array_equal(choice,selected)
                    ok=(a&b)[i,choice].all(-1)
                    g=gain[i,choice]
                    items[key]=np.stack([pair(g),pair(g*ok),pair((~ok).astype(float))],-1)
                ablation.append(items)
        d=np.concatenate(raw)
        for eps in (1.e-7,.001,.01,.03,.05):
            v=d[:,:8]>eps
            issue=v.any(1)
            peak=v[:,[0,2,4,6]].any(1)
            rms=v[:,[1,3,5,7]].any(1)
            current=v[:,[0,1,4,5]].any(1)
            shaft=v[:,[2,3,6,7]].any(1)
            sample=v[:,:4].any(1);fine=v[:,4:].any(1)
            row=dict(group=group,parents=2048,seeds=3,epsilon=eps,any_arm=issue.mean(),
                     any_parent=issue.reshape(-1,2).any(1).mean(),sample_only=(sample&~fine).mean(),
                     dense_only=(fine&~sample).mean(),both=(fine&sample).mean(),
                     current_only=(current&~shaft).mean(),shaft_only=(shaft&~current).mean(),
                     both_signals=(shaft&current).mean(),peak_only=(peak&~rms).mean(),
                     rms_only=(~peak&rms).mean(),both_measures=(peak&rms).mean(),
                     gain_on_violating=np.mean(d[:,-1]*issue),gain_elsewhere=np.mean(d[:,-1]*(~issue)))
            for k,item in enumerate(('ip','ir','tp','tr','dense_ip','dense_ir','dense_tp','dense_tr')):
                row[item]=(d[:,k]>eps).mean()
            rows.append(row)
        for label in ablation[0]:
            m=np.concatenate([q[label]for q in ablation]).mean(0)
            bounds.append(dict(group=group,mask=label,parents=2048,seeds=3,
                          tracking=m[0],qualified=m[1],any_arm=m[2]))
    for label,data in [('margins',rows),('diagnosis',bounds)]:
        f=TOP/'experiments/r37'/('query_'+label+'.csv')
        csvfile(f,data)
        f.write_text(f.read_text())


if __name__=='__main__':
    run()
