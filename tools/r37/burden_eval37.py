"""Freeze interval predictions before any independently executed C15 outcomes are read."""
import sys
import numpy as np
import torch as t
from base37 import D,TOP,SEEDS,get,sha,write,load,save,sign,metrics,delta,pair,rms
import burden_fit37 as fit
from burden_fit37 import ROOT,VARIANTS,TEST,features
from comparison37 import summarize,contrast

MODELS=('analytic',*VARIANTS)
METHODS=('raw','envelope',*MODELS,'shaft','current')
PRIMARY=('tracking','qualified','failed','harm')
FIELDS=('current_A','shaft_Nm','ip','ir','tp','tr')
UNITS=('ip','ir','tp','tr','dense_ip','dense_ir','dense_tp','dense_tr')


def mixed(pred,base,which):
    values=pred.clone()
    use=(0,1,4,5)if which=='shaft'else (2,3,6,7)
    values[...,list(use)]=base[...,list(use)]
    return values


def prices(records,models):
    x=records['features']
    nominal=records['forecast'][...,1:]
    estimates={'raw':t.cat([nominal,nominal],-1),
               'envelope':t.cat([nominal,records['phase']],-1)}
    analytic=fit.differences(fit.totals(fit.raw(x)))
    estimates['analytic']=analytic
    for name,model in models.items():
        y=fit.differences(fit.totals(model(x)))
        estimates[name]=y if name not in ('shaft','current')else mixed(y,analytic,name)
    return estimates


def select(changes,predicted):
    allowed=(changes<=1.e-7).all(-1)&(predicted>.01)
    score=t.where(allowed,predicted,-t.inf)
    score[:,0]=0.
    return score.argmax(-1)


def path(seed,tag,score=False):
    return ROOT/('score'if score else'pred')/f'{seed}_{tag}.npz'


@t.inference_mode()
def forecast(seed):
    nets={name:fit.network(seed,name)for name in VARIANTS}
    nets.update(shaft=nets['paired'],current=nets['paired'])
    locked={}
    for tag in TEST:
        f=features.file(seed,tag)
        stamp=get(f.with_suffix('.json'))
        assert stamp['sha']==sha(f) and stamp['weights']==sha(features.fit.model_path('full',seed))
        b={k:t.tensor(x,device='cuda')for k,x in load(f).items()}
        ref={k[6:]:x for k,x in b.items()if k.startswith('pulse_')}
        value=ref['forecast'][...,0]
        costs=prices(ref,nets)
        output=dict(gain=value)
        for m in METHODS:
            output['choice_'+m]=select(costs[m],value)
            output['cost_'+m]=costs[m]
        held=b['held_features']
        for m in MODELS:
            output['held_'+m]=fit.raw(held)if m=='analytic'else nets[m](held)
        z={k:v.cpu().numpy()for k,v in output.items()}
        assert all(np.isfinite(v).all()for v in z.values())
        dest=path(seed,tag)
        save(dest,**z)
        locked[tag]=dict(data=sha(f),sha=sha(dest))
    write(ROOT/'pred'/f'{seed}.json',dict(files=locked,source=sign(__file__,fit.__file__),
            weights={m:sha(fit.model_path(seed,m))for m in VARIANTS}))


def performance(predicted,gold):
    # Per law motion evaluation is not repeated; the B4 motion path is the same for all effort methods.
    gap=abs(fit.totals(t.from_numpy(predicted.astype('d'))).numpy()[...,4:]-gold['held_dense'])
    err=predicted[...,:2]-gold['held_frames'][...,:2]
    raw=np.sqrt(np.mean(err**2,axis=2))
    return pair(np.concatenate((raw,gap),-1))


def score(seed):
    lock=get(ROOT/'pred'/f'{seed}.json')
    assert set(lock['files'])==set(TEST)
    checks={}
    for tag in TEST:
        z=path(seed,tag)
        assert sha(z)==lock['files'][tag]['sha']
        prediction=load(z)
        f=ROOT/'teacher'/f'{tag}.npz'
        assert sha(f)==get(f.with_suffix('.json'))['sha']
        y=load(f)
        target=features.data.public(tag)['ref'][:,:10]
        point=delta(metrics(y['dev'][...,4:7],target[:,None]))
        truth=np.concatenate([point[...,1:],y['dense']-y['dense'][:,:1]],-1)
        gain=point[...,0]
        actual_ok=(truth<=1.e-7).all(-1)
        i=np.arange(len(gain))
        oracle=np.where(actual_ok&(gain>.01),gain,0.).max(1)
        diff=lambda mask:mask.reshape(-1,2).any(1).astype('d')
        out={m+'_law':performance(prediction['held_'+m],y)for m in MODELS}
        for name in METHODS:
            picked=prediction['choice_'+name]
            cost=prediction['cost_'+name]
            ok=actual_ok[i,picked]
            benefit=gain[i,picked]
            edited=abs(y['dev'][i,picked,0,0]-y['dev'][:,0,0,0])>1.e-7
            good=(cost<=1.e-7).all(-1)
            assert good[i,picked].all()
            result=dict(tracking=pair(benefit),qualified=pair(benefit*ok),
                failed=diff(~ok),harm=diff(benefit<-1.e-7),
                edited=pair(edited.astype(float)),positive_clean=pair(((benefit>.01)&ok).astype(float)),
                unsafe_share=pair((~ok).astype(float)),ceiling=pair(oracle),
                false_ok=pair((good[:,1:]&~actual_ok[:,1:]).mean(1)),
                lost=pair((~good[:,1:]&actual_ok[:,1:]&(gain[:,1:]>.01)).mean(1)),
                effect_error=pair(abs(cost[:,1:].astype('d')-truth[:,1:]).mean(1)),
                burden=pair(truth[i,picked]))
            out.update({name+'_'+k:x for k,x in result.items()})
        assert all(len(v)==256 and np.isfinite(v).all()for v in out.values())
        dest=path(seed,tag,True)
        save(dest,**out)
        checks[tag]=dict(result=sha(dest),forecast=sha(z),teacher=sha(f))
    write(ROOT/'score'/f'{seed}.json',checks)


def report():
    laws=[];actions=[];tests=[];stats=[];tails=[]
    columns=(*PRIMARY,'edited','positive_clean','unsafe_share','ceiling','false_ok','lost')
    for tag in TEST:
        cases=[]
        for s in SEEDS:
            f=path(s,tag,True)
            assert sha(f)==get(ROOT/'score'/f'{s}.json')[tag]['result']
            cases.append(load(f))
        x={k:np.stack([c[k]for c in cases])for k in cases[0]}
        for m in MODELS:
            v=x[m+'_law']
            for k in range(2):
                laws.append(dict(root=tag,model=m,law=features.data.HELD[k].name,parents=256,
                                 **dict(zip(FIELDS,v[:,:,k].mean((0,1))))))
            if m!='paired':
                d=(v-x['paired_law']).mean((0,2))
                for j,field in enumerate(FIELDS):
                    tests.append(dict(root=tag,comparison=m,metric=field,family=96,**contrast(d[:,j],96)))
        for name in METHODS:
            z={k:x[name+'_'+k]for k in columns}
            actions.append(dict(root=tag,model=name,parents=256,**{k:v.mean()for k,v in z.items()},
               **dict(zip(UNITS,x[name+'_burden'].mean((0,1)))),
               **dict(zip(('error_'+k for k in UNITS),x[name+'_effect_error'].mean((0,1))))))
            for i,s in enumerate(SEEDS):
                stats.append(dict(root=tag,model=name,seed=s,parents=256,
                             **{k:v[i].mean()for k,v in z.items()}))
            for field in ('tracking','qualified'):
                tails.append(dict(root=tag,model=name,metric=field,**contrast(z[field].mean(0))))
            if name!='paired':
                for field in PRIMARY:
                    d=x['paired_'+field]-z[field]
                    if field in ('failed','harm'):d=-d
                    tests.append(dict(root=tag,comparison=name,metric=field,family=128,
                                   **contrast(d.mean(0),128)))
    assert sum(v['family']==96 for v in tests)==96
    assert sum(v['family']==128 for v in tests)==128
    summarize(ROOT/'report',dict(controllers=laws,first=actions,tests=tests,seeds=stats,tail=tails))


if __name__=='__main__':
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    if sys.argv[1]=='report':report()
    else:{'forecast':forecast,'score':score}[sys.argv[1]](int(sys.argv[2]))
