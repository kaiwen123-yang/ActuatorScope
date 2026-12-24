"""Closed control value of refreshing physics on incomplete sensor blocks."""
from types import SimpleNamespace
import sys
import numpy as np
import torch as t

from base37 import load,save,sha,sign,get,write,pair,SEEDS,digest_arrays
import readout37 as q
import mpc37 as c
from comparison37 import contrast,summarize

ROOT=q.ROOT
MODELS={'cloud':[0],'equal':[5011,5012,5013],'port':SEEDS,'gru37':SEEDS}
MODES=['normal','flush','predictive']


@t.inference_mode()
def select(name,net,features):
    bank=c.fb.tensor_bank(features)
    initial=c.fb.history(net,bank)
    obsolete=q.cad.advance(name,net,initial,bank,True)
    refreshed=q.cad.update(net,obsolete,bank)
    state=SimpleNamespace(name=name,model=net,packet=bank['packet'],delay=bank['delay'])
    target=bank['ref']
    n,h=target.shape
    base,raw,_,_=c.base_action(state,target)
    t.testing.assert_close(base,bank['first'][:,0],atol=1.e-6,rtol=1e-6)
    biases=target.new_zeros(n,len(q.RATIOS),h)
    biases[:,:,0]=bank['first']-raw[:,None]
    # Equal controller query count for prior and refreshed estimates. The alternative
    # at a fixed query does not receive the other policy's outcomes.
    def solve(prefix,which):
        state.state=which
        state.xs,state.ms=bank[prefix+'_xs'],bank[prefix+'_ms']
        path,w=c.Observer.preview(state,target,biases)
        t.testing.assert_close(path[:,:,:,0,0],bank['first'][:,:,None].expand(-1,-1,path.shape[2]),
                               atol=1.e-6,rtol=1.e-6)
        values,_=c.candidate_scores(path,w,target)
        chosen,_=c.choose(values)
        return chosen.cpu().numpy(),values.cpu().numpy()
    new=solve('new',refreshed)
    if features['complete'][0]:
        old=new
    else:
        old=solve('old',obsolete)
    gate=features['gate']
    chosen=np.stack([old[0],new[0],np.where(gate,new[0],old[0])],-1)
    value=np.stack([old[1],new[1],np.where(gate[:,None,None],new[1],old[1])],1)
    return chosen,value


def one(name,cell):
    label=q.label(cell)
    f=ROOT/'visible'/(label+'.npz')
    meta=get(f.with_suffix('.json'))
    assert meta['sha']==sha(f)
    features=load(f)
    table=[]
    for seed in MODELS[name]:
        m=c.loadnet(name,seed)
        table.append(select(name,m,features))
    chosen,value=[np.stack(x)for x in zip(*table)]
    policy=ROOT/'choices'/f'{name}_{label}.npz'
    save(policy,action=chosen,forecast=value)
    # Only after locking the policy choices consult the executed branches.
    target=ROOT/'actual'/(label+'.npz')
    idx=q.CELLS.index(cell)%4
    assert get(ROOT/'actual'/f'part{idx}.json')[label]==sha(target)
    gold=load(target)
    n=len(features['first'])
    i=np.arange(n)[None,:,None]
    payoff=gold['point'][i,chosen]
    fine=gold['fine'][i,chosen]
    order=features['first'][i,chosen]
    def pairs(z):
        return .5*(z[:,::2]+z[:,1::2])
    false=(payoff[...,1:]>1.e-7).any(-1)|(fine>1.e-7).any(-1)
    regression=abs(value[:,:,:,1:,0]-gold['point'][None,:,None,1:,0]).mean(-1)
    result=dict(change=pairs((abs(order-features['first'][None,:,:1])>1.e-7).astype(float)),
                different=pairs((abs(order-order[:,:,:1])>1.e-7).astype(float)),
                burden=pairs(payoff[...,1:]),gain=pairs(payoff[...,0]),
                first_arm=payoff[:,::2,:,0],second_arm=payoff[:,1::2,:,0],
                failed=(false[:,::2]|false[:,1::2]).astype(float),
                harm=pairs((payoff[...,0]<-1.e-7).astype(float)),error=pairs(regression))
    out=ROOT/'scores'/f'{name}_{label}.npz'
    save(out,**result)
    return dict(cell=cell,profile=meta['tail'],score=sha(out),policy=sha(policy),
                enabled=float(np.mean(features['gate'])),fallback=int(features['complete'][0]))


def study(name,group):
    records=[]
    for cell in q.CELLS:
        if cell[0]==group:
            rec=one(name,cell)
            records.append(rec)
            print(name,cell,rec['profile'],flush=True)
    write(ROOT/f'lock_{name}_{group}.json',dict(records=records,code=sign(__file__,q.__file__)))


def table(stage):
    rows=[];effects=[];grouped=[]
    for name in (['cloud','equal'] if stage=='old' else list(MODELS)):
        for group in q.EVENTS:
            saved=get(ROOT/f'lock_{name}_{group}.json')
            merged=[]
            for item in saved['records']:
                tag,position,restart=item['cell']
                key=ROOT/'scores'/f'{name}_{q.label(item["cell"])}.npz'
                assert sha(key)==item['score']
                raw=load(key)
                merged.append(raw)
                for j,mode in enumerate(MODES):
                    row=dict(name=name,treatment=mode,group=tag,pos=position,received=restart,
                             length=item['profile'],n=q.N,enabled=item['enabled'])
                    for k,m in raw.items():
                        if k!='burden':
                            row[k]=m[:,:,j].mean()
                    rows.append(row)
            for k in ['gain','first_arm','second_arm','failed','change','different','harm','error']:
                d=np.stack([v[k]for v in merged],0).mean((0,1))
                for j,mode in enumerate(MODES):
                    grouped.append(dict(name=name,group=group,treatment=mode,field=k,mean=d[:,j].mean()))
                    if j:
                        value=d[:,j]-d[:,0]
                        if k in ('failed','harm','error'):
                            value=-value
                        primary=k in ('gain','failed')
                        effects.append(dict(name=name,group=group,treatment=mode,field=k,primary=int(primary),
                                             **contrast(value,32 if primary else 1)))
    summarize(ROOT/('report_'+stage),dict(cutpoints=rows,mean=grouped,paired=effects))


if __name__=='__main__':
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    if sys.argv[1]=='table':
        table(sys.argv[2])
    else:
        study(sys.argv[1],sys.argv[2])
