"""End-to-end single-instance CPU control, independently replayed with the same synthetic noise."""
import sys
import time
import numpy as np
import torch as t

from base37 import D,SEEDS,get,load,save,write,sha,sign,rms
from fresh_control37 import files,visible,data,T
import cost37
import online37 as api
from comparison37 import summarize,contrast

OUT=D/'online'/'episodes'
PARENTS=(0,37,146,375)
RULES=('shape','retain_dense')


def run(name,seed,rule):
    t.set_num_threads(1)
    assert not t.cuda.is_available()
    models=api.estimators(seed,name=='composed')
    results=[]
    times=[]
    for tag in data.P2:
        f,_,receipt=files(name,seed,rule,tag)
        ref=get(receipt)
        assert sha(f)==ref['trace'] and sha(data.paths(tag)[2])==ref['observer']
        source=visible(tag)
        known=data.hidden(tag)
        independent=load(f,'trace')['trace']
        for parent in PARENTS:
            for i in [parent*2,parent*2+1]:
                u,z=source['cmd'][i],source['packet'][i]
                target=source['ref'][i,:T]
                cal={k[4:]:v[i:i+1]for k,v in source.items()if k.startswith('fit_')}
                motor=api.Online(models,u[:48],z[:48],cal,threads=1)
                for cmd,packet in zip(u[48:],z[48:]):
                    motor.observe(cmd,packet)
                x=known['x'][i:i+1]
                prev=u[-1:]
                param=known['z'][i:i+1]
                saved=None
                episode=[]
                for j in range(T):
                    before=time.perf_counter()
                    view=motor.snapshot()
                    spec=target[j:] if rule=='retain_dense' else source['ref'][i,j:j+10]
                    recommendation=view.recommend(spec,rule,saved)
                    elapsed=time.perf_counter()-before
                    issued=np.array([recommendation.command_rad])
                    assert abs(issued-prev).max()<=.047001 and abs(issued).max()<=.150001
                    x,y,d=data.sim.propagate(param,issued[:,None],x,prev,160+j,4,True)
                    packet=data.sim.receive(y[0,0],known['noise'][i,j])
                    before=time.perf_counter()
                    motor.observe(issued[0],packet)
                    times.append(1000*(elapsed+time.perf_counter()-before))
                    prev=issued
                    if rule=='retain_dense':
                        saved=recommendation.residual
                    episode.append(np.r_[issued,y[0,0,:6],d[0,0]])
                a=np.array(episode)
                b=independent[i]
                z=np.stack((a,b))
                costs=cost37.costs(z,np.broadcast_to(target.astype('d'),(2,T)),
                           np.repeat(known['past'][i:i+1],2,0))
                du=abs(a[:,0]-b[:,0])
                change=np.where(du>1.e-6)[0]
                results.append(dict(method=name,seed=seed,rule=rule,task=tag,parent=parent,
                     arm=i%2,changed=len(change),first=0 if not len(change)else int(change[0]+1),
                     max_command_mrad=1000*du.max(),q_mrad=rms(1000*(a[:,4]-b[:,4])),
                     diff_tracking_mrad=costs[0,0]-costs[1,0],
                     peak_difference_A=costs[0,10]-costs[1,10],
                     peak_difference_Nm=costs[0,12]-costs[1,12]))
        print(name,seed,rule,tag,'histories',len(results),flush=True)
    runtime=np.asarray(times)
    cols=dict(samples=len(runtime),over20=int((runtime>20.).sum()),
         mean=runtime.mean(),median=np.median(runtime),p95=np.quantile(runtime,.95),
         max=runtime.max())
    write(OUT/f'{name}_{seed}_{rule}.json',dict(table=results,ms=cols,source=sign(__file__,api.__file__)))


def table():
    rows=[];rates=[]
    for name in ('full','composed'):
        for seed in SEEDS:
            for rule in RULES:
                rec=get(OUT/f'{name}_{seed}_{rule}.json')
                rows.extend(rec['table'])
                rates.append(dict(name=name,seed=seed,rule=rule,**rec['ms']))
    assert len(rows)==384 and sum(v['samples']for v in rates)==7680
    summarize(OUT/'report',dict(replay=rows,speed=rates))


if __name__=='__main__':
    if sys.argv[1]=='table':table()
    else:run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
