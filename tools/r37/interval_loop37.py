"""New C6 rules at the same receding horizon. Uses only predictions for each decision."""
import sys
import time
import torch as t
import numpy as np

from base37 import D,load,write,save,get,sha,sign
import task37 as task
import interval37 as calc
import control37 as sim
import cost37 as score

R=D/'interval'


def path(tag,name,seed,rule):
    return R/'roll'/f'{tag}_{name}_{seed}_{rule}.npz'


@t.inference_mode()
def online(tag,data,name,net,rule):
    obj=task.Object(tag,slice(None))
    ref=calc.bank.tensor(data['ref'])
    obs=calc.ctrl.Observer(name,net,data,slice(None))
    before=data['cmd'][:,-1]
    traces=[];decisions=[];duration=[]
    for step in range(task.TOTAL):
        target=ref[:,step:step+task.HORIZON]
        start=time.perf_counter()
        selected=calc.choose(obs,target,rule).cpu().numpy()
        duration.append(time.perf_counter()-start)
        assert np.isfinite(selected).all() and selected[:,7].max()<1e-6
        issued=selected[:,0].astype('d')
        assert abs(issued-before).max()<=.047001
        decisions.append(selected)
        packet,actual,dense=obj.step(issued,before)
        traces.append(np.column_stack([issued,actual[:,:6],dense]))
        before=issued
        if step+1<task.TOTAL:
            obs.read(issued,packet)
    trace=np.stack(traces,1)
    if tag=='shock':
        np.testing.assert_allclose(trace[::2,0,0],trace[1::2,0,0],atol=1e-6)
    return dict(trace=trace,decision=np.stack(decisions,1),seconds=np.array(duration))


def run(name,seed,rule,tags):
    net=calc.ctrl.loadnet(name,seed)
    src=sign(__file__,calc.__file__,task.__file__,calc.ctrl.__file__)
    hashes={}
    for tag in tags:
        f=path(tag,name,seed,rule)
        if f.with_suffix('.json').exists():
            old=get(f.with_suffix('.json'))
            assert old['data']==sha(f) and old['source']==src
            hashes[tag]=old['data']
            continue
        data=task.public(tag)
        t0=time.perf_counter()
        trial=online(tag,data,name,net,rule)
        pre=load(task.files(tag)[1],'past')['past']
        ref=data['ref'][:,:task.TOTAL].astype('d')
        base=score.reader(tag,'anchor',0,'dev')
        simulated=score.compare(trial,base,ref,pre)
        if rule=='sample':
            actual=score.reader(tag,name,seed,'shape')
            np.testing.assert_allclose(trial['trace'],actual['trace'],atol=1.e-6,rtol=1.e-6)
        save(f,**trial,**simulated)
        hashes[tag]=sha(f)
        write(f.with_suffix('.json'),dict(data=hashes[tag],source=src,elapsed=time.perf_counter()-t0,
            gpu_runtime=float(trial['seconds'].sum()),device_groups=len(pre)//2,inputs=sha(task.ROOT/(tag+'.json'))))
        print(name,tag,rule,'gain',simulated['delta'][:,0].mean(),'changed',
              simulated['issued'].mean(),'dense failure',simulated['dense_failed'].sum(),
              'runtime',round(time.perf_counter()-t0,2),flush=True)
    write(R/'roll'/f'{name}_{seed}_{rule}_{tags[0]}.json',dict(files=hashes))


if __name__=='__main__':
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    run(sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4:])
