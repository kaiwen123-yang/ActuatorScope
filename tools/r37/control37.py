"""C development simulations. The independent object is advanced after issuing only u[0]."""
import sys
import time
import numpy as np
import torch as t

from base37 import D,SCALE,UNIT,SEEDS,sha,sign,write,get,save,load,rms,metrics,pair
import laws37 as law
import mpc37 as ctrl
import task37 as task
import bank37 as bank
import feedback37 as fb

ROOT=D/'control'
BASE='dev'
TRIALS=('pulse','shape','grid','tracking','worst')


@t.inference_mode()
def execute(tag,name,net,kind,index,data,verify=False,sub=4):
    t0=time.perf_counter()
    plant=task.Object(tag,index,sub)
    ref=bank.tensor(data['ref'][index])
    obs=ctrl.Observer(name,net,data,index)
    prev=data['cmd'][index,-1]
    sense=data['packet'][index,-1]
    n=len(prev)
    trace=[]
    prediction=[]
    elapsed=[]
    for step in range(task.TOTAL):
        window=ref[:,step:step+task.HORIZON]
        start=time.perf_counter()
        if kind==BASE:
            move=ctrl.base_action(obs,window)[0]
            info=t.zeros((n,10),device=ref.device)
            info[:,0]=move
            info[:,1]=move
        else:
            method='shape' if kind in ('worst','tracking') else kind
            rule=kind if kind in ('worst','tracking') else 'mean'
            info=ctrl.plan(obs,window,method,rule)
        out=info.cpu().numpy()
        elapsed.append(time.perf_counter()-start)
        issued=out[:,0].astype('d')
        prediction.append(out)
        assert np.max(out[:,7])<1e-6 and np.isfinite(out).all()
        assert np.max(abs(issued-prev))<=law.CONTINUE.slew+1.e-6
        assert np.max(abs(issued))<=.150001
        if verify:
            expected,_=law.reference_action(law.CONTINUE,sense,window[:,0].cpu().numpy(),np.zeros(n),prev)
            np.testing.assert_allclose(out[:,1],expected,atol=1.e-6)
        sense,y,d=plant.step(issued,prev)
        trace.append(np.column_stack((issued,y[:,:6],d)))
        if step+1!=task.TOTAL:
            if kind==BASE:
                # Same controller law, no model needed. Never assimilate a future observation.
                obs.packet=bank.tensor(sense)
                obs.delay=t.stack([obs.delay[:,1],bank.tensor(issued)[:,None].expand(-1,8)],1)
            else:
                obs.read(issued,sense)
        prev=issued
        if verify and step in (0,5,13) and kind!=BASE:
            # Incremental update versus an independent replay of the complete *issued* history.
            again=bank.observe(obs.cal,obs.commands,obs.rx)
            np.testing.assert_allclose(again['xs'],obs.xs.cpu().numpy(),rtol=5e-5,atol=2e-5)
            state=fb.history(net,fb.tensor_bank(again))
            for s,r in zip(state,obs.state):
                t.testing.assert_close(s,r,atol=4.e-4,rtol=4.e-4)
    seq=np.stack(trace,1)
    return dict(trace=seq,decision=np.stack(prediction,1),seconds=np.asarray(elapsed),
                runtime=np.array(time.perf_counter()-t0))


def check():
    data=task.public('pilot')
    group=slice(0,16)
    out={}
    for name,kind in [('anchor','dev'),('cloud','shape'),('equal','pulse'),('gru','grid')]:
        net=ctrl.loadnet(name,5011)
        rows=execute('pilot',name,net,kind,group,data,True)
        z=rows['decision']
        print(name,kind,float(rows['runtime']),int((z[:,:,3]==1).sum()),flush=True)
        out[name]=dict(first=int((z[:,:,3]==1).sum()),future=int((z[:,:,3]>1).sum()),
                       seconds=float(rows['runtime']),zero_history_gaps=True)
    # An untrained architecture must also run a full, causal online continuation.
    import motor37
    t.manual_seed(6100)
    model=motor37.build('port').cuda().eval()
    trial=execute('pilot','port',model,'shape',group,data,True)
    out['port_untrained']=dict(seconds=float(trial['runtime']),histories=len(trial['trace']))
    write(ROOT/'check.json',out)


def output(tag,name,seed,kind):
    return ROOT/f'{name}_{seed}_{kind}'/(tag+'.npz')


def run(name,seed,methods,tags):
    model=ctrl.loadnet(name,seed)
    source=sign(__file__,ctrl.__file__,law.__file__,task.__file__,fb.__file__)
    if name not in ('anchor','pooled','cloud','map'):
        if name in ('equal','joint','gru'):
            source['weight']=sha(D.parent/'p1t'/'models'/f'{name}_28_{seed}.pt')
        else:
            import learn37 as tr
            source['weight']=sha(tr.LOGS/(tr.key(name,seed)+'.pt'))
    for tag in tags:
        data=task.public(tag)
        n=len(data['cmd'])
        for kind in methods:
            p=output(tag,name,seed,kind)
            stamp=p.with_suffix('.json')
            if stamp.exists():
                q=get(stamp)
                assert q['source']==source and q['sha']==sha(p)
                continue
            groups=[]
            size=512 if name!='direct37' else 16
            for start in range(0,n,size):
                groups.append(execute(tag,name,model,kind,slice(start,start+size),data))
            result={k:np.concatenate([a[k]for a in groups])for k in ('trace','decision')}
            result['seconds']=np.stack([a['seconds']for a in groups])
            if tag=='shock':
                np.testing.assert_allclose(result['trace'][::2,0,0],result['trace'][1::2,0,0],atol=1e-6)
            save(p,**result)
            write(stamp,dict(sha=sha(p),source=source,tag=tag,method=kind,n=n,
                             inputs=get(task.ROOT/f'{tag}.json'),
                             total_seconds=sum(float(z['runtime'])for z in groups)))
            print(tag,name,seed,kind,n,'sec',round(get(stamp)['total_seconds'],3),flush=True)


if __name__=='__main__':
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    if sys.argv[1]=='check':
        check()
    else:
        run(sys.argv[1],int(sys.argv[2]),sys.argv[3].split(','),sys.argv[4:])
