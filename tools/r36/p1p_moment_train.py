"""Secondary locked 24-epoch matched pair; independent receipts. No changes to P1P weights."""
from pathlib import Path
import os,time,sys,math,fcntl,json,subprocess as sp
from concurrent.futures import ThreadPoolExecutor
import torch as t
import p1p_moment as net
import p1p_train as train
from p1p_newroots import E,D,co
STEPS=24*256
MODES=('moment','locked')
PLAN=co.TOP/'experiments/r36/p1p_moment.md'
def key(k,s):return k+'_'+str(s)
def path(k,s):return E/'models'/(key(k,s)+'.pt')
def sig(k,s):return [co.sha(__file__),co.sha(net.__file__),co.sha(PLAN),*train.code(),co.sha(D/'state'/'packed.json'),k,s]
def receipt(k,s):
    f=path(k,s)
    v=json.loads(f.with_suffix('.json').read_text())
    assert v['sig']==sig(k,s)and v['sha']==co.sha(f)and v['steps']==STEPS and len(v['history'])==24
    return v
def load(k,s,device='cuda'):
    r=receipt(k,s)
    ck=t.load(path(k,s),weights_only=True,map_location=device)
    assert ck['sig']==sig(k,s)and ck['history']==r['history']
    m=net.model(k).to(device)
    m.load_state_dict(ck['weights'])
    return m.eval()
def pilot():
    train.setup(4711);dataset=train.tensors(['x00'])
    report={}
    for mode in MODES:
        train.setup(4711)
        t.cuda.reset_peak_memory_stats()
        m=net.model(mode).cuda()
        opt=t.optim.AdamW(m.parameters(),lr=.00055,weight_decay=.01,fused=True)
        items=tuple(v[:1024].clone()for v in dataset)
        run=train.capture(m,items)
        history=[]
        for i in range(6):
            index=train.permutation(8192,4711,i)[0]
            for a,b in zip(dataset,items):t.index_select(a,0,index,out=b)
            v=run();g=t.nn.utils.clip_grad_norm_(m.parameters(),1.)
            assert t.isfinite(v).all()and t.isfinite(g)and g>0
            history.append([v[0].item(),g.item()]);opt.step()
        with t.no_grad():
            x,c,u=[a[:48]for a in items[:3]]
            z=m(x,c,u)
            check=lambda a,b:t.testing.assert_close(a,b,rtol=.0001,atol=.0001)
            test=u.clone();test[:,:,6:]*=-2
            check(z[:,:,:6],m(x,c,test)[:,:,:6])
            perm=[2,3,1,0]
            check(z[:,perm],m(x,c,u[:,perm]))
            cc=c.clone();cc[:,9]=0;check(m(x,cc,u),u[...,1:])
            check(z[:,1,:2],z[:,3,:2])
        report[mode]=dict(smoke=history,params=net.parameter_count(m),peak=t.cuda.max_memory_allocated())
        print('PASS',mode,report[mode],flush=True)
        del run,m,opt
    co.write(E/'pilot.json',dict(code=sig('moment',4711),results=report))
def fit(k,s):
    assert k in MODES and s in train.SEEDS
    train.setup(s)
    f=path(k,s)
    if f.with_suffix('.json').exists():receipt(k,s);return
    sign=sig(k,s)
    blocks=train.tags('rich')
    registered=json.loads((D/'state'/'packed.json').read_text())['files']
    for tag in (*blocks,'valid'):assert co.sha(train.pack.file(tag))==registered[tag]
    data=train.tensors(blocks);valid=train.tensors(['valid'])
    m=net.model(k).cuda().train()
    opt=t.optim.AdamW(m.parameters(),lr=.00055,weight_decay=.01,fused=True)
    resume=E/'resume'/f.name
    history=[];elapsed=0.
    if resume.exists():
        ck=t.load(resume,map_location='cuda',weights_only=True);assert ck['sig']==sign
        m.load_state_dict(ck['weights']);opt.load_state_dict(ck['opt'])
        history=ck['history'];elapsed=history[-1]['seconds']
        del ck
    assert train.BS==1024 and len(data[0])==262144
    buf=tuple(a[:1024].clone()for a in data)
    run=train.capture(m,buf)
    print('START',k,s,len(history),net.parameter_count(m),flush=True)
    tic=time.monotonic()
    for epoch in range(len(history),24):
        rows=[]
        for i,idx in enumerate(train.permutation(len(data[0]),s,epoch).unbind()):
            step=epoch*256+i
            for a,b in zip(data,buf):t.index_select(a,0,idx,out=b)
            opt.param_groups[0]['lr']=.00055*min(1.,(step+1)/192)*(.05+.475*(1.+math.cos(math.pi*step/STEPS)))
            v=run();g=t.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True)
            opt.step();rows.append(t.cat([v,g[None]]))
        values=t.stack(rows)
        assert t.isfinite(values).all() and values[:,4].max()>0 and sig(k,s)==sign
        score=train.validate(m,valid)
        history.append(dict(epoch=epoch+1,seconds=elapsed+time.monotonic()-tic,valid=score,train=values.mean(0).tolist()))
        print('EPOCH',epoch+1,'valid',score[1],'seconds',round(history[-1]['seconds'],1),flush=True)
        r=dict(sig=sign,history=history,steps=step+1,peak=t.cuda.max_memory_allocated(),params=net.parameter_count(m))
        if epoch==23:
            train.save(f,dict(**r,weights=m.state_dict()))
            co.write(f.with_suffix('.json'),dict(**r,sha=co.sha(f)))
            load(k,s)
        elif (epoch+1)%4==0:train.save(resume,dict(**r,weights=m.state_dict(),opt=opt.state_dict()))
def launch(job):
    mode,s=job
    print('START',job,time.strftime('%T'),flush=True)
    with (D/'logs'/(key(mode,s)+'.log')).open('a')as fp:
        rc=sp.run([sys.executable,'-Bu',__file__,mode,str(s)],env=dict(os.environ,P1P_MEM='.085'),stdout=fp,stderr=fp).returncode
    co.write(D/'state'/(key(mode,s)+'.json'),dict(mode=mode,seed=s,rc=rc))
    assert rc==0,job
    print('OK',job,time.strftime('%T'),flush=True)
    return receipt(mode,s)['sha']
def queue():
    with (D/'state'/'supplement.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert json.loads((E/'pilot.json').read_text())['code']==sig('moment',4711)
        jobs=[(mode,s) for s in train.SEEDS for mode in MODES]
        free=int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
        lanes=min(2,free//14000)
        assert lanes>0
        with ThreadPoolExecutor(lanes)as pool:
            result=list(pool.map(launch,jobs))
        co.write(E/'trained.json',dict(weights=result,jobs=jobs))
if __name__=='__main__':
    co.verify()
    if sys.argv[1]=='pilot':pilot()
    elif sys.argv[1]=='queue':queue()
    else:fit(sys.argv[1],int(sys.argv[2]))
