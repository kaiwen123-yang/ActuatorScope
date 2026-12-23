"""Continue the same frozen T backbone in each U variant, with matched optimization budgets."""
import os,sys,time,math,json,fcntl
from pathlib import Path
import torch as t,numpy as np
import p1t_queue as parent
import p1u_net as net
import p1u_data as data
from p1u_data import clock,dense,D,d,co
from p1t_queue import tr
from p1t_train import BATCH,SEEDS,read,save,shuffle
PLAN=co.TOP/'experiments/r36/p1u_train.md'
UNITS=np.array([.08,1.5,1.7],'f')
EPOCHS=14
def key(s):return '_'.join(map(str,s))
def previous(s):return parent.spec('gru'if s[0]=='gru'else'joint',s[2])
def path(s):return D/'models'/(key(s)+'.pt')
def source():return [co.sha(__file__),co.sha(net.__file__),*data.code(),*parent.signature()]
def recipe(s):
    return dict(code=source(),name=list(s),input=[co.sha(D/'state'/(k+'.json'))for k in ('labels','dense')],
        start=tr.receipt(previous(s))['sha'],batch=BATCH,registration=co.sha(PLAN))
def setup(seed=5011,train=False):
    t.set_num_threads(1);t.manual_seed(seed)
    t.backends.cuda.matmul.allow_tf32=train;t.backends.cudnn.allow_tf32=train
    t.cuda.set_per_process_memory_fraction(float(os.environ.get('U_GPU','.14')))
def receipt(s):
    info=read(path(s).with_suffix('.json'))
    assert info['source']==recipe(s)and info['sha']==co.sha(path(s))
    assert len(info['curve'])==EPOCHS and info['steps']*BATCH==len(d.TRAIN)*4096*EPOCHS
    return info
def model(s,device='cuda'):
    info=receipt(s);m=net.build(s[0]).to(device)
    checkpoint=t.load(path(s),map_location=device,weights_only=True)
    assert checkpoint['source']==info['source']and info['curve']==checkpoint['curve']
    m.load_state_dict(checkpoint['weights'])
    assert net.base.count(m)==info['params']
    return m.eval()
def row(k,device='cpu'):
    assert k in (*d.TRAIN,'pilot','valid')
    a=clock.load(k);dense_gt=dense.load(k)
    more=(a['valid'].astype('f'),a['w']/UNITS,dense_gt[...,:5].astype('f'),a['origin'].astype('int64'))
    return (*tr.tensors(k,True,device),*[t.from_numpy(x).to(device)for x in more])
def all_inputs():
    for i,k in enumerate(d.TRAIN):
        a=row(k)
        if i==0:all_rows=[t.empty((len(d.TRAIN)*4096,*x.shape[1:]),dtype=x.dtype)for x in a]
        for v,w in zip(all_rows,a):v[i*4096:(i+1)*4096].copy_(w)
    return all_rows
def optimizer(m):
    return t.optim.AdamW([dict(params=m.backbone.parameters(),lr=.00014),
                 dict(params=m.outcome.parameters(),lr=.00063)],weight_decay=.01,fused=True)
def record(m,b):
    def step():
        m.zero_grad(set_to_none=True)
        with t.autocast('cuda',dtype=t.bfloat16):
            out=m(*b[:6])
        value,stats=net.objectives(m,out,b)
        value.backward()
        return stats
    stream=t.cuda.Stream();stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(2):step()
    t.cuda.current_stream().wait_stream(stream)
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph,stream=stream):values=step()
    def replay():graph.replay();return values.clone()
    return replay
@t.inference_mode()
def check(m,b):
    m.eval()
    x=tuple(v[:32]for v in b[:6])
    ctx,u,o,g,taps,f=x
    base,packet=m(*x)
    permission,wave,dense_value,risk=packet
    def diff(a,b):
        t.testing.assert_close(a,b,atol=.00014,rtol=1.e-4)
        return float(abs(a-b).max())
    # Exact same history under every proposed action. All phase trajectories share that first state.
    for v in (*base,*packet):assert t.isfinite(v).all()
    center=diff(wave.mean(1),base[1][:,-1,:,:,3:])
    prefix=diff(wave[:,:,1,:2],wave[:,:,3,:2])
    shared=tr.check(m.backbone,x)
    z=net.measures(wave)
    for j in (1,3):assert (dense_value[...,j]+1.e-7>=z[...,j]).all()
    perm=[0,3,1,5,6,2,7,4]
    _,(p1,y1,d1,r1)=m(ctx,u,o,g,taps,f[:,:,perm])
    diff(p1,permission);diff(y1,wave[:,:,perm]);diff(d1,dense_value[:,:,perm]);diff(r1,risk[:,perm])
    other=f.clone();other[:,:,:,-4:]*=-1.
    _,(p1,y1,_,_)=m(ctx,u,o,g,taps,other)
    diff(p1,permission);diff(y1[:,:,:,:6],wave[:,:,:,:6])
    state=m.backbone.scan(m.backbone.initial(ctx),u,o,g,taps)[0]
    y2,r2,split=m.forecast(state,f[:,-1],o[:,-1],g[:,-1],ctx)
    gap=diff(split[1],wave)
    diff(y2,base[1][:,-1]);diff(r2,base[2][:,-1]);diff(split[-1],risk)
    return dict(center=center,common=prefix,standalone=gap,backbone=shared)
def pilot(mode):
    setup(5011,True)
    m=net.build(mode).cuda();opt=optimizer(m)
    b=row('pilot','cuda')
    seq=record(m,b)
    stats=[]
    for i in range(10):
        val=seq();grad=t.nn.utils.clip_grad_norm_(m.parameters(),2.,foreach=True)
        assert t.isfinite(val).all()and t.isfinite(grad)and grad>0
        opt.step();stats.append([float(val[0]),float(grad)])
    t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    checks=check(m,b)
    co.write(D/'reports'/('pilot_'+mode+'.json'),dict(code=source(),mode=mode,steps=stats,tests=checks,
        params=net.base.count(m),peak=t.cuda.max_memory_allocated()))
    print('PILOT',mode,checks,t.cuda.max_memory_allocated()//2**20,flush=True)
@t.inference_mode()
def validation(m,b):
    m.eval();stats=[]
    for rows in zip(*(v.split(256)for v in b)):
        v=tuple(q.cuda()for q in rows)
        _,z=net.objectives(m,m(*v[:6]),v)
        stats.append(z)
    m.train();avg=t.stack(stats).mean(0)
    assert t.isfinite(avg).all()
    return avg.tolist()
def train(s):
    mode,epochs,seed=s
    assert mode in net.MODES and seed in SEEDS and epochs==EPOCHS
    setup(seed,True)
    f=path(s)
    if f.with_suffix('.json').exists():model(s);return
    signature=recipe(s);pilot=read(D/'reports'/('pilot_'+mode+'.json'))
    assert pilot['code']==source()and len(pilot['steps'])==10
    m=net.build(mode).cuda()
    m.backbone.load_state_dict(tr.load(previous(s)).state_dict())
    m.train()
    opt=optimizer(m)
    elapsed=0.;curve=[]
    restore=D/'resume'/f.name
    if restore.exists():
        ck=t.load(restore,map_location='cuda',weights_only=True)
        assert ck['source']==signature
        m.load_state_dict(ck['weights']);opt.load_state_dict(ck['optimizer'])
        curve=ck['curve'];elapsed=curve[-1]['seconds']
        del ck
    inputs=all_inputs();valid=row('valid')
    host=[t.empty_like(v[:BATCH],pin_memory=True)for v in inputs]
    gpu=tuple(v[:BATCH].cuda()for v in inputs)
    mark=t.cuda.Event()
    replay=record(m,gpu)
    t.cuda.synchronize()
    start=time.perf_counter();steps=len(inputs[0])*epochs//BATCH
    print('START',key(s),'previous',signature['start'][:12],'resume',len(curve),'MiB',t.cuda.max_memory_allocated()//2**20,flush=True)
    for epoch in range(len(curve),epochs):
        indices=shuffle(seed,epoch+28)
        assert np.array_equal(np.sort(indices.numpy().reshape(-1)),np.arange(len(inputs[0])))
        progress=[]
        for i,idx in enumerate(indices):
            if i:mark.synchronize()
            for a,b in zip(inputs,host):t.index_select(a,0,idx,out=b)
            for a,b in zip(host,gpu):b.copy_(a,non_blocking=True)
            mark.record()
            step=epoch*len(indices)+i
            gain=min((step+1)/96.,1.)*(.06+.47*(1.+math.cos(math.pi*step/steps)))
            for group,rate in zip(opt.param_groups,(.00014,.00063)):group['lr']=gain*rate
            values=replay()
            g=t.nn.utils.clip_grad_norm_(m.parameters(),2.,foreach=True)
            opt.step();progress.append(t.cat((values,g[None])))
        check=t.stack(progress);assert t.isfinite(check).all()and check[:,-1].max()>0
        report=validation(m,valid)
        assert signature==recipe(s)
        curve.append(dict(epoch=epoch+1,train=check.mean(0).tolist(),valid=report,seconds=elapsed+time.perf_counter()-start))
        meta=dict(source=signature,params=net.base.count(m),curve=curve,steps=step+1,peak=t.cuda.max_memory_allocated())
        print('EPOCH',epoch+1,'motion',round(report[1],5),'phase',round(report[6],5),'risk',round(report[-1],5),
                 'seconds',round(curve[-1]['seconds'],1),'MiB',meta['peak']//2**20,flush=True)
        if epoch+1==epochs:
            save(f,dict(**meta,weights=m.state_dict()))
            co.write(f.with_suffix('.json'),dict(**meta,sha=co.sha(f)))
            model(s)
        else:save(restore,dict(**meta,weights=m.state_dict(),optimizer=opt.state_dict()))
def main():
    co.verify()
    if sys.argv[1]=='pilot':pilot(sys.argv[2]);return
    s=(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
    with (D/'state'/(key(s)+'.lock')).open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(s)
if __name__=='__main__':main()
