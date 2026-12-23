"""P1T paired complete epochs. Host minibatch staging leaves GPU room for model state across jobs."""
import os,time,sys,json,fcntl,math
from pathlib import Path
import torch as t, numpy as np
import p1t_net as net
import p1t_loss as loss
import p1t_coordinates as coord
import p1t_evidence as feat
from p1t_data import D,digest,co,TRAIN
SEEDS=(5011,5012,5013)
BATCH=512
PLAN=co.TOP/'experiments/r36/p1t_train.md'
def key(spec):return '_'.join(map(str,spec))
def path(spec):return D/'models'/(key(spec)+'.pt')
def read(f):return json.loads(f.read_text())
def code():return [co.sha(__file__),co.sha(net.__file__),co.sha(loss.__file__),co.sha(loss.earlier.__file__),
   co.sha(loss.earlier.net.__file__),*coord.source(),*feat.source()]
def input_digest():
    # Pilot/validation and training hashes only. Scoring roots cannot affect training.
    return {k:[read(D/'features'/(k+'.json'))['sha'],read(D/'refine'/(k+'_taps.json'))['sha']]for k in ('pilot','valid',*TRAIN)}
def recipe(spec):
    return dict(spec=list(spec),batch=BATCH,source=code(),input=input_digest(),plan=co.sha(PLAN))
def setup(seed=5011,train=False):
    t.set_num_threads(1);t.manual_seed(seed)
    t.backends.cuda.matmul.allow_tf32=train;t.backends.cudnn.allow_tf32=train
    t.cuda.set_per_process_memory_fraction(float(os.environ.get('T_GPU','.145')))
def tensors(k,labels,device='cpu'):
    if labels and k not in ('pilot','valid',*TRAIN):raise ValueError('Training split only')
    x=feat.get(k,labels);taps=coord.read(k)
    return tuple(t.from_numpy(a).to(device)for a in (*x[:4],taps,*x[4:]))
def all_inputs():
    # Preserve FP32 features. Host buffers are process-private. Only a paired minibatch is copied to GPU.
    for i,k in enumerate(TRAIN):
        v=tensors(k,True)
        assert len(v[0])==4096
        if i==0:y=[t.empty((len(TRAIN)*4096,*a.shape[1:]),dtype=a.dtype)for a in v]
        for b,a in zip(y,v):b[i*4096:(i+1)*4096].copy_(a)
    return y
def save(f,obj):
    tmp=f.with_suffix('.part'+str(os.getpid()));t.save(obj,tmp);tmp.replace(f)
def receipt(spec):
    info=read(path(spec).with_suffix('.json'))
    assert info['source']==recipe(spec)and info['sha']==co.sha(path(spec))
    assert len(info['curve'])==spec[1] and info['steps']*BATCH==spec[1]*len(TRAIN)*4096
    return info
def load(spec,device='cuda'):
    rec=receipt(spec)
    obj=t.load(path(spec),map_location=device,weights_only=True)
    m=net.model(spec[0]).to(device)
    assert obj['source']==rec['source']and rec['curve']==obj['curve']
    m.load_state_dict(obj['weights'])
    assert net.count(m)==rec['params']
    return m.eval()
def shuffle(seed,epoch):
    ids=np.random.default_rng([seed,epoch,5121]).permutation(len(TRAIN)*2048)
    order=(2*ids[:,None]+np.arange(2)).reshape(-1,BATCH)
    return t.from_numpy(order)
def record(model,batch):
    def step():
        model.zero_grad(set_to_none=True)
        with t.autocast('cuda',dtype=t.bfloat16):
            out=model(*batch[:6])
        scalar,items=loss.objective(model,out,batch[5],*batch[6:])
        scalar.backward()
        return items
    stream=t.cuda.Stream();stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(2):step()
    t.cuda.current_stream().wait_stream(stream)
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph,stream=stream):values=step()
    def replay():graph.replay();return values.clone()
    return replay
@t.inference_mode()
def check(m,data):
    m.eval()
    ctx,x,obs,e,a,p=(z[:32]for z in data[:6])
    def compare(x,y):
        t.testing.assert_close(x,y,atol=8.e-5,rtol=5.e-5)
        return float(abs(x-y).max())
    out=m(ctx,x,obs,e,a,p)
    hist,y,r,flags,rate,weight=out
    assert all(t.isfinite(z).all()for z in out)
    compare(weight.sum(-1),t.ones_like(flags[...,0]))
    compare(y[:,:,1,:2],y[:,:,3,:2])
    v=obs.clone();v[:,51:]*=-2.
    ee=e.clone();aa=a.clone();ee[:,6:]=0.;aa[:,6:]=0.
    altered=m(ctx,x,v,ee,aa,p)
    prior=compare(hist[:,:52],altered[0][:,:52])
    compare(y[:,0],altered[1][:,0]);compare(r[:,0],altered[2][:,0])
    # Change only the unobserved suffix of each candidate.
    f=p.clone();f[:,:,:,6:]*=-1.
    prefix=compare(y[:,:,:,:6],m(ctx,x,obs,e,a,f)[1][:,:,:,:6])
    perm=[0,7,1,3,5,6,4,2]
    z=m(ctx,x,obs,e,a,p[:,:,perm])
    permutation=compare(y[:,:,perm],z[1]);compare(r[:,:,perm],z[2])
    init=m.initial(ctx)
    first,u,*_=m.scan(init,x[:,:32],obs[:,:32],e[:,:4],a[:,:4])
    last,w,*_=m.scan(first,x[:,32:],obs[:,32:],e[:,4:],a[:,4:])
    split=compare(t.cat((u,w),1),hist)
    direct=m.autonomous(first,p[:,0,1])[1]
    repeated=m.forecast(first,p[:,0,1:2])[0][:,0]
    shared=compare(direct,repeated)
    compare(m.forecast(last,p[:,-1])[0],y[:,-1])
    if m.mode not in ('gru','equal','single'):
        muted=e[:,1].clone();muted[:,:,0]=0.
        held,alpha=m.update(first,muted,a[:,1])
        assert not alpha.any()
        for i in (0,3,4,6):compare(held[i],first[i])
        if m.mode!='nochart':
            pre=(m.weights(first)[:,:,None]*a[:,1,:,:4]).sum(1)
            post=(m.weights(held)[:,:,None]*a[:,1,:,4:]).sum(1)
            compare(held[2]+post,first[2]+pre)
    return dict(prior=prior,prefix=prefix,permutation=permutation,split=split,shared=shared)
def smoke(mode):
    setup(5011,True)
    b=tensors('pilot',True,'cuda')
    assert len(b[0])==BATCH
    m=net.model(mode).cuda()
    opt=t.optim.AdamW(m.parameters(),lr=.00046,fused=True)
    run=record(m,b);measures=[]
    for i in range(10):
        v=run();g=t.nn.utils.clip_grad_norm_(m.parameters(),2.,foreach=True)
        assert t.isfinite(v).all()and t.isfinite(g)and g>0.
        opt.step();measures.append([float(v[0]),float(g)])
    t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    result=check(m,b)
    rec=dict(code=code(),mode=mode,params=net.count(m),steps=measures,tests=result,peak=t.cuda.max_memory_allocated())
    co.write(D/'reports'/('pilot_'+mode+'.json'),rec)
    print('PILOT',mode,rec['params'],measures[-1],result,rec['peak']//2**20,flush=True)
@t.inference_mode()
def validate(model,v):
    model.eval();items=[]
    for batch in zip(*(q.split(256)for q in v)):
        row=tuple(a.cuda()for a in batch)
        out=model(*row[:6]);items.append(loss.objective(model,out,row[5],*row[6:])[1])
    z=t.stack(items).mean(0)
    assert t.isfinite(z).all();model.train()
    return z.tolist()
def train(spec):
    mode,epochs,seed=spec
    assert mode in net.MODES and epochs in (24,28,32)and seed in SEEDS
    setup(seed,True)
    f=path(spec);specogram=recipe(spec)
    if f.with_suffix('.json').exists():load(spec);return
    pilot=read(D/'reports'/('pilot_'+mode+'.json'))
    assert pilot['code']==code() and len(pilot['steps'])==10
    x=all_inputs();val=tensors('valid',True)
    num=len(x[0]);total=epochs*(num//BATCH)
    model=net.model(mode).cuda()
    opt=t.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01,fused=True)
    resume=D/'resume'/f.name;curve=[];elapsed=0.
    if resume.exists():
        checkpoint=t.load(resume,map_location='cuda',weights_only=True)
        assert checkpoint['source']==specogram
        model.load_state_dict(checkpoint['weights']);opt.load_state_dict(checkpoint['optimizer'])
        curve=checkpoint['curve'];elapsed=curve[-1]['seconds']
        del checkpoint
    stage=[t.empty_like(a[:BATCH],pin_memory=True)for a in x]
    ready=t.cuda.Event()
    gpu=[a[:BATCH].cuda()for a in x]
    replay=record(model,gpu)
    t.cuda.synchronize()
    start=time.perf_counter()
    print('START',key(spec),net.count(model),'resume',len(curve),'MiB',t.cuda.max_memory_allocated()//2**20,flush=True)
    for epoch in range(len(curve),epochs):
        samples=[];batches=shuffle(seed,epoch)
        assert np.array_equal(np.sort(batches.numpy().reshape(-1)),np.arange(num))
        for i,idx in enumerate(batches):
            step=epoch*len(batches)+i
            if i:ready.synchronize()
            for a,b in zip(x,stage):t.index_select(a,0,idx,out=b)
            for a,b in zip(stage,gpu):b.copy_(a,non_blocking=True)
            ready.record()
            opt.param_groups[0]['lr']=.0005*min((step+1)/192.,1.)*(.055+.4725*(1.+math.cos(math.pi*step/total)))
            report=replay()
            grads=t.nn.utils.clip_grad_norm_(model.parameters(),2.,foreach=True)
            opt.step()
            samples.append(t.cat((report,grads[None])))
        s=t.stack(samples)
        assert t.isfinite(s).all()and s[:,-1].max()>0 and specogram==recipe(spec)
        metrics=validate(model,val)
        curve.append(dict(epoch=epoch+1,train=s.mean(0).tolist(),valid=metrics,seconds=elapsed+time.perf_counter()-start))
        meta=dict(source=specogram,curve=curve,params=net.count(model),steps=step+1,peak=t.cuda.max_memory_allocated())
        print('EPOCH',epoch+1,'motion',round(metrics[1],5),'pair',round(metrics[3],5),'cause',round(metrics[5],5),
              'risk',round(metrics[6],5),'seconds',round(curve[-1]['seconds'],1),'MiB',meta['peak']//2**20,flush=True)
        if epoch+1==epochs:
            save(f,dict(**meta,weights=model.state_dict()))
            co.write(f.with_suffix('.json'),dict(**meta,sha=co.sha(f)))
            load(spec)
        else:save(resume,dict(**meta,weights=model.state_dict(),optimizer=opt.state_dict()))
def main():
    co.verify()
    if sys.argv[1]=='pilot':smoke(sys.argv[2]);return
    spec=(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
    with (D/'state'/(key(spec)+'.lock')).open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(spec)
if __name__=='__main__':main()
