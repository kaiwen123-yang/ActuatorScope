"""P1S full twin epochs. Score only signed checkpoints. No teacher channel enters the rollout."""
import sys,time,os,json,fcntl,math
from pathlib import Path
import torch as t
import numpy as np
import p1s_net as net
import p1s_ident as A
import p1s_loss as crit
from p1s_data import co,D,TRAIN
SEEDS=(4911,4912,4913)
BATCH=512
PLAN=co.TOP/'experiments/r36/p1s_train.md'
def key(spec):return '_'.join(map(str,spec))
def path(spec):return D/'models'/(key(spec)+'.pt')
def code():return [co.sha(__file__),co.sha(net.__file__),co.sha(crit.__file__),co.sha(D/'state'/'packed.json'),*A.sign()]
def recipe(spec):return dict(source=code(),spec=list(spec),batch=BATCH,registration=co.sha(PLAN))
def read(f):return json.loads(f.read_text())
def setup(seed=4911,train=False):
    t.set_num_threads(1);t.manual_seed(seed)
    t.backends.cuda.matmul.allow_tf32=train
    t.backends.cudnn.allow_tf32=train
    t.cuda.set_per_process_memory_fraction(float(os.environ.get('S_GPU','.17')))
def save(path,obj):
    tmp=path.with_suffix(f'.tmp{os.getpid()}');t.save(obj,tmp);tmp.replace(path)
def receipt(spec):
    f=path(spec);r=read(f.with_suffix('.json'))
    assert r['source']==recipe(spec)and r['sha']==co.sha(f)
    assert len(r['curve'])==spec[2]and r['steps']*BATCH==spec[2]*len(TRAIN)*4096
    return r
def load(spec,device='cuda'):
    r=receipt(spec)
    m=net.model(*spec[:2]).to(device)
    ck=t.load(path(spec),map_location=device,weights_only=True)
    assert ck['source']==r['source']and ck['curve']==r['curve']
    m.load_state_dict(ck['weights'])
    assert net.count(m)==r['params']
    return m.eval()
def tensor(tag,supervised):
    reg=read(D/'state'/'packed.json')
    assert reg['code']==A.sign()and reg['hashes'][tag]==read(A.path(tag).with_suffix('.json'))['sha']
    return tuple(t.from_numpy(x).cuda()for x in A.load(tag,supervised))
def whole():
    # Preallocate once; each worker has exactly one resident copy.
    n=len(TRAIN)*4096
    for b,k in enumerate(TRAIN):
        reg=read(A.path(k).with_suffix('.json'))
        assert reg['sha']==read(D/'state'/'packed.json')['hashes'][k]
        x=A.load(k,True)
        if b==0:result=tuple(t.empty((n,*a.shape[1:]),device='cuda')for a in x)
        for dest,src in zip(result,x):dest[4096*b:4096*(b+1)].copy_(t.from_numpy(src))
    return result
def permutation(n,seed,epoch):
    seq=np.random.default_rng([seed,epoch,991]).permutation(n//2)
    ids=(2*seq[:,None]+np.arange(2)).reshape(-1,BATCH)
    assert np.array_equal(np.sort(ids.ravel()),np.arange(n))
    return t.from_numpy(ids).cuda()
def capture(model,b):
    def kernel():
        model.zero_grad(set_to_none=True)
        with t.autocast('cuda',dtype=t.bfloat16):
            out=model(*b[:4])
        value,report=crit.objective(model,*out,*b[3:])
        value.backward()
        return report
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(2):kernel()
    t.cuda.current_stream().wait_stream(stream)
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph,stream=stream):result=kernel()
    def step():graph.replay();return result.clone()
    return step
@t.no_grad()
def validate(model,b):
    model.eval()
    parts=[]
    for row in zip(*(a.split(256)for a in b)):
        out=model(*row[:4])
        parts.append(crit.objective(model,*out,*row[3:])[1])
    report=t.stack(parts)
    assert t.isfinite(report).all()
    model.train()
    return report.mean(0).tolist()
def train(spec):
    mode,level,epochs,seed=spec
    assert mode in net.MODES and seed in SEEDS and level in (0,1,2)and epochs in (16,24,32,48)
    setup(seed,True)
    f=path(spec)
    if f.with_suffix('.json').exists():load(spec);return
    sign=recipe(spec)
    x=whole();v=tensor('valid',True)
    model=net.model(mode,level).cuda().train()
    opt=t.optim.AdamW(model.parameters(),lr=.00055,weight_decay=.01,fused=True)
    n=len(x[0]);steps=n//BATCH*epochs
    curve=[];elapsed=0.
    resume=D/'resume'/f.name
    if resume.exists():
        checkpoint=t.load(resume,map_location='cuda',weights_only=True)
        assert checkpoint['source']==sign
        model.load_state_dict(checkpoint['weights']);opt.load_state_dict(checkpoint['opt'])
        curve=checkpoint['curve'];elapsed=curve[-1]['seconds']
        del checkpoint
    row=tuple(a[:BATCH].clone()for a in x)
    step=capture(model,row)
    start=time.perf_counter()
    print('START',key(spec),net.count(model),len(curve),t.cuda.max_memory_allocated()//2**20,flush=True)
    for epoch in range(len(curve),epochs):
        accum=[]
        for i,idx in enumerate(permutation(n,seed,epoch).unbind()):
            k=epoch*(n//BATCH)+i
            for a,b in zip(x,row):t.index_select(a,0,idx,out=b)
            opt.param_groups[0]['lr']=.00055*min((k+1)/160,1.)*(.06+.47*(1.+math.cos(math.pi*k/steps)))
            scores=step()
            grad=t.nn.utils.clip_grad_norm_(model.parameters(),2.,foreach=True)
            opt.step();accum.append(t.cat([scores,grad[None]]))
        block=t.stack(accum)
        assert t.isfinite(block).all() and block[:,-1].max()>0 and sign==recipe(spec)
        validation=validate(model,v)
        curve.append(dict(epoch=epoch+1,train=block.mean(0).tolist(),valid=validation,
                          seconds=elapsed+time.perf_counter()-start))
        meta=dict(source=sign,params=net.count(model),steps=k+1,curve=curve,peak=t.cuda.max_memory_allocated())
        print('EPOCH',epoch+1,'motion',round(validation[1],5),'cross',round(validation[2],5),
          'direction',round(validation[4],5),'risk',round(validation[5],5),'seconds',round(curve[-1]['seconds'],1),
          'MiB',meta['peak']//2**20,flush=True)
        if epoch+1==epochs:
            save(f,dict(**meta,weights=model.state_dict()))
            co.write(f.with_suffix('.json'),dict(**meta,sha=co.sha(f)))
            load(spec)
        else:save(resume,dict(**meta,weights=model.state_dict(),opt=opt.state_dict()))
@t.inference_mode()
def checks(m,b):
    m.eval()
    c,x,o,f=[a[:32]for a in b[:4]]
    def check(u,v):t.testing.assert_close(u,v,atol=6.e-5,rtol=5.e-5)
    y,z,r,a=m(c,x,o,f)
    assert all(t.isfinite(v).all()for v in (y,z,r,a))
    altered=o.clone();altered[:,49:,:11]*=-1
    p,z1,r1,_=m(c,x,altered,f)
    check(p[:,:50],y[:,:50]);check(z1[:,0],z[:,0]);check(r1[:,0],r[:,0])
    perm=[0,4,7,5,3,2,6,1]
    _,pred,risk,_=m(c,x,o,f[:,:,perm])
    perm_gap=float(abs(z[:,:,perm]-pred).max())
    check(pred,z[:,:,perm]);check(risk,r[:,:,perm])
    new=f.clone();new[:,:,:,5:]*=-1
    check(z[:,:,:,:5],m(c,x,o,new)[1][:,:,:,:5])
    check(z[:,:,1,:2],z[:,:,3,:2])
    begin=m.initial(c)
    state,v,_,_,_=m.scan(begin,x[:,:32],o[:,:32])
    last,w,_,_,_=m.scan(state,x[:,32:],o[:,32:])
    check(t.cat([v,w],1),y)
    direct=m.scan(state,f[:,0,2])[1];alt=m.forecast(state,f[:,0,2:3])[0][:,0]
    check(direct,alt)
    if isinstance(m,net.EvidenceCell)and m.mode not in ('flat','untyped'):
        held=o[:,0].clone();held[:,12:]=0.
        before,pred,_=m.advance(begin,x[:,0],m.drive(x[:,0]))
        after=m.observe(before,x[:,0],pred,held,m.signal(held))
        check(before[0],after[0]);check(before[3],after[3])
    return dict(split=float(abs(t.cat([v,w],1)-y).max()),shared=float(abs(direct-alt).max()),
        prefix=float(abs(p[:,:50]-y[:,:50]).max()),permutation=perm_gap)
def smoke(mode,level):
    setup(4911,True)
    m=net.model(mode,level).cuda()
    opt=t.optim.AdamW(m.parameters(),lr=.00055,fused=True)
    b=tensor('pilot',True)
    if BATCH<512:b=tuple(v[:BATCH].clone()for v in b)
    start=time.perf_counter()
    run=capture(m,b)
    history=[]
    for i in range(8):
        val=run();g=t.nn.utils.clip_grad_norm_(m.parameters(),2.,foreach=True)
        assert t.isfinite(val).all()and t.isfinite(g)and g>0
        history.append((float(val[0]),float(g)));opt.step()
    print('SMOKE',mode,level,net.count(m),history[-1],t.cuda.max_memory_allocated()//2**20,flush=True)
    t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    report=checks(m,b)
    co.write(D/'reports'/f'pilot_{mode}_{level}.json',dict(source=code(),params=net.count(m),tests=report,
          steps=history,peak=t.cuda.max_memory_allocated(),duration=time.perf_counter()-start))
    print('PASSED',report,flush=True)
if __name__=='__main__':
    co.verify()
    if sys.argv[1]=='smoke':smoke(sys.argv[2],int(sys.argv[3]))
    else:
        spec=(sys.argv[1],*map(int,sys.argv[2:]))
        with (D/'state'/(key(spec)+'.lock')).open('a')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);train(spec)
