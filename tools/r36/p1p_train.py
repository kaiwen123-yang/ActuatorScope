"""P1P deterministic whole-quartet epochs and isolated optimization jobs."""
from pathlib import Path
import os,sys,json,math,time,fcntl
import numpy as np
import torch as t
import p1p_net as net
import p1p_data as data
import p1p_pack as pack
from p1p_data import D,co
BS=1024
SEEDS=(4711,4712,4713)
REG=co.TOP/'experiments/r36/p1p_train.md'
def name(spec):return '_'.join(map(str,spec))
def dest(spec):return D/'models'/(name(spec)+'.pt')
def tags(family):
    return {'rich':data.TRAIN,'half':data.TRAIN[:16],'ordinary':data.ORIGINAL}[family]
def count(spec):return len(tags(spec[2]))*data.BLOCK
def code():return [co.sha(__file__),co.sha(net.__file__),co.sha(net.old.__file__),*pack.sign()]
def sig(spec):
    return dict(code=code(),spec=list(spec),batch=BS,pack=co.sha(D/'state'/'packed.json'),plan=co.sha(REG))
def receipt(spec):
    f=dest(spec);a=json.loads(f.with_suffix('.json').read_text())
    assert a['sig']==sig(spec) and a['sha']==co.sha(f) and len(a['curve'])==spec[3]
    assert a['seen']==count(spec)*spec[3] and a['steps']*BS==a['seen']
    return a
def load(spec,device='cuda'):
    r=receipt(spec)
    q=t.load(dest(spec),map_location=device,weights_only=True)
    assert q['sig']==r['sig'] and q['curve']==r['curve']
    m=net.model(*spec[:2]).to(device)
    m.load_state_dict(q['weights'])
    return m.eval()
def setup(seed):
    t.set_num_threads(1);t.manual_seed(seed)
    t.backends.cuda.matmul.allow_tf32=True
    t.backends.mha.set_fastpath_enabled(False)
    t.cuda.set_per_process_memory_fraction(float(os.getenv('P1P_MEM','.142')))
def tensors(tags):
    data=[pack.load(k)for k in tags]
    return tuple(t.from_numpy(np.concatenate(block)).cuda()for block in zip(*data))
def effect(err):
    return 80.*(err[:,1:,:,3]-err[:,:1,:,3])
def norm(e):return (e.square().mean((-2,-1))+1.e-4).sqrt()
def loss(y,truth,ref,paired,mode):
    z=y-truth
    e=effect(z);nom=effect(ref-truth)
    rms=norm(e)
    # Excess risk is evaluated on the physical signal, after autonomous propagation.
    harm=t.relu(rms-norm(nom))
    q=e.reshape(-1,4,3,10)
    diff=q[:,1::2]-q[:,::2]
    w=paired.reshape(-1,4)[:,0]
    pair=((norm(diff).mean(1)+.5*norm(diff[:,0]-diff[:,1]))*w).sum()/w.sum().clamp(min=1.)
    raw=rms.mean()+.32*80.*z[...,3].abs().mean()+1.4*z.abs().mean()
    obj=raw+.22*harm.mean()+(.0 if mode=='unpaired'else .24)*pair
    return obj,t.stack([obj.detach(),rms.mean().detach(),harm.mean().detach(),pair.detach()])
def capture(model,items):
    def step():
        model.zero_grad(set_to_none=True)
        with t.autocast('cuda',dtype=t.bfloat16):
            out=model(*items[:3])
        value,metrics=loss(out,items[3],items[2][...,1:],items[4],model.mode)
        value.backward()
        return metrics
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(3):step()
    t.cuda.current_stream().wait_stream(stream)
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph,stream=stream):r=step()
    def run():
        graph.replay()
        return r.clone()
    return run
@t.no_grad()
def validate(m,a):
    m.eval()
    y=t.cat([m(*q)for q in zip(*(v.split(256)for v in a[:3]))])
    assert t.isfinite(y).all()
    scores=loss(y,a[3],a[2][...,1:],a[4],m.mode)[1]
    assert t.isfinite(scores).all()
    m.train()
    return scores.tolist()
def permutation(n,seed,epoch):
    # A different certified permutation of the full population per epoch, paired cases stay together.
    r=np.random.default_rng([397000,seed,epoch])
    ids=(4*r.permutation(n//4)[:,None]+np.arange(4)).ravel()
    assert n%BS==0 and np.array_equal(np.bincount(ids,minlength=n),np.ones(n,dtype=int))
    return t.from_numpy(ids.reshape(-1,BS)).cuda()
def save(f,value):
    tmp=f.with_suffix(f'.{os.getpid()}.part');t.save(value,tmp);tmp.replace(f)
def train(spec):
    mode,lev,family,epochs,seed=spec
    assert seed in SEEDS and epochs in (24,48) and mode in net.MODES
    setup(seed);f=dest(spec)
    if f.with_suffix('.json').exists():load(spec);return
    sign=sig(spec)
    dataset=json.loads((D/'state'/'packed.json').read_text())
    assert dataset['sig']==pack.sign()
    for tag in (*tags(family),'valid'):
        assert dataset['files'][tag]==json.loads(pack.file(tag).with_suffix('.json').read_text())['sha']
    trainset=tensors(tags(family));valid=tensors(['valid'])
    model=net.model(mode,lev).cuda().train()
    size=net.old.parameter_count(model)
    opt=t.optim.AdamW(model.parameters(),lr=.00055,weight_decay=.01,fused=True)
    resume=D/'resume'/f.name
    hist=[];elapsed=0.
    if resume.exists():
        q=t.load(resume,map_location='cuda',weights_only=True)
        assert q['sig']==sign
        model.load_state_dict(q['weights']);opt.load_state_dict(q['opt']);hist=q['curve'];elapsed=hist[-1]['seconds']
        del q
    n=count(spec);steps=n*epochs//BS
    assert len(trainset[0])==n
    items=tuple(v[:BS].clone() for v in trainset)
    run=capture(model,items)
    start=time.monotonic()
    print('START',name(spec),size,n,epochs,len(hist),flush=True)
    for epoch in range(len(hist),epochs):
        readings=[]
        for i,index in enumerate(permutation(n,seed,epoch).unbind()):
            k=epoch*(n//BS)+i
            for a,b in zip(trainset,items):t.index_select(a,0,index,out=b)
            opt.param_groups[0]['lr']=.00055*min(1.,(k+1)/192)*(.05+.475*(1.+math.cos(math.pi*k/steps)))
            metrics=run()
            grad=t.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
            opt.step()
            readings.append(t.cat([metrics,grad[None]]))
        batch=t.stack(readings)
        assert t.isfinite(batch).all()and batch[:,4].max()>0.
        scores=validate(model,valid)
        hist.append(dict(epoch=epoch+1,train=batch.mean(0).tolist(),valid=scores,
                         seconds=elapsed+time.monotonic()-start))
        assert sig(spec)==sign
        print('EPOCH',epoch+1,'train',round(hist[-1]['train'][1],5),'valid',round(scores[1],5),
              'seconds',round(hist[-1]['seconds'],2),'peakMiB',t.cuda.max_memory_allocated()//2**20,flush=True)
        row=dict(sig=sign,curve=hist,params=size,seen=n*(epoch+1),steps=n*(epoch+1)//BS,peak=t.cuda.max_memory_allocated())
        if epoch+1==epochs:
            save(f,dict(**row,weights=model.state_dict()))
            co.write(f.with_suffix('.json'),dict(**row,sha=co.sha(f)))
            load(spec)
        elif (epoch+1)%4==0:
            save(resume,dict(**row,opt=opt.state_dict(),weights=model.state_dict()))
def smoke():
    setup(4711)
    data0=tensors(['x00'])
    records={}
    for mode in net.MODES:
        t.cuda.reset_peak_memory_stats()
        model=net.model(mode,1).cuda()
        opt=t.optim.AdamW(model.parameters(),lr=.00055,fused=True)
        items=tuple(a[:BS].clone()for a in data0)
        run=capture(model,items)
        arr=[]
        for ii in range(5):
            ids=permutation(len(data0[0]),4711,ii)[0]
            for a,b in zip(data0,items):t.index_select(a,0,ids,out=b)
            v=run()
            g=t.nn.utils.clip_grad_norm_(model.parameters(),1.)
            assert t.isfinite(v).all()and t.isfinite(g)and g>0
            arr.append([v[0].item(),g.item()]);opt.step()
        model.eval()
        with t.no_grad():
            x,c,u=[v[:32]for v in items[:3]]
            out=model(x,c,u)
            order=[3,2,0,1];alt=u.clone();alt[:,:,4:]*=-2
            def check(a,b):t.testing.assert_close(a,b,atol=.0001,rtol=.0001)
            check(out[:,:,:4],model(x,c,alt)[:,:,:4])
            check(out[:,order],model(x,c,u[:,order]))
            check(out[:,1,:2],out[:,3,:2])
            if mode=='port':
                cc=c.clone();cc[:,9]=0.
                check(model(x,cc,u),u[...,1:])
            if mode=='nohold':
                x2=x.clone();x2[:,:,10:]*=-3
                check(model(x2,c,u),out)
        records[mode]=dict(params=net.old.parameter_count(model),steps=arr,peak=t.cuda.max_memory_allocated())
        print('PASS',mode,records[mode]['params'],arr[-1],records[mode]['peak']//2**20,flush=True)
        del run,opt,model
    co.write(D/'reports'/'pilot.json',dict(source=code(),models=records))
if __name__=='__main__':
    co.verify()
    if sys.argv[1]=='smoke':smoke()
    else:
        spec=(sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
        with (D/'state'/(name(spec)+'.lock')).open('a')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            train(spec)
