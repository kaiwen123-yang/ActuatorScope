"""Whole-parent epochs, joint observation/forecast gradients and causal checks."""
from pathlib import Path
import sys,fcntl,math,time,json,os
import numpy as np, torch as t
import p1r_net as net
import p1r_filter as filt
import p1r_data as data
from p1r_data import co,D,TRAIN
SEEDS=(4811,4812,4813)
BATCH=512
def key(s):return '_'.join(map(str,s))
def path(s):return D/'models'/(key(s)+'.pt')
def signature():
    return [co.sha(__file__),co.sha(net.__file__),co.sha(D/'state'/'packed.json'),*filt.signature()]
def setup(seed):
    t.manual_seed(seed);t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=True
    t.cuda.set_per_process_memory_fraction(float(os.getenv('R_MEM','.144')))
def dataset(tags,active=True):
    rows=[filt.get(k,active)for k in tags]
    return tuple(t.from_numpy(np.concatenate(r)).cuda()for r in zip(*rows))
def perm(n,seed,epoch):
    seq=np.random.default_rng([seed,epoch,722]).permutation(n//2)
    ids=(2*seq[:,None]+np.arange(2)).reshape(-1,BATCH)
    assert np.array_equal(np.sort(ids.ravel()),np.arange(n))
    return t.from_numpy(ids).cuda()
def save(f,v):
    tmp=f.with_suffix(f'.part{os.getpid()}');t.save(v,tmp);tmp.replace(f)
def recipe(s):
    return dict(source=signature(),spec=list(s),batch=BATCH,
                plan=co.sha(co.TOP/'experiments/r36/p1r_train.md'))
def receipt(s):
    f=path(s);r=json.loads(f.with_suffix('.json').read_text())
    assert r['recipe']==recipe(s)and r['sha']==co.sha(f)
    assert len(r['history'])==s[2] and r['steps']==s[2]*len(TRAIN)*4096//BATCH
    return r
def load(s,device='cuda'):
    r=receipt(s);x=t.load(path(s),map_location=device,weights_only=True)
    assert r['history']==x['history']and r['recipe']==x['recipe']
    model=net.model(*s[:2]).to(device);model.load_state_dict(x['weights'])
    return model.eval()
def capture(model,row):
    def step():
        model.zero_grad(set_to_none=True)
        with t.autocast('cuda',dtype=t.bfloat16):
            past,future=model(*row[:4])
        loss,report=net.loss(model.mode,past,future,*row[4:],row[3][...,1:7])
        loss.backward()
        return report
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(2):step()
    t.cuda.current_stream().wait_stream(stream)
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph,stream=stream):result=step()
    def run():
        graph.replay()
        return result.clone()
    return run
@t.no_grad()
def evaluate(model,row):
    model.eval()
    ys=[];zs=[]
    for values in zip(*(a.split(256) for a in row[:4])):
        y,z=model(*values)
        ys.append(y);zs.append(z)
    out=net.loss(model.mode,t.cat(ys),t.cat(zs),*row[4:],row[3][...,1:7])[1]
    assert t.isfinite(out).all()
    model.train()
    return out.cpu().tolist()
def train(spec):
    mode,level,epochs,seed=spec
    assert seed in SEEDS and mode in net.MODES and level in (0,1)and epochs in (12,16,24)
    setup(seed)
    if path(spec).with_suffix('.json').exists():load(spec);return
    sig=recipe(spec);pack=json.loads((D/'state'/'packed.json').read_text())
    assert pack['source']==filt.signature()
    active=mode!='fixed'
    for tag in (*TRAIN,'valid'):
        file=filt.path(tag,active)
        assert pack['files'][file.name]==json.loads(file.with_suffix('.json').read_text())['hash']
    x=dataset(TRAIN,active);valid=dataset(['valid'],active)
    count=len(x[0]);assert count==65536
    steps=count//BATCH*epochs
    model=net.model(mode,level).train().cuda()
    opt=t.optim.AdamW(model.parameters(),lr=.00068,fused=True,weight_decay=.012)
    resume=D/'resume'/path(spec).name
    elapsed=0;history=[]
    if resume.exists():
        a=t.load(resume,map_location='cuda',weights_only=True)
        assert a['recipe']==sig
        model.load_state_dict(a['weights']);opt.load_state_dict(a['opt']);history=a['history']
        elapsed=history[-1]['seconds'];del a
    row=tuple(v[:BATCH].clone()for v in x)
    step=capture(model,row)
    tic=time.perf_counter()
    print('START',key(spec),net.params(model),len(history),flush=True)
    for epoch in range(len(history),epochs):
        batches=[]
        for i,index in enumerate(perm(count,seed,epoch).unbind()):
            k=epoch*(count//BATCH)+i
            for src,dst in zip(x,row):t.index_select(src,0,index,out=dst)
            opt.param_groups[0]['lr']=.00068*min(1.,(k+1)/96)*(.07+.465*(1+math.cos(math.pi*k/steps)))
            stats=step();grad=t.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
            opt.step();batches.append(t.cat([stats,grad[None]]))
        scores=t.stack(batches)
        assert t.isfinite(scores).all() and scores[:,-1].max()>0 and sig==recipe(spec)
        val=evaluate(model,valid)
        history.append(dict(epoch=epoch+1,train=scores.mean(0).cpu().tolist(),valid=val,
                            seconds=elapsed+time.perf_counter()-tic))
        meta=dict(recipe=sig,params=net.params(model),steps=k+1,history=history,peak=t.cuda.max_memory_allocated())
        print('EPOCH',epoch+1,'valid',round(val[1],5),'effect',round(val[2],5),
            'seconds',round(history[-1]['seconds'],2),'peakMiB',meta['peak']//2**20,flush=True)
        if epoch+1<epochs:
            save(resume,dict(**meta,weights=model.state_dict(),opt=opt.state_dict()))
        else:
            f=path(spec);save(f,dict(**meta,weights=model.state_dict()))
            co.write(f.with_suffix('.json'),dict(**meta,sha=co.sha(f)))
            load(spec)
@t.inference_mode()
def checks(model,row):
    model.eval()
    c,x,o,f=[k[:32]for k in row[:4]]
    def close(a,b):t.testing.assert_close(a,b,atol=.00015,rtol=.00015)
    y,z=model(c,x,o,f)
    assert t.isfinite(y).all() and t.isfinite(z).all()
    # Changing a report cannot alter its own forecast, nor any prior intervention.
    modified=o.clone();modified[:,51:]*=-1.
    yy,zz=model(c,x,modified,f)
    close(yy[:,:52],y[:,:52]);close(zz[:,0],z[:,0])
    shifted=f.clone();shifted[:,:,:,5:]*=-1.
    close(model(c,x,o,shifted)[1][:,:,:,:5],z[:,:,:,:5])
    order=[2,0,3,1]
    close(model(c,x,o,f[:,:,order])[1],z[:,:,order])
    close(z[:,:,1,:2],z[:,:,3,:2])
    start=model.initial(c)
    state,history,_=model.scan(start,x[:,:32],o[:,:32])
    # A no-feedback continuation is exactly the same dynamical transition as a forecast.
    candidate=f[:,0]
    _,synth,_=model.scan(state,candidate[:,0])
    one=model.forecast(state,candidate[:,:1])[:,0]
    close(one,synth)
    closed,rest,_=model.scan(state,x[:,32:],o[:,32:])
    close(t.cat([history,rest],1),y)
    assert all(t.isfinite(a).all()for a in closed)
    return dict(prefix=float((yy[:,:52]-y[:,:52]).abs().max()),shared=float((one-synth).abs().max()),
                split=float((t.cat([history,rest],1)-y).abs().max()))
def smoke(mode,level):
    setup(4811)
    x=dataset(['pilot'],mode!='fixed')
    model=net.model(mode,level).train().cuda()
    opt=t.optim.AdamW(model.parameters(),lr=.00068,fused=True)
    tic=time.perf_counter()
    run=capture(model,x)
    print('CAPTURE',mode,level,net.params(model),time.perf_counter()-tic,flush=True)
    hist=[]
    for _ in range(6):
        score=run();g=t.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
        opt.step()
        assert t.isfinite(score).all()and t.isfinite(g)and g>0
        hist.append([score[0].item(),g.item()])
    result=checks(model,x)
    co.write(D/'reports'/f'pilot_{mode}_{level}.json',dict(source=signature(),model=mode,level=level,
        size=net.params(model),check=result,peak=t.cuda.max_memory_allocated(),history=hist))
    print('PASS',result,hist[-1],t.cuda.max_memory_allocated()//2**20,flush=True)
if __name__=='__main__':
    co.verify()
    if sys.argv[1]=='smoke':smoke(sys.argv[2],int(sys.argv[3]))
    else:
        spec=(sys.argv[1],*map(int,sys.argv[2:]))
        with (D/'state'/(key(spec)+'.lock')).open('a')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            train(spec)
