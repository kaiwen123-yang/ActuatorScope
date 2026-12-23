"""D57 P1K/L single deterministic job spec, checkpoint receipts and pilot diagnostics."""
import torch as t
from torch.nn import functional as F
import numpy as np
import json,sys,time,math,os,fcntl
from pathlib import Path
import p1k_data as data
import p1l as net
from p1m import co,D
BS=256
SEEDS=(4611,4612,4613)
def key(mode,level,blocks,steps,seed):
    return f'{mode}_{level}_{blocks}_{steps}_{seed}'
def path(spec):
    return D/'models'/(key(*spec)+'.pt')
def signature(spec):
    return dict(spec=list(spec),batch=BS,code=[co.sha(__file__),co.sha(net.__file__),*data.sign()],
                data=co.sha(D/'state'/'pack.json'))
def load(spec,device='cuda'):
    dest=path(spec)
    rec=json.loads(dest.with_suffix('.json').read_text())
    assert rec['sig']==signature(spec) and rec['sha']==co.sha(dest)
    q=t.load(dest,map_location=device,weights_only=True)
    assert q['sig']==rec['sig'] and q['step']==spec[3] and q['curve']==rec['curve']
    model=net.model(*spec[:2]).to(device);model.load_state_dict(q['model'])
    assert net.parameter_count(model)==rec['params']
    return model.eval()
def setup(seed):
    t.set_num_threads(1);t.manual_seed(seed)
    t.backends.mha.set_fastpath_enabled(False)
    t.backends.cuda.matmul.allow_tf32=True
    t.cuda.set_per_process_memory_fraction(float(os.getenv('JO_MEM','.135')))
def inputs(tags):
    packs=[data.read(tag)for tag in tags]
    return tuple(t.from_numpy(np.concatenate(a,0)).cuda()for a in zip(*packs))
def loss(y,z):
    # Train in mrad units for 3x10 action effects. Absolute trajectory term normalizes other outputs.
    d=(y-z).float()
    eff=80.*(d[:,1:,:,3]-d[:,:1,:,3])
    angle=(eff.square().mean((1,2))+.0001).sqrt().mean()
    total=angle+.32*80.*d[...,3].abs().mean()+1.4*d.abs().mean()
    return total,t.stack([total.detach(),angle.detach()])
def prime(model,sub):
    def kernel():
        model.zero_grad(set_to_none=True)
        with t.autocast('cuda',dtype=t.bfloat16):y=model(*sub[:3])
        q,r=loss(y,sub[3]);q.backward()
        return r
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(3):kernel()
    t.cuda.current_stream().wait_stream(stream)
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph,stream=stream):
        metrics=kernel()
    # Capture does not constitute an optimizer step.
    def replay():
        graph.replay()
        return metrics.clone()
    return replay
@t.no_grad()
def evaluate(model,valid):
    model.eval()
    out=t.cat([model(*row)for row in zip(*(col.split(128)for col in valid[:3]))])
    d=out-valid[3]
    assert t.isfinite(out).all()
    q=80*(d[:,1:,:,3]-d[:,:1,:,3])
    model.train()
    return dict(angle=q.square().mean((1,2)).sqrt().mean().item(),loss=loss(out,valid[3])[0].item())
def save(f,q):
    g=f.with_suffix(f'.{os.getpid()}.part')
    t.save(q,g);g.replace(f)
def train(spec):
    mode,level,blocks,steps,seed=spec
    assert seed in SEEDS and mode in net.MODES and blocks in (1,4,16,64)
    assert steps%256==0
    setup(seed);name=key(*spec)
    dest=path(spec);resume=D/'resumes'/dest.name
    if dest.with_suffix('.json').exists():load(spec);return
    start=time.perf_counter()
    sig=signature(spec)
    box=json.loads((D/'state'/'pack.json').read_text())
    assert box['sig']==data.sign()
    for tag in (*data.TRAIN[:blocks],'valid'):
        assert box['files'][tag]==json.loads(data.path(tag).with_suffix('.json').read_text())['sha']
    batch=inputs(data.TRAIN[:blocks]);valid=inputs(['valid'])
    model=net.model(mode,level).cuda().train()
    params=net.parameter_count(model)
    opt=t.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.012,fused=True)
    gen=t.Generator(device='cuda').manual_seed(seed+330000)
    first=0;history=[];elapsed=0
    if resume.exists():
        ck=t.load(resume,map_location='cuda',weights_only=True)
        assert ck['sig']==sig
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['opt'])
        gen.set_state(ck['rng'].cpu());first=ck['step'];history=ck['curve'];elapsed=ck['elapsed']
        del ck
    sub=tuple(x[:BS].clone()for x in batch)
    replay=prime(model,sub)
    print('START',name,params,round(time.perf_counter()-start,2),first,flush=True)
    accum=[];tick=time.perf_counter()
    for k in range(first,steps):
        ids=t.randint(len(batch[0]),(BS,),generator=gen,device='cuda')
        for src,dst in zip(batch,sub):t.index_select(src,0,ids,out=dst)
        opt.param_groups[0]['lr']=.00065*min((k+1)/128,1.)*(.08+.46*(1+math.cos(math.pi*k/steps)))
        vals=replay()
        gn=t.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
        opt.step()
        accum.append(t.cat([vals,gn[None]]))
        if (k+1)%256:continue
        a=t.stack(accum);accum=[]
        assert t.isfinite(a).all()and a[:,2].max()>0
        score=evaluate(model,valid)
        rec=dict(step=k+1,train=a.mean(0).tolist(),valid=score,seconds=elapsed+time.perf_counter()-tick)
        history.append(rec)
        assert signature(spec)==sig
        meta=dict(sig=sig,params=params,curve=history,step=k+1,elapsed=rec['seconds'],
                  peak=t.cuda.max_memory_allocated(),reserved=t.cuda.max_memory_reserved())
        print('CHECK',name,k+1,score,round(rec['seconds'],2),round(meta['peak']/2**20),flush=True)
        if k+1==steps:
            save(dest,dict(**meta,model=model.state_dict()))
            co.write(dest.with_suffix('.json'),dict(**meta,sha=co.sha(dest)))
            load(spec)
        else:
            save(resume,dict(**meta,model=model.state_dict(),opt=opt.state_dict(),rng=gen.get_state()))
def smoke():
    setup(4611)
    pack=inputs(['t00'])
    # Hide invalid inputs before forming ANY network feature.
    h=np.ones((2,48,3),'f');h[:,4:7]=0
    view=dict(rx=h.copy(),valid=h,commands=np.zeros((2,48),'f'))
    x=data.past(view);view['rx'][:,4:7]=np.nan
    np.testing.assert_array_equal(x,data.past(view))
    result={}
    for mode in net.MODES:
        t.cuda.reset_peak_memory_stats()
        model=net.model(mode,2).cuda().train()
        sub=tuple(x[:BS].clone()for x in pack)
        opt=t.optim.AdamW(model.parameters(),lr=.00065,fused=True)
        run=prime(model,sub)
        history=[]
        for i in range(6):
            v=run()
            g=t.nn.utils.clip_grad_norm_(model.parameters(),1.)
            assert t.isfinite(g)and g>0 and t.isfinite(v).all()
            opt.step();history.append([float(g),float(v[0])])
        with t.no_grad():
            model.eval()
            x,c,f=[q[:24]for q in sub[:3]]
            y=model(x,c,f);order=[3,1,0,2]
            assert t.isfinite(y).all()
            t.testing.assert_close(model(x,c,f[:,order]),y[:,order],atol=2e-5,rtol=2e-5)
            alt=f.clone();alt[:,:,6:]*=-1
            t.testing.assert_close(model(x,c,alt)[:,:,:6],y[:,:,:6],atol=2e-5,rtol=2e-5)
            t.testing.assert_close(y[:,1,:2],y[:,3,:2],atol=2e-5,rtol=2e-5)
            if mode in ('cold','rawgru','rawattn'):
                alt=f.clone();alt[...,1:]=0
                t.testing.assert_close(model(x,c*0,alt),y)
            if mode=='joint':
                tape=model.tape
                memory=tape.history(x[:,:1])
                for i in range(1,48):memory=tape.update(memory,x[:,i])
                for a,b in zip(tape.history(x),memory):t.testing.assert_close(a,b,atol=3e-5,rtol=1e-5)
            result[mode]=dict(params=net.parameter_count(model),grad_loss=history,peak=t.cuda.max_memory_allocated())
            print('PASS',mode,result[mode]['params'],history[-1],result[mode]['peak'],flush=True)
        del run,opt,model
    co.write(D/'reports'/'checks.json',dict(sig=signature(('joint',2,16,0,4611)),result=result))
if __name__=='__main__':
    co.verify()
    if sys.argv[1]=='smoke':smoke()
    else:
        spec=(sys.argv[1],*map(int,sys.argv[2:]))
        with (D/'state'/(key(*spec)+'.lock')).open('a')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            train(spec)
