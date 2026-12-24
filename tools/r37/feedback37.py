"""P2: closed-loop predictions using only a controller, a target and a visible prefix."""
import sys
from pathlib import Path

import numpy as np
import torch as t

from base37 import D, RUN, SCALE, get, load, save, write, sha, sign, digest_arrays
from draw37 import SET, P2, P1
import bank37 as bank
import laws37 as laws


def read_bank(tag):
    f=bank.path(tag)
    record=get(f.with_suffix('.json'))
    assert record['sha']==sha(f)
    assert record['source']==bank.version()
    return load(f)


def tiles(x,num):
    return x[:,None].expand(len(x),num,*x.shape[1:]).flatten(0,1).contiguous()


def branch_state(state,num):
    return tuple(tiles(v,num)for v in state)


def tensor_bank(x,start=0,end=None):
    return {k:bank.tensor(v[start:end]) for k,v in x.items()}


def legacy(name,seed):
    if name in ('anchor','pooled','map','cloud'):
        return None
    import p1t_train as old
    return old.load((name,28,seed))


def history(model,b):
    if model is None:
        return (b['evidence'][:,-1,:,16],)
    if hasattr(model,'read'):
        return model.read(b['context'],b['coast'],b['rx'],b['evidence'],b['taps'])
    blocks=b['evidence'].size(1)
    m=blocks*8
    state=model.scan(model.initial(b['context']),b['coast'][:,:m],b['rx'][:,:m],
                     b['evidence'],b['taps'])[0]
    for k in range(m,b['rx'].size(1)):
        state,y,_,_=model.autonomous(state,b['coast'][:,k:k+1])
        packet=b['rx'][:,k]
        if hasattr(model,'observe'):
            state=model.observe(state,packet,y[:,0])
        else:
            event=state[2].clone()
            event[:,:3]=packet
            event[:,3]=1.
            state=(state[0],state[1],event,state[3])
    return state


def weights(name,model,state):
    if model is not None:
        if hasattr(model,'forecast_weights'):
            return model.forecast_weights(state)
        return state[0].new_ones((len(state[0]),1))
    w=state[0]
    if name=='anchor':
        w=t.zeros_like(w)
        w[:,0]=1.
    if name=='map':
        w=t.nn.functional.one_hot(w.argmax(1),8).float()
    return w


def multiple(name,model):
    return name=='cloud' or getattr(model,'separate',False)


def one_step(name,model,state,xs,ms,delay,u,scale):
    """Advance one step without observations. u is [N,1] or [N,8] for own-feedback worlds."""
    own=multiple(name,model)
    cmds=u[:,None,None,:] if own else u[:,:,None]
    signal,terminal=bank.roll(xs,ms,delay,cmds)
    natural=signal[:,0,0]
    if model is None:
        y=natural if own else (natural*weights(name,model,state)[:,:,None]).sum(1,keepdim=True)
    elif hasattr(model,'advance_worlds'):
        state,y=model.advance_worlds(state,u/.08,natural/scale)
        y=y*scale
    else:
        feature=t.cat((u/.08,(natural/scale).flatten(1)),1)
        state,y,_,_=model.autonomous(state,feature[:,None])
        y=y*scale
    delayed=t.stack([delay[:,1],u.expand(-1,8)],1)
    return state,terminal[:,0],delayed,y


def closed(name,model,state,xs,ms,delay,packet,refs,coeff,adjust=None):
    """One controller per virtual sensor stream. No model may read the sampled future."""
    separate=multiple(name,model)
    k=8 if separate else 1
    previous=delay[:,1,:k]
    sense=packet[:,None,:].expand(-1,k,-1)
    mem=t.zeros_like(previous)
    scale=xs.new_tensor(SCALE)
    saved=[]
    for j in range(refs.shape[1]):
        corr=0. if adjust is None else adjust[:,j:j+1]
        u,mem=laws.action(sense,refs[:,j:j+1],mem,previous,coeff[:,None],corr)
        state,xs,delay,y=one_step(name,model,state,xs,ms,delay,u,scale)
        sense=laws.quantized(y[...,:3])
        saved.append(t.cat([u[...,None],y],-1))
        previous=u
    return t.stack(saved,2)


def open_wave(name,model,state,plan):
    if model is None:
        y=plan[...,1:].unflatten(-1,(8,6))
        return (y*weights(name,model,state)[:,None,None,:,None]).sum(-2)*plan.new_tensor(SCALE)
    if hasattr(model,'roll_open'):
        return model.roll_open(state,plan)*plan.new_tensor(SCALE)
    return model.forecast(state,plan)[0]*plan.new_tensor(SCALE)


@t.inference_mode()
def infer(name,model,b,ref=None,configs=laws.HELD):
    state=history(model,b)
    forecast=open_wave(name,model,state,b['plans'])
    out={'wave':forecast}
    if ref is not None:
        n=len(forecast)
        a=len(configs)
        copies=branch_state(state,a)
        obs=b['rx'][:,-1]*forecast.new_tensor(SCALE[:3])
        coeff=laws.config(configs,forecast.device)[None].expand(n,-1,-1).reshape(n*a,-1)
        path=closed(name,model,copies,tiles(b['xs'],a),tiles(b['ms'],a),
                    tiles(b['delay'],a),tiles(obs,a),tiles(ref,a),coeff)
        path=path.unflatten(0,(n,a))
        mass=weights(name,model,state)
        if path.shape[2]==1:
            mass=t.ones_like(mass[:,:1])
        out.update(sequence=path,mass=mass)
        assert t.allclose(path[:,:,:,0,0],path[:,:,:1,0,0].expand(-1,-1,path.size(2)),atol=1e-6)
    return out


def reference(tag):
    return laws.references(tag,2*SET[tag][1])


@t.inference_mode()
def test():
    t.set_num_threads(1)
    result=laws.check()
    b=tensor_bank(read_bank('pilot'),0,32)
    r=bank.tensor(reference('pilot')[:32])
    result['causal']={}
    for name in ('anchor','cloud','joint','equal','gru'):
        m=legacy(name,5011)
        a=infer(name,m,b,r)
        alt=dict(b)
        alt['plans']=b['plans']*0.
        rr=r.clone()
        rr[:,15:]*=-1
        z=infer(name,m,alt,rr)
        t.testing.assert_close(a['sequence'][:,:,:,:15],z['sequence'][:,:,:,:15],atol=1e-6,rtol=1e-6)
        state=history(m,b)
        nocmd=b['plans'][:,1,:,0]*.08
        zero=bank.tensor(np.zeros((len(r),4),'f'))
        # Artificial zero-feedback, no slew clipping, so replay must agree with open forecast.
        cfg=t.cat([zero,zero[:,:1]+1.],1)
        q=closed(name,m,state,b['xs'],b['ms'],b['delay'],b['rx'][:,-1],nocmd,cfg)
        mass=weights(name,m,state) if q.shape[1]>1 else q.new_ones((len(r),1))
        rec=(q[:,:,:,1:]*mass[:,:,None,None]).sum(1)
        t.testing.assert_close(rec,a['wave'][:,1],atol=1.5e-4,rtol=1.e-4)
        result['causal'][name]=float(abs(rec-a['wave'][:,1]).max())
    return result


def output(name,seed,tag):
    return D/'forecasts'/f'{name}_{seed}'/(tag+'.npz')


@t.inference_mode()
def predict(name,model,seed,tag,source,batch=256):
    f=output(name,seed,tag)
    stamp=f.with_suffix('.json')
    if stamp.exists():
        rec=get(stamp)
        assert rec['source']==source and rec['sha']==sha(f)
        return rec['sha']
    b=read_bank(tag)
    ref=reference(tag) if tag in P2 else None
    rows=[]
    for start in range(0,len(b['xs']),batch):
        slab=slice(start,start+batch)
        r=bank.tensor(ref[slab]) if ref is not None else None
        a=infer(name,model,tensor_bank(b,start,start+batch),r)
        rows.append({k:v.cpu().numpy() for k,v in a.items()})
    data={k:np.concatenate([x[k]for x in rows])for k in rows[0]}
    for val in data.values():
        assert np.isfinite(val).all()
        if tag=='future':
            np.testing.assert_allclose(val[::2],val[1::2],atol=3e-5,rtol=3e-5)
    save(f,**data)
    write(stamp,dict(sha=sha(f),source=source,bank=sha(bank.path(tag)),
                     reference=digest_arrays(ref) if ref is not None else None))
    print('locked',name,seed,tag,flush=True)
    return sha(f)


def run_old(name,seed):
    t.set_num_threads(1)
    model=legacy(name,seed)
    src=sign(__file__,laws.__file__,bank.__file__)
    if model is not None:
        src['weights']=sha(RUN/'p1t'/'models'/f'{name}_28_{seed}.pt')
    files={tag:predict(name,model,seed,tag,src) for tag in [*P2,*P1]}
    write(D/'meta'/f'locked_{name}_{seed}.json',dict(files=files,source=src))


if __name__=='__main__':
    if sys.argv[1]=='test':
        v=test()
        write(D/'results'/'closed_test.json',v)
        print(v)
    else:
        run_old(sys.argv[1],int(sys.argv[2]))
