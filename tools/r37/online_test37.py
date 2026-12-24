"""Cross-engine check on exactly the same simulated visible prefixes, without hidden labels."""
import sys
import time
import numpy as np
import torch as t

from base37 import D,get,load,save,sha,write,sign,rms
import online37 as online
import fresh_predict37 as gpu
import joint37 as joint
import mpc37 as ctrl
import draw37 as draw
import task37 as task
from fresh37 import LAWS,bank,law

OUT=D/'online'
N=8
AGES=tuple(range(153,161))


def visible():
    raw=task.public('pilot')
    plans=draw.library(3700092,len(raw['cmd'])//2)
    return {**{k:v[:N]for k,v in raw.items()if k.startswith('fit_') or k in ('cmd','packet','ref')},
            'open':plans[:N]}


def timer():
    return time.perf_counter()


@t.inference_mode()
def reference(name,seed):
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    model=gpu.network(name,seed)
    v=visible()
    rows=[]
    for age in AGES:
        data=dict(v,cmd=v['cmd'][:,:age],packet=v['packet'][:,:age])
        initial=gpu.observer(name,model,data,slice(None))
        y=initial.plan_inputs(v['open'])
        ref=bank.tensor(v['ref'])
        coeff=law.config(LAWS,'cuda')[None].expand(N,-1,-1)
        pred,w=initial.preview_custom(ref,coeff)
        forecast=(pred*w[:,None,:,None,None]).sum(2)
        mid=ref[:,:10]
        shape=ctrl.plan(initial,mid)
        retain,residual,_=joint.plan(initial,mid,'retain_dense',t.zeros_like(mid))
        offset=joint.proposals(ctrl.base_action(initial,mid),mid,t.zeros_like(mid))
        paths,other=initial.preview(mid,offset)
        dense=initial.burden(paths)
        rows.append(dict(known=y,law=forecast,weights=w,shape=shape,retain=retain,
                         dense=dense,tail=residual[:,1:]))
    file=OUT/f'{name}_{seed}_reference.npz'
    vals={k:t.stack([v[k]for v in rows]).cpu().numpy()for k in rows[0]}
    assert all(np.isfinite(v).all()for v in vals.values())
    save(file,**vals)
    write(file.with_suffix('.json'),dict(source=gpu.signature(name,seed),sha=sha(file)))


def quadrature_check(snap,y,dense):
    from interval_test37 import independent
    k,h=y.size(1),y.size(3)
    x,delay=snap.copies(k)
    raw=y[0].reshape(k,2,8,h,7).numpy()
    u=np.ascontiguousarray(raw[...,0].transpose(0,3,1,2))
    base=np.stack([snap.physical(x,delay,u[:,j])for j in range(h)],1)
    offsets=raw[...,5:7].transpose(0,3,1,2,4)-base[...,4:6]
    value=independent(snap.xs,snap.models,np.repeat(snap.delay.numpy(),2,0),
                      u.transpose(2,0,1,3),offsets.transpose(2,0,1,3,4),4)
    delta=(value-value[:,:1]).max(3)
    expected=(delta*snap.mass[0].numpy()[:,None,:,None]).sum((0,2))
    np.testing.assert_allclose(dense,expected,atol=.0003,rtol=.0005)
    return float(abs(dense-expected).max())


@t.inference_mode()
def evaluate(name,seed,revision=False):
    origin=sign(__file__,online.__file__,online.api.__file__)
    folder=OUT/'recomputed' if revision else OUT
    quadrature=[]
    assert not t.cuda.is_available()
    network=online.estimators(seed,composed=name=='composed')
    f=OUT/f'{name}_{seed}_reference.npz'
    rec=get(f.with_suffix('.json'))
    assert sha(f)==rec['sha'] and rec['source']==gpu.signature(name,seed)
    ref=load(f)
    data=visible()
    output=[]
    for idx in range(N):
        u,z=data['cmd'][idx],data['packet'][idx]
        cal={k[4:]:v[idx:idx+1] for k,v in data.items()if k.startswith('fit_')}
        unit=online.Online(network,u[:48],z[:48],cal)
        target=data['ref'][idx]
        for j in range(48,len(u)):
            unit.observe(u[j],z[j])
            if j+1 not in AGES:
                continue
            a=AGES.index(j+1)
            toc=timer()
            snap=unit.snapshot()
            state_ms=1000*(timer()-toc)
            plans=data['open'][idx]
            opened=snap.forecast(plans)
            feedback=snap.feedback(target,LAWS)
            before=timer()
            shape=snap.recommend(target[:10],'shape')
            shape_ms=1000*(timer()-before)
            before=timer()
            retained=snap.recommend(target[:10],'retain_dense')
            dense_ms=1000*(timer()-before)
            again=snap.forecast(plans)
            np.testing.assert_array_equal(again.response,opened.response)
            np.testing.assert_array_equal(again.weights,feedback.weights)
            np.testing.assert_allclose(opened.weights.sum(),1.,atol=2.e-6)
            r=online.tensor(target[:10])[None]
            proposals=joint.proposals(ctrl.base_action(snap,r),r,t.zeros_like(r))
            y,_=snap.preview(r,proposals)
            dense=snap.burden(y)[0].numpy()
            if idx==0:
                quadrature.append(quadrature_check(snap,y,dense))
            motion=ref['law'][a,idx]
            command=(feedback.commands*feedback.weights[None,:,None]).sum(1)
            assert np.max(np.abs(command[:,0]-motion[:,0,0]))<1.e-6
            assert np.max(np.abs(1000*(opened.mean[...,3]-ref['known'][a,idx,:, :,3])))<.01
            assert np.isfinite(dense).all()and np.max(abs(dense[0]))==0.
            row=dict(history=idx,age=a+1,known_mrad=float(1000*rms(
                    opened.mean[...,3]-ref['known'][a,idx,:,:,3],(0,1))),
                 q_mrad=float(1000*rms(feedback.mean[...,3]-motion[...,4],(0,1))),
                 different_laws=int((np.abs(command-motion[...,0])>1.e-6).any(-1).sum()),
                 weight=float(abs(snap.weights-ref['weights'][a,idx]).max()),
                 shape_mrad=float(1000*abs(shape.command_rad-ref['shape'][a,idx,0])),
                 retain_mrad=float(1000*abs(retained.command_rad-ref['retain'][a,idx,0])),
                 dense_A=float(abs(dense[:,:2]-ref['dense'][a,idx,:,:2]).max()),
                 dense_Nm=float(abs(dense[:,2:]-ref['dense'][a,idx,:,2:]).max()),
                 state_ms=state_ms,shape_ms=shape_ms,retain_ms=dense_ms)
            output.append(row)
        # The snapshot must be usable after the live observer has moved on.
        first=unit.snapshot()
        v=first.forecast(plans)
        unit.observe(float(u[-1]),z[-1])
        np.testing.assert_array_equal(v.response,first.forecast(plans).response)
        print('history',idx,'verified',flush=True)
    desc=dict(version=name,seed=seed,histories=N,cuts=len(output),
         different_laws=sum(r['different_laws']for r in output),
         source=origin,reference=sha(f),independent_max=max(quadrature),independent_cuts=len(quadrature))
    for key in ('known_mrad','q_mrad','shape_mrad','retain_mrad','weight','dense_A','dense_Nm',
                'state_ms','shape_ms','retain_ms'):
        values=np.array([r[key]for r in output])
        desc[key]=dict(max=float(values.max()),mean=float(values.mean()),
                       median=float(np.median(values)),above20=int((values>20.).sum())if key.endswith('_ms')else None)
    assert sign(__file__,online.__file__,online.api.__file__)==origin
    write(folder/f'{name}_{seed}_rows.json',output)
    write(folder/f'{name}_{seed}_cpu.json',desc)
    print(name,seed,desc,flush=True)


if __name__=='__main__':
    t.set_num_threads(1)
    if sys.argv[1]=='gpu':
        reference(sys.argv[2],int(sys.argv[3]))
    else:
        evaluate(sys.argv[2],int(sys.argv[3]),sys.argv[1]=='redo')
