"""Lock P1 and P2 predictions. This module never loads any independent execution labels."""
import time
import sys
import numpy as np
import torch as t

from base37 import D,TOP,SEEDS,get,load,write,save,sha,sign
import moment_train37 as mt
import moment37 as model
import fitcredit37 as tune
import query_fit37 as query
import joint37 as joint
import feedback37 as fb
import mpc37 as ctrl
import bank37 as bank
import fresh37 as data
from fresh37 import ROOT

METHODS={'cloud':(0,),'equal':(5011,5012,5013),
         **{k:SEEDS for k in ('gru37','direct37','port','portclosed','gruclosed',
                             'full',*model.VERSIONS,'composed')}}
assert len(METHODS)==14
DOUBLE=('full','composed')


def network(name,seed):
    if name in model.VERSIONS:
        return mt.fetch(name,seed)
    if name in DOUBLE:
        base=query.acquire('full',seed)
        return base,mt.fetch('moment',seed) if name=='composed'else None
    if name in ('portclosed','gruclosed'):
        return tune.load('port' if name=='portclosed'else'gru37',seed,'closed')
    return ctrl.loadnet(name,seed)


def signature(name,seed):
    src=sign(__file__,data.__file__,model.__file__,joint.__file__,fb.__file__,ctrl.__file__,
             query.q.__file__,joint.query.first.__file__,query.q.cad.__file__,
             model.base.__file__,bank.__file__,data.law.__file__)
    if name=='equal':
        src['equal']=sha(D.parent/'p1t'/'models'/f'equal_28_{seed}.pt')
    elif name in ('portclosed','gruclosed'):
        k='port' if name=='portclosed'else 'gru37'
        src['closed']=sha(tune.OUT/(tune.c.key(k,seed,'closed')+'.pt'))
    elif name!='cloud':
        k=name if name in ('gru37','direct37')else 'port'
        src['posterior']=sha(mt.tr.LOGS/(mt.tr.key(k,seed)+'.pt'))
        if name in DOUBLE:
            src['update']=sha(query.model_path('full',seed))
        if name in model.VERSIONS or name=='composed':
            src['transition']=sha(mt.path('moment' if name=='composed'else name,seed))
    return src


def combine(initial,belief,mass,transition):
    # Keep the *conditional* weights exactly as estimated by B4, supplying
    # only a common log normalizer from the historical B1 state.
    n=len(mass)
    g,_,_,_,odds,_,c=initial
    logw=mass.log()
    adjusted=logw.log_softmax(-1)+odds.logsumexp(-1)[:,None,None]
    repeat=lambda x:x[:,None].expand(-1,2,-1)
    prior=(repeat(g),*belief[1:4],adjusted,belief[5],repeat(c))
    state=transition.init(tuple(v.flatten(0,1)for v in prior))
    return tuple(v.unflatten(0,(n,2))for v in state)


class Composed(joint.TwoClocks):
    """B4 posterior at this measurement, B6 transition for autonomous extrapolation."""
    def __init__(self,nets,b,index):
        self.transition=nets[1]
        super().__init__(nets[0],b,index)

    def prepare(self):
        super().prepare()
        if self.transition is not None:
            x=bank.observe(self.cal,self.commands,self.rx)
            initial=fb.history(self.model.port,fb.tensor_bank(x))
            self.state=combine(initial,self.state,self.mass,self.transition)

    def simulator(self):
        return self.model.port if self.transition is None else self.transition

    def preview_custom(self,target,params,edit=None):
        n,k,_=params.shape
        aux=lambda v:v[:,None].expand(-1,k,-1,*v.shape[2:]).flatten(0,2)
        z=query.q.Query.tile(self.state,k)
        action=edit.flatten(0,1).repeat_interleave(2,0) if edit is not None else None
        out=fb.closed('port',self.simulator(),z,aux(self.xs),aux(self.ms),fb.tiles(self.delay,k*2),
            fb.tiles(self.packet,k*2),fb.tiles(target,k*2),params.flatten(0,1).repeat_interleave(2,0),action)
        return out.unflatten(0,(n,k,2)).flatten(2,3),self.mass.flatten(1)

    def preview(self,ref,corrections):
        n,k,_=corrections.shape
        return self.preview_custom(ref,ctrl.params(n*k,ref.device).reshape(n,k,-1),corrections)

    def plan_inputs(self,actions):
        n,k,h=actions.shape
        x=bank.tensor(actions)[:,None].expand(-1,2,-1,-1).flatten(0,1)
        physical,_=bank.roll(self.xs.flatten(0,1),self.ms.flatten(0,1),
                              fb.tiles(self.delay,2),x)
        state=tuple(v.flatten(0,1)if v is not None else None for v in self.state)
        # None fields never participate in the autonomous B1 dynamics.
        state=tuple(v.repeat_interleave(k,0)if v is not None else None for v in state)
        ref=physical.flatten(0,1)/x.new_tensor(fb.SCALE)
        seq=[]
        for i in range(h):
            before=x[:,:,i].reshape(-1,1).expand(-1,8)
            state,y=self.simulator().advance_worlds(state,before/.08,ref[:,i])
            seq.append(y)
        raw=t.stack(seq,1).unflatten(0,(n,2,k))
        return (raw*self.mass[:,:,None,None,:,None]).sum((1,4))*x.new_tensor(fb.SCALE)


class ForecastOnly(ctrl.Observer):
    """Re-assimilation always uses B1 with the real packets. Only previews use the new transition."""
    def __init__(self,net,b,index):
        self.transition=net
        super().__init__('port',net.port,b,index)

    def preview(self,target,corrections):
        n,k,h=corrections.shape
        tile=lambda v:fb.tiles(v,k)
        state=fb.branch_state(self.transition.init(self.state),k)
        path=fb.closed('port',self.transition,state,tile(self.xs),tile(self.ms),tile(self.delay),
                tile(self.packet),tile(target),ctrl.params(n*k,target.device),corrections.flatten(0,1))
        return path.unflatten(0,(n,k)),self.model.forecast_weights(self.state)


def observer(name,net,b,index):
    if name in DOUBLE:
        return Composed(net,b,index)
    if name in model.VERSIONS:
        return ForecastOnly(net,b,index)
    return ctrl.Observer(name,net,b,index)


def visible(tag):
    v=data.prepared(tag)
    u=data.public(tag)
    return {**v,**u}


def predictions(name,net,b,index,closed):
    if name in DOUBLE:
        obs=observer(name,net,b,index)
        if closed:
            ref=bank.tensor(b['ref'][index])
            co=data.law.config(data.LAWS,ref.device)[None].expand(len(ref),-1,-1)
            seq,w=obs.preview_custom(ref,co)
            return dict(sequence=seq,mass=w)
        return dict(wave=obs.plan_inputs(b['open'][index]))
    x=fb.tensor_bank({k:b[k][index]for k in (*mt.tr.FIELDS,'xs','ms','delay')})
    ref=bank.tensor(b['ref'][index])if closed else None
    pred=fb.infer(name,net,x,ref,data.LAWS)
    if closed:
        pred.pop('wave')
    return pred


@t.inference_mode()
def lock(name,seed):
    net=network(name,seed)
    source=signature(name,seed)
    summary={}
    for tag in (*data.P2,*data.P1):
        f=ROOT/'pred'/f'{name}_{seed}_{tag}.npz'
        stamp=f.with_suffix('.json')
        initial=get(data.paths(tag)[2].with_suffix('.json'))
        if stamp.exists():
            r=get(stamp)
            assert r['source']==source and r['sha']==sha(f) and r['initial']==initial
            summary[tag]=r['sha']
            continue
        b=visible(tag)
        parts=[]
        start=time.perf_counter()
        step=128 if name=='direct37'else 256
        for j in range(0,len(b['cmd']),step):
            pred=predictions(name,net,b,slice(j,j+step),tag in data.P2)
            parts.append({k:v.cpu().numpy()for k,v in pred.items()})
        y={k:np.concatenate([z[k] for z in parts])for k in parts[0]}
        assert all(np.isfinite(w).all() for w in y.values())
        if tag in data.P2:
            first=y['sequence'][:,:,:,0,0]
            np.testing.assert_allclose(first,np.broadcast_to(first[:,:,:1],first.shape),atol=1.e-6)
            np.testing.assert_allclose(y['mass'].sum(1),1.,atol=3.e-6)
            if tag=='unannounced':
                for a in y.values():
                    np.testing.assert_allclose(a[::2],a[1::2],atol=3.e-5,rtol=3.e-5)
        else:
            np.testing.assert_allclose(y['wave'][:,1,:2],y['wave'][:,3,:2],atol=3.e-5)
        save(f,**y)
        summary[tag]=sha(f)
        write(stamp,dict(source=source,initial=initial,sha=summary[tag],seconds=time.perf_counter()-start))
        print(name,seed,tag,'locked',round(time.perf_counter()-start,3),flush=True)
    write(ROOT/'pred'/f'{name}_{seed}.json',dict(source=source,files=summary))


if __name__=='__main__':
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    lock(sys.argv[1],int(sys.argv[2]))
