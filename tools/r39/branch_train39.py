"""Supervised mechanism/action learning, sharing the F data split, optimizer and sampled continuations."""
from base39 import *
import time
import math
import io
import torch as t
import branch39 as model
import alias_train39 as old
import alias_data39 as data
import alias_labels39 as labels
from latent_train38 import save_torch
from alias_train39 import TRAIN,VALID,PILOT,BATCH,STEPS,EPOCHS,FIELDS,flatten
from branch39 import ROOT,METHODS

N=len(model.PS)
FIELDS=(*FIELDS,"corresponding","causal_cross")
LOCK=ROOT/"model/locked.json"


def source():
    return {**old.source(),**model.source(),**signed(__file__,old.__file__,data.__file__)}


def pilotfile(name):
    return ROOT/"pilot"/(name+".json")


def spec(method,seed):
    return dict(method=method,seed=seed,teacher=old.spec("pair",seed),
             sample=sha(data.F/"state/fitted.json"),step_check=sha(model.flow.ROOT/"report/step_check.json"),
             measurement={k:sha(data.paths(k)[0]) for k in (*TRAIN,*VALID)})


def tape(v):
    cmd=v["cmd"]
    y=v["packet"]
    assert cmd.shape[1:]==(2,168)and y.shape[1:]==(2,168,3)
    actual=np.concatenate((cmd[:,:,160:,None],y[:,:,160:]),3).astype("f")
    packed=np.stack([np.zeros_like(actual[:,0]),actual[:,0],actual[:,1]])
    return flatten(packed)


def dataset(tags,seed):
    x=old.dataset(tags,seed)
    obs=t.from_numpy(np.concatenate([tape(data.get(k))for k in tags])).cuda()
    assert len(obs)==len(x[0])
    return (*x,obs)


def table_batch(arrays,actions,rows,choices):
    x,plans,y,a,role,mask,current=old.select(arrays[:-1],actions,rows,choices)
    return (*x,arrays[-1].index_select(0,rows),plans,y,a,role,mask,current)


def launch(method,seed):
    t.set_num_threads(1)
    t.manual_seed(seed)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.cuda.set_per_process_memory_fraction(.135)
    net=model.Branch(method).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003,fused=True)
    actions=t.tensor(labels.menu(),dtype=t.float32,device="cuda")
    return net,opt,actions


def calculate(net,batch):
    return model.losses(net,batch[:N],*batch[N:])


def gradient(net,batch):
    net.zero_grad(set_to_none=True)
    value,stats=calculate(net,batch)
    value.backward()
    size=t.nn.utils.clip_grad_norm_(net.parameters(),3.,foreach=True)
    return t.cat((stats,size[None]))


def vector(net):
    return t.cat([u.grad.flatten()for u in net.parameters()if u.grad is not None])


class Graph:
    def __init__(self,net,batch,check=False):
        self.slots=tuple(v.detach().clone()for v in batch)
        stream=t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(2):
                last=gradient(net,self.slots)
            if check:
                ref=last.clone()
                g=vector(net)
        t.cuda.current_stream().wait_stream(stream)
        self.capture=t.cuda.CUDAGraph()
        with t.cuda.graph(self.capture):
            self.stats=gradient(net,self.slots)
        if check:
            self.capture.replay()
            a=self.stats.clone()
            u=vector(net)
            t.testing.assert_close(g,u,rtol=.001,atol=1.e-5)
            t.testing.assert_close(a,ref,rtol=.001,atol=1.e-5)
            self.capture.replay()
            b=self.stats.clone()
            t.testing.assert_close(b,a,rtol=.001,atol=1.e-5)
            self.checks=[float(abs(g-u).max()),float(abs(a-ref).max()),float(abs(a-b).max())]
            self.active=sum(v.numel()for v in net.parameters()if v.grad is not None)

    def apply(self,batch,opt,i):
        for dst,src in zip(self.slots,batch,strict=True):
            dst.copy_(src)
        rate=.001*(.05+.475*(1.+math.cos(math.pi*i/(STEPS*EPOCHS))))*min(1.,(i+1.)/128.)
        opt.param_groups[0]["lr"]=rate
        self.capture.replay()
        row=self.stats.clone()
        opt.step()
        return row


@t.inference_mode()
def check(net,batch):
    net.eval()
    x=batch[:N]
    seen,actions=batch[N:N+2]
    prior=net.stacked(x,seen)
    seq=net.simulate(prior,x[3],x[4],x[5],actions)
    assert t.isfinite(seq).all()
    t.testing.assert_close(prior[2].sum(-1),t.ones_like(prior[5]),rtol=0.,atol=1.e-6)
    # The same policy with an entirely different future suffices to check past outputs.
    alt=actions.clone()
    alt[:,:,8:]*=-.57
    second=net.simulate(prior,x[3],x[4],x[5],alt)
    assert t.equal(seq[:,:,:,:8],second[:,:,:,:8])
    assert t.equal(seq[:,:,:,:1],seq[:,:1,:,:1].expand(-1,actions.size(1),-1,-1,-1))
    other=net.simulate(prior,x[3],x[4],x[5],actions.flip(1))
    assert t.equal(seq,other.flip(1))
    replay=net.simulate(prior,x[3],x[4],x[5],actions,fixed=seq[...,0])
    assert t.equal(seq,replay)
    # The first cut must precede any use of the issued suffix. A block of zeros is not an extra observation.
    perturbed=net.stacked(x,-.1*seen)
    for a,b in zip(prior,perturbed,strict=True):
        assert t.equal(model.take(a,True),model.take(b,True))
    changed=float(abs(model.take(prior[0],False)-model.take(perturbed[0],False)).max())
    if net.method in ("reset","gru"):
        assert changed==0.
    else:
        assert changed>0.
    gap=batch[N+5]
    assert (gap[::2]==gap[1::2]).all()
    npairs=int(gap[::2].sum())
    for z in (seq,*prior):
        assert t.equal(z[::2][gap[::2]],z[1::2][gap[::2]])
    assert (seq[...,7]>=abs(seq[...,6])).all()and(seq[...,9]>=abs(seq[...,5])).all()
    assert (seq[...,8]<=seq[...,7].square()+1.e-5).all()and(seq[...,10]<=seq[...,9].square()+1.e-5).all()
    net.train()
    return changed,npairs


def pilot(method,seed):
    net,opt,actions=launch(method,seed)
    data0=dataset([TRAIN[0]],seed)
    ids,choices=old.draw(seed,0,len(data0[0])//6)
    batch=table_batch(data0,actions,ids[:BATCH*6],choices[:BATCH*6])
    initial=hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes()for v in net.parameters())).hexdigest()
    x=check(net,batch)
    print("causal",method,x,flush=True)
    graph=Graph(net,batch,True)
    tic=time.monotonic()
    for i in range(8):
        if i==2:
            tmp=io.BytesIO()
            t.save([net.state_dict(),opt.state_dict()],tmp)
        before=graph.apply(batch,opt,i)
        assert t.isfinite(before).all()and before[-1]>0.
        if i==2:
            weights=[v.detach().clone()for v in net.parameters()]
            tmp.seek(0)
            a,b=t.load(tmp,weights_only=True,map_location="cpu")
            net.load_state_dict(a)
            opt.load_state_dict(b)
            again=graph.apply(batch,opt,i)
            t.testing.assert_close(again,before,rtol=.001,atol=1.e-5)
            maximum=max(float(abs(w-v.detach()).max())for w,v in zip(weights,net.parameters(),strict=True))
            assert maximum<1.e-5
    elapsed=time.monotonic()-tic
    x1=check(net,batch)
    stats=dict(method=method,seed=seed,source=source(),initial=initial,parameters=sum(v.numel()for v in net.parameters()),
                counted=graph.active,updates=8,checks=graph.checks,restart_gap=maximum,pairs=x1[1],
                perturbation=x1[0],seconds=elapsed,peak_mib=round(t.cuda.max_memory_reserved()/2**20))
    write(pilotfile(method),stats)
    print(method,graph.checks,maximum,elapsed,stats["peak_mib"],flush=True)


@t.inference_mode()
def monitor(net,dev,actions):
    net.eval()
    ids,c=old.draw(0,0,len(dev[0])//6)
    result=[]
    for r,a in zip(ids.split(BATCH*6),c.split(BATCH*6),strict=True):
        _,record=calculate(net,table_batch(dev,actions,r,a))
        result.append(record)
    stats=t.stack(result)
    assert t.isfinite(stats).all()
    net.train()
    return stats.mean(0).tolist()


def train(method,seed):
    net,opt,actions=launch(method,seed)
    version=source()
    recipe=spec(method,seed)
    weight,ck,receipt=model.files(method,seed)
    assert read(pilotfile(method))["source"]==version
    if receipt.exists():
        done=read(receipt)
        assert done["source"]==version and done["spec"]==recipe and done["weight"]==sha(weight)and done["resume"]==sha(ck)
        return
    curve=[]
    if ck.exists():
        saved=t.load(ck,map_location="cpu",weights_only=True)
        assert saved["source"]==version and saved["spec"]==recipe
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        curve=saved["curve"]
        del saved
    if len(curve)<EPOCHS:
        verify=dataset(VALID,seed)
        corpus=dataset(TRAIN,seed)
        first=old.draw(seed,len(curve))
        graph=Graph(net,table_batch(corpus,actions,first[0][:BATCH*6],first[1][:BATCH*6]))
        t.cuda.synchronize()
        times=curve[-1]["elapsed"]if curve else 0.
        tic=time.monotonic()
        for epoch in range(len(curve),EPOCHS):
            ix,choices=old.draw(seed,epoch)
            vals=[]
            for j,(x,c)in enumerate(zip(ix.split(BATCH*6),choices.split(BATCH*6),strict=True)):
                batch=table_batch(corpus,actions,x,c)
                vals.append(graph.apply(batch,opt,epoch*STEPS+j))
            z=t.stack(vals)
            assert z.shape==(STEPS,len(FIELDS)+1)and t.isfinite(z).all()and z[:,-1].min()>0.
            row=monitor(net,verify,actions)
            curve.append(dict(epoch=epoch+1,train=z.mean(0).tolist(),valid=row,
                 elapsed=times+time.monotonic()-tic))
            save_torch(ck,dict(spec=recipe,source=version,model=net.state_dict(),opt=opt.state_dict(),curve=curve))
            print(method,seed,epoch+1,round(row[0],6),round(row[5],5),round(row[6],6),
                  round(t.cuda.max_memory_reserved()/2**20),round(curve[-1]["elapsed"],2),flush=True)
    assert recipe==spec(method,seed)and version==source()
    save_torch(weight,net.state_dict())
    write(receipt,dict(spec=recipe,source=version,weight=sha(weight),resume=sha(ck),curve=curve,
         updates=STEPS*EPOCHS,parameters=sum(v.numel()for v in net.parameters()),
         peak_mib=round(t.cuda.max_memory_reserved()/2**20)))


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot(sys.argv[2],6101)
    else:
        train(sys.argv[1],int(sys.argv[2]))
